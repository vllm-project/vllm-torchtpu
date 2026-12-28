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
"""Controller-driven KV cache offloading via Raiden `KVCacheStore`.

This module provides the scheduler-side offloading manager and worker
integration for Raiden-backed KV cache offloading. All directory tracking
(hash -> host slot), LRU eviction, pinning, and DMA transfers are managed
by Raiden's C++ `KVCacheStore`.

Workers register device KV buffers once with the controller (`KVCacheManager`)
and act as passive DMA endpoints for `save`/`load` operations initiated by
the scheduler.

Key components and mechanisms:

- Block granularity and coalescing: One store entry per physical kernel block.
  A logical device block maps to `device_block_size_factor` store entries with derived
  sub-hashes `OffloadKey ‖ sub_idx`. Contiguous device kernel blocks are fused
  by Raiden into single hardware DMAs.

- Model and parallelism support: Supports dense full-attention (single KV group)
  and hybrid attention+Mamba models on the TPU unified block pool. Supports
  Prefill Context Parallelism (PCP) across ranks and Data Parallelism (DP)
  with independent per-engine controller ports and job names.

- Two-phase admission: `insert` atomically pins the whole batch, then a
  post-admission `lookup` (stable under the job's own pins) picks out the
  entries this admission inserted, and issues a DMA save for exactly those.

- Pin lifecycle: the store hands out a pin with the answer — `lookup` pins what
  it found, `insert` pins what it admitted — and a successful `save` or local
  `load` spends that pin. Only the pins no transfer consumed are given back by
  hand, which is what a job's terminal cleanup does. Bytes read from a peer are
  never pinned here and never released.

- Directory as the single source of truth: `prepare_store` probes Raiden per
  key to decide what to offer, so a key displaced from the LRU is re-offered
  on its next appearance. Displacements are also reported back: the manager
  registers an eviction callback with the store and turns host LRU evictions
  into `OffloadingEvent`s, which the connector surfaces as `BlockRemoved`
  KV cache events.

- Fault tolerance and recovery: Failed saves retry once. Timed-out drains
  poison in-flight jobs to prevent committing torn bytes from reused blocks.

- Cross-instance KV sharing: Saved blocks are published to the global registry
  for cluster-wide reuse. Lookups resolve `REMOTE` hits and issue `read_remote`
  straight into HBM. A peer read borrows nothing from the local store: it
  reserves no capacity, keeps no host copy, and leaves no directory entry, so
  the same key is fetched again on every miss until a local store admits it.

- Storage tier (optional): with a storage path configured, every save also
  writes the block to a POSIX directory behind the host DRAM pool, one file per
  TP and PCP rank, and the save completes only once the files are written. Raiden
  reports a block found only in storage as `SHARED_STORAGE`, whether or not the
  global registry is enabled. The connector reads those back like a peer's
  block: `read_remote` straight into HBM, no pin, no reserved capacity. Raiden
  also publishes a landed block into host DRAM, unpinned, so the next lookup
  finds it locally. A job's peer and storage blocks share one `read_remote`
  call. Nothing deletes the files; the directory grows until an operator
  prunes it.

See `raiden_connector.py` for connector wiring, device fencing, and echo channels.
"""

from __future__ import annotations

import enum
import hashlib
import math
import os
import socket
import threading
import time
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from vllm.config import VllmConfig
from vllm.v1.kv_cache_interface import AttentionSpec, FullAttentionSpec, KVCacheConfig
from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    LoadStoreSpec,
    Locality,
    LookupResult,
    Medium,
    OffloadingEvent,
    OffloadingManager,
    OffloadingSpec,
    OffloadingWorker,
    OffloadKey,
    PrepareStoreOutput,
    ReqContext,
    RequestOffloadingContext,
    ScheduleEndContext,
    TransferResult,
)
from vllm.v1.kv_offload.config import OffloadingConfig

from vllm_torchtpu import envs
from vllm_torchtpu.block_major_pool import unified_block_major_enabled
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.offload.block_major_layout import (
    BlockMajorContract,
    resolve_block_major_contract,
)

if TYPE_CHECKING:
    import torch

logger = init_logger(__name__)

# Upper bound (seconds) on a scheduler-side drain of in-flight store/load
# jobs whose source/destination blocks are about to be reused.
_DRAIN_TIMEOUT_S = envs.VLLM_TPU_OFFLOAD_WAIT_TIMEOUT_S

# A save whose transfer failed is retried this many times (a failed save
# leaves the entry HBM+pinned, so a second save() works). Retries are
# suppressed for drained jobs: a drain means the source blocks are about to
# be reused, so re-reading them would ship garbage.
_SAVE_RETRIES = envs.VLLM_TPU_OFFLOAD_SAVE_RETRIES

# At most this many local host-tier load sub-blocks are in flight (0: no
# limit). The rest of a load job waits here and launches as earlier sub-blocks
# land, so a long tier hit does not queue every later host<->device copy (the
# step's sampled tokens, input and drafter uploads) behind gigabytes of KV; N
# bounds how long such a copy waits behind a piece. Pieces launch from the
# engine's wait (stream_loads, below) as the last ones land, and otherwise when
# a step starts (on_step_started) or from a scheduling poll that saw no step
# start since the previous one, not from a poll that follows a step start.
# Under pipeline parallelism they stream inside each wave instead
# (stream_loads_in_wave).
_LOAD_INFLIGHT_BLOCKS = envs.TPU_OFFLOAD_LOAD_INFLIGHT_BLOCKS

# The engine also launches the next piece as soon as the last one lands,
# polling every _STREAM_TICK_S while it waits for the step in flight
# (TPU_DEFER_STEP's wait), so pieces stream back to back under the forward
# instead of one per step. A piece is not launched when its expected time (the
# last piece's, scaled to its size) would carry it past the step's deadline,
# so it does not cross the step boundary. The wait runs on the engine core's
# thread, like scheduling, so its polls (which also finalize and retry store
# jobs) never race schedule() or drain_jobs().
_STREAM_TICK_S = 0.002

# Under pipeline parallelism with the buffered hand-off the pieces stream back
# to back while the engine waits for a step's result (pp_early_load_completion's
# wait hook, which runs until the result has arrived), so that wait bounds them
# and no piece waits for a deadline. Under the lockstep wave they stream while
# the engine waits for a step's result (pp_push's wait hook), inside a window of
# the wave. On a served PP4 prefill run (lockstep hand-off, ~172 ms waves) stage
# 0 had consumed its step inputs 9 ms after the wave start (p90), and the last
# stage started its drafter's small copies no earlier than 73% of the median
# period (p10). Pieces launch from _PP_PIECE_LEAD_S after the wave start and
# must land before _PP_PIECE_END of the period. Both are tuned on that recipe;
# another pipeline depth or stage layout may need its own.
_PP_PIECE_LEAD_S = 0.015
_PP_PIECE_END = 0.7
# The period the window is cut from is at most a full wave of that run (its
# 4096-token waves took 172 ms at the median, 205 ms at p90). The wait cannot
# see whether the step's result has already arrived, and between sparse steps
# the recent periods include idle time, so an uncapped window could hold an
# arrived result for most of an idle gap.
_PP_MAX_PERIOD_S = 0.2

_DEFAULT_CONTROLLER_PORT = 51515

# Host bytes behind one offloaded block, summed over every worker rank, as
# recorded from the per-worker KV cache configs before the offloading spec is
# built (see ``_patch_vllm_offload_all_ranks_kv_bytes``). None until recorded.
_all_ranks_kv_bytes_per_block: int | None = None
# The same, per worker rank in config order (pipeline stages hold different
# layers, so their shares differ). Empty until recorded.
_per_rank_kv_bytes_per_block: tuple[int, ...] = ()


def _worker_kv_bytes_per_block(kv_cache_config: Any) -> int:
    """One worker's bytes per block, as vLLM v0.29.0's
    ``build_offloading_config`` derives ``worker_kv_bytes_per_block``: the
    shared backing allocation's size over the block count, 0 without either."""
    if kv_cache_config.num_blocks <= 0 or not kv_cache_config.kv_cache_tensors:
        return 0
    return kv_cache_config.kv_cache_tensors[0].size // kv_cache_config.num_blocks


def record_all_ranks_kv_bytes_per_block(kv_cache_configs: Sequence[Any]) -> int:
    """Sum the per-worker bytes per block over all workers and remember it.

    Every process that builds the offloading spec (the engine core and each
    worker) sees the same list, so each computes the same host capacity.
    Under pipeline parallelism the stages hold different layers, and the sum
    over the per-worker configs is what one worker's figure times the world
    size cannot give.
    """
    global _all_ranks_kv_bytes_per_block, _per_rank_kv_bytes_per_block
    per_rank = tuple(_worker_kv_bytes_per_block(cfg) for cfg in kv_cache_configs)
    total = sum(per_rank)
    _all_ranks_kv_bytes_per_block = total
    _per_rank_kv_bytes_per_block = per_rank
    return total


def all_ranks_kv_bytes_per_block() -> int | None:
    return _all_ranks_kv_bytes_per_block


def per_rank_kv_bytes_per_block() -> tuple[int, ...]:
    return _per_rank_kv_bytes_per_block


def iter_leaf_kv_cache_specs(kv_cache_spec):
    """Yield the per-layer specs behind a KV cache group spec."""
    from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs

    if isinstance(kv_cache_spec, UniformTypeKVCacheSpecs):
        for leaf in kv_cache_spec.kv_cache_specs.values():
            yield from iter_leaf_kv_cache_specs(leaf)
    else:
        yield kv_cache_spec


def has_multi_shapes_kv_caches(vllm_config: VllmConfig) -> bool:
    """Whether this model's KV cache consists of multiple tensors
    of different shapes.
    """
    return vllm_config.model_config.architecture in (
        "DeepseekV4ForCausalLM",
        "GlmMoeDsaForCausalLM",
    )


class RaidenLoadStoreSpec(LoadStoreSpec):
    """Offload-side specification describing the ordered keys for a job.

    Device block IDs are bound later at submit time from the matching
    `GPULoadStoreSpec` (as they are not yet known during prepare).

    `pinned` is set to False if `prepare_load` lost the race against eviction
    before acquiring pins. The load job then fails cleanly at submit time,
    allowing vLLM to recompute the blocks.

    `host_block_ids` (loads, with `TPU_OFFLOAD_HOST_ORDER_DMA`): the host block
    of each sub-hash of `keys` (expanded, in order), -1 for one not in the
    local host pool; None if unknown.
    """

    def __init__(
        self,
        keys: list[OffloadKey],
        pinned: bool = True,
        host_block_ids: list[int] | None = None,
    ):
        self.keys = keys
        self.pinned = pinned
        self.host_block_ids = host_block_ids

    def __repr__(self) -> str:
        return (
            f"RaidenLoadStoreSpec({len(self.keys)} keys"
            f"{'' if self.pinned else ', unpinned'})"
        )


def _dma_order(
    sub_hashes: list[bytes], device_ids: list[int], host_ids: list[int]
) -> tuple[list[bytes], list[int], list[int]]:
    """Order a local load's (sub-hash, device block) pairs by host block.

    Raiden moves a run of pairs consecutive on both host and device as one
    copy per KV array, and every other pair as a copy of its own; each copy
    holds the core's in-order DMA / launch queue, so a scattered load parks
    the kernels behind it longer than a contiguous one. The pairs are
    independent, so their order within one call is free.
    """
    order = sorted(range(len(sub_hashes)), key=host_ids.__getitem__)
    return (
        [sub_hashes[i] for i in order],
        [device_ids[i] for i in order],
        [host_ids[i] for i in order],
    )


def _copy_runs(host_ids: list[int], device_ids: list[int]) -> int:
    """How many copies Raiden issues per KV array for these (host, device)
    pairs, in this order: a new run starts wherever either side is not the
    previous block plus one."""
    runs = 0
    prev: tuple[int, int] | None = None
    for host, dev in zip(host_ids, device_ids):
        if prev is None or host != prev[0] + 1 or dev != prev[1] + 1:
            runs += 1
        prev = (host, dev)
    return runs


# TPU_OFFLOAD_HOST_ORDER_DMA: seconds between the local-load copy-run lines.
_LOAD_RUNS_LOG_INTERVAL_S = 30.0


class AdmissionOp(enum.Enum):
    STORE = "store"
    LOAD = "load"


@dataclass
class Admission:
    """Exact-batch record of one launched store/load job.

    Raiden keys its candidate-restoration state by the sorted hash batch
    passed to `insert`, so release / rollback must use exactly the admitted
    batch, exactly once. This record is the single source of truth for that
    batch, for which of its pins are still held, and for which cleanup the
    job's terminal state owes.
    """

    job_id: int
    op: AdmissionOp
    keys: list[OffloadKey]
    sub_hashes: list[bytes]
    # Sub-hashes still awaiting a poll_{save,load}_status verdict.
    pending: set[bytes]
    failed: bool = False
    # Set by a timed-out drain: the job's blocks were handed back for reuse
    # while its transfers were still in flight, so even a store-reported
    # success may cover torn bytes. The finalizer treats the admission as
    # failed regardless of the poll verdict.
    poisoned: bool = False
    # Loads only: owning request and destination device block IDs, reported
    # through get_block_ids_with_load_errors on failure.
    req_id: str | None = None
    dst_device_block_ids: list[int] = field(default_factory=list)
    # Loads only: the sub-hashes fetched via read_remote — from a peer or the
    # storage tier — rather than from the local host pool. Drives the remote
    # poll, and marks the sub-hashes this job holds no pin for — such a read
    # neither takes one nor spends one.
    remote_sub_hashes: set[bytes] = field(default_factory=set)
    # Sub-hashes whose pin a completed transfer already spent. Releasing one of
    # these again would drop a pin the job no longer holds.
    consumed_sub_hashes: set[bytes] = field(default_factory=set)
    # Stores only: the sub-hashes actually saved (newly admitted HBM entries;
    # pre-existing HOST entries were pinned, not re-saved) and the remaining
    # retry budget for the failed subset.
    saved_sub_hashes: list[bytes] = field(default_factory=list)
    # Sub-hashes that failed: the polls append transfer failures (stores
    # retry exactly this subset), and launch failures pre-fill the batch.
    failed_sub_hashes: list[bytes] = field(default_factory=list)
    retries_left: int = 0


@dataclass
class _QueuedLoad:
    """The not yet launched local part of an admitted load job."""

    admission: Admission
    sub_hashes: list[bytes]
    device_block_ids: list[int]


@dataclass
class FinishedJob:
    job_id: int
    op: AdmissionOp
    success: bool
    req_id: str | None = None
    failed_device_block_ids: list[int] = field(default_factory=list)


class RaidenOffloadingManager(OffloadingManager):
    """Scheduler-side OffloadingManager backed by raiden's KVCacheStore.

    The store owns the directory, LRU, pins, and transfers; this class maps
    vLLM's manager contract onto it and owns the failure-aware job finalizer
    (`poll_finished_jobs`).
    """

    # TPU_OFFLOAD_HOST_ORDER_DMA: report host blocks from `prepare_load`, run
    # local loads in host-block order and stores in device-block order.
    # Class-level so instances built without __init__ (tests) read it too.
    _host_order_dma: bool = False

    def __init__(
        self,
        *,
        kernel_physical_blocks_capacity: int,
        offload_logical_blocks_capacity: int,
        device_block_size_factor: int,
        world_size: int,
        raiden_controller_port: int,
        raiden_job_name: str,
        global_registry_address: str = "",
        store_server_ip: str = "",
        kv_pool_group: str = "",
        key_namespace: bytes = b"",
        # Storage tier behind the host DRAM pool: raiden BackendConfigs from
        # `build_store_storage_backend_config`. Empty keeps the store DRAM-only.
        secondary_backend_configs: Sequence[object] = (),
        # Pipeline stages of the engine: above 1, paced loads stream inside
        # each pipeline wave instead of TPU_DEFER_STEP's wait.
        pipeline_stages: int = 1,
        # Test overrides: allow injecting mock store instance and type bindings.
        store: Any = None,
        store_types: Any = None,
    ):
        assert kernel_physical_blocks_capacity == (
            offload_logical_blocks_capacity * device_block_size_factor
        )
        self._capacity_keys = offload_logical_blocks_capacity
        self._device_block_size_factor = device_block_size_factor
        self._key_namespace = key_namespace
        self._sub_hash_suffixes = tuple(
            i.to_bytes(4, "big") for i in range(device_block_size_factor)
        )
        self._sub_hash_suffix0 = (
            self._sub_hash_suffixes[0] if device_block_size_factor == 1 else b""
        )
        # Cross-instance sharing: publishing blocks to the global registry
        # requires a peer-reachable store_server_ip.
        self._enable_global = bool(global_registry_address)
        if self._enable_global and not store_server_ip:
            # KVCacheStore requires a dialable store_server_ip to advertise
            # reachable endpoints to the global registry. Falling back to
            # localhost (127.0.0.1) would publish an address peers cannot dial.
            # Require the recipe to configure a valid Pod IP explicitly.
            raise ValueError(
                "TPURaidenOffloadingConnector: global registry configured without "
                "store_server_ip: peers could never dial this replica. "
                "Set store_server_ip to the pod IP in "
                "kv_connector_extra_config."
            )
        if self._enable_global and not os.environ.get("PYTHONHASHSEED"):
            # vLLM seeds its block-hash chain from os.urandom when
            # PYTHONHASHSEED is unset, so unseeded replicas build disjoint
            # hash chains and every cross-instance lookup misses — a silent
            # zero-hit run with no error anywhere.
            raise ValueError(
                "TPURaidenOffloadingConnector: global_registry_address requires "
                "PYTHONHASHSEED to be set (to the same value on every "
                "replica): unseeded engines derive disjoint block hashes "
                "and cross-instance lookups can never hit."
            )

        if store is None:
            from tpu_sync.api.torch.kv_cache_manager import _torch_impl

            store_types = _torch_impl()
            logger.info(
                "TPURaidenOffloadingConnector: blocking KVCacheStore construction "
                "until %d worker(s) register",
                world_size,
            )
            store = store_types.KVCacheStore(
                capacity=kernel_physical_blocks_capacity,
                raiden_id=store_types.RaidenId(raiden_job_name, "0", "kv_cache", 0),
                # Transfer fanout is dynamically driven by registered workers.
                num_shards=1,
                shard_size_bytes=1,
                raiden_controller_port=raiden_controller_port,
                global_registry_address=global_registry_address,
                # Local-only runs default to 127.0.0.1 to satisfy C++ non-empty check.
                store_server_ip=store_server_ip or "127.0.0.1",
                # Pool group this store's KV cache flows within (spec
                # publication and eviction placement).
                kv_pool_group=kv_pool_group,
                # Construction blocks in RaidenController::Init() until every
                # rank registers, and raises on timeout
                # (RAIDEN_EXPECTED_WORKERS_TIMEOUT_S, default 120s).
                expected_worker_count=world_size,
                # Passed only when set, so a DRAM-only store is constructed
                # exactly as before the storage tier existed.
                **(
                    {"secondary_backend_configs": list(secondary_backend_configs)}
                    if secondary_backend_configs
                    else {}
                ),
            )
            logger.info(
                "TPURaidenOffloadingConnector: KVCacheStore up: capacity=%d "
                "kernel blocks (%d offloaded blocks x %d), namespace=%s, controller at "
                "%s, all %d workers registered%s",
                kernel_physical_blocks_capacity,
                offload_logical_blocks_capacity,
                device_block_size_factor,
                key_namespace.hex(),
                store.raiden_controller_address,
                world_size,
                (
                    f", published at {store.store_server_address or '<nothing>'}"
                    f" in registry {global_registry_address}"
                    if self._enable_global
                    else ""
                ),
            )
        else:
            # Injected store (tests): the caller supplies the module holding
            # BlockStatus / RaidenBlockId so tpu_sync isn't imported.
            assert store_types is not None
        self._store = store
        self._block_status = store_types.BlockStatus
        self._block_id_cls = store_types.RaidenBlockId
        self._raiden_id = self._store.raiden_id
        self._servable_statuses = frozenset(
            (
                self._block_status.HOST,
                self._block_status.HOST_AND_HBM,
                self._block_status.SHARED_STORAGE,
            )
        )
        self._skip_pin_statuses = frozenset(
            (
                self._block_status.REMOTE,
                self._block_status.SHARED_STORAGE,
            )
        )
        self._whole_host_statuses = frozenset(
            (
                self._block_status.HOST,
                self._block_status.HOST_AND_HBM,
            )
        )
        self._resident_statuses = frozenset(
            (
                self._block_status.HOST,
                self._block_status.HOST_AND_HBM,
                self._block_status.REMOTE,
            )
        )

        # Eviction tracking and callback registration with host LRU cache.
        self._eviction_lock = threading.Lock()
        # Totals of host LRU evictions for TPU_OFFLOAD_TIER_COUNTERS_INTERVAL_S:
        # keys that stopped being whole, and every sub-hash dropped.
        self.host_evicted_keys = 0
        self.host_evicted_sub_hashes = 0
        # Totals of directory lookups (KVCacheStore.lookup calls, and the
        # sub-hashes they asked about) for the same counters line.
        self.store_lookups = 0
        self.store_lookup_keys = 0
        # TPU_OFFLOAD_HOST_ORDER_DMA: local loads, their sub-blocks, and the
        # copy runs per KV array as submitted and as issued (`_copy_runs`),
        # logged every _LOAD_RUNS_LOG_INTERVAL_S.
        self._load_runs = {"loads": 0, "sub_blocks": 0, "runs": 0, "runs_submitted": 0}
        self._load_runs_t = time.monotonic()
        self._evicted_sub_hashes: dict[OffloadKey, set[int]] = {}
        self._evicted_keys_queue: list[OffloadKey] = []
        # Keys that lost any sub-hash since the last `take_lost_keys`, kept
        # only once `track_lost_keys` turned it on (the lazy incremental scan).
        self._lost_keys: set[OffloadKey] | None = None
        # `set_eviction_callback` landed in a recent Raiden wheel; on older
        # wheels the manager still works, it just never reports removals.
        # Say so rather than silently dropping BlockRemoved events.
        self._supports_eviction_callback = hasattr(self._store, "set_eviction_callback")
        if self._supports_eviction_callback:
            self._store.set_eviction_callback(self._on_eviction)
        else:
            logger.warning(
                "Raiden store predates set_eviction_callback(); host LRU "
                "evictions will not be reported as KV cache events."
            )

        # The connector's only cache-state bookkeeping, and it is
        # load-bearing: it bars a second admission of a key whose store job is
        # in flight (fence-parked or launched), covering the window between
        # `prepare_store` and `insert` where the Raiden directory
        # holds nothing for the key. Every other store/skip/touch decision
        # probes the directory itself.
        self._inflight_store_keys: set[OffloadKey] = set()
        self._host_order_dma = bool(envs.TPU_OFFLOAD_HOST_ORDER_DMA)
        if self._host_order_dma:
            logger.info(
                "TPURaidenOffloadingConnector: TPU_OFFLOAD_HOST_ORDER_DMA: local "
                "loads run in host-block order, stores in device-block order, and "
                "a load's fresh blocks follow its host blocks"
            )

        # Local loads held back by _LOAD_INFLIGHT_BLOCKS, in submission order,
        # and the local load sub-blocks launched and not yet polled terminal.
        self._queued_loads: deque[_QueuedLoad] = deque()
        self._local_loads_in_flight = 0
        self._step_started_since_poll = False
        # The pieces in flight (first launch time, sub-blocks) and the last
        # landed pieces' seconds per sub-block, as the polls saw them.
        self._piece_launch: tuple[float, int] | None = None
        self._piece_s_per_block = 0.0
        self._pipeline = pipeline_stages > 1
        if self._pipeline:
            from vllm_torchtpu.distributed.pp_engine import buffered_handoff

            self._buffered = buffered_handoff()
        else:
            self._buffered = False
        # Engine waits for step results, as _engine_waits() counts them, at the
        # last scheduling poll.
        self._waits_seen = 0
        # Calls of stream_loads_while_engine_waits (buffered hand-off).
        self._buffered_waits = 0
        # Paced-load counts since the last log line (_note_paced_loads).
        self._paced = dict.fromkeys(
            ("pieces", "piece_blocks", "timed", "timed_blocks", "queued_max"), 0
        )
        self._paced_s = 0.0
        self._paced_t = time.monotonic()
        if _LOAD_INFLIGHT_BLOCKS > 0:
            if not self._pipeline:
                from vllm_torchtpu.core import deferred_step

                deferred_step.add_wait_hook(self.stream_loads)
            elif self._buffered:
                from vllm_torchtpu.core import pp_early_load_completion

                pp_early_load_completion.add_wait_hook(
                    self.stream_loads_while_engine_waits
                )
                if not envs.TPU_PP_EARLY_LOAD_COMPLETION:
                    logger.warning(
                        "TPURaidenOffloadingConnector: TPU_OFFLOAD_LOAD_INFLIGHT_"
                        "BLOCKS streams load pieces from the engine wait of "
                        "TPU_PP_EARLY_LOAD_COMPLETION, which is off: loads move "
                        "one piece per scheduling pass"
                    )
            else:
                from vllm_torchtpu.distributed import pp_push

                pp_push.add_wait_hook(self.stream_loads_in_wave)

        # Peer and storage-tier location slices cached from lookups and
        # consumed during `prepare_load`.
        self._remote_slices: dict[bytes, object] = {}

        # Peer and storage-tier slices `prepare_load` accepted, held until
        # `submit_load_job` hands them to read_remote. A peer read leaves no
        # local directory entry, so the slice is the only record of where the
        # sub-hash lives, and it must outlive the scheduler step that found
        # it. An entry a job never claims is harmless: the next lookup
        # re-resolves the hash, and a slice that has gone stale simply fails
        # its read and recomputes.
        self._pending_remote_slices: dict[bytes, object] = {}

        self._admissions: dict[int, Admission] = {}
        self._hash_to_admission: dict[bytes, Admission] = {}
        self._finished: list[FinishedJob] = []

        # Cleared by lazy offload (disable_request_stores): blocks are then
        # stored only on their way out of HBM, and the request path offers
        # nothing.
        self._request_stores_enabled = True

    # -- sub-hash / block-id expansion ----------------------------------

    def _sub_hashes(self, key: OffloadKey) -> list[bytes]:
        # The namespace prefix makes registry keys byte-distinct
        # across incompatible engines; locally it is inert.
        ns = self._key_namespace
        if self._device_block_size_factor == 1:
            return [
                (ns + key + self._sub_hash_suffix0)
                if ns
                else (key + self._sub_hash_suffix0)
            ]
        prefixed = ns + key if ns else key
        return [prefixed + suffix for suffix in self._sub_hash_suffixes]

    def _expand_keys(self, keys: list[OffloadKey]) -> list[bytes]:
        ns = self._key_namespace
        if self._device_block_size_factor == 1:
            s0 = self._sub_hash_suffix0
            if ns:
                return [ns + key + s0 for key in keys]
            return [key + s0 for key in keys]
        suffixes = self._sub_hash_suffixes
        out: list[bytes] = []
        extend = out.extend
        if ns:
            for key in keys:
                prefixed = ns + key
                extend(prefixed + suffix for suffix in suffixes)
        else:
            for key in keys:
                extend(key + suffix for suffix in suffixes)
        return out

    def _expand_device_blocks(self, device_block_ids: list[int]) -> list[int]:
        f = self._device_block_size_factor
        if f == 1:
            return list(device_block_ids)
        return [b * f + i for b in device_block_ids for i in range(f)]

    # -- pin bookkeeping -------------------------------------------------

    def _probe(
        self, sub_hashes: list[bytes], *, enable_global: bool = False
    ) -> list[tuple[bytes, Any]]:
        """Read the directory without laying claim to what it reports.

        `lookup` pins its hits by default so the answer cannot be evicted
        before the caller uses it. A probe uses the answer to make a decision
        and transfers nothing, so it asks for no pin: taking one and handing it
        straight back would drop the entry at the Most Recently Used position
        and quietly reorder eviction, which is `touch`'s job to do on purpose.
        """
        self.store_lookups += 1
        self.store_lookup_keys += len(sub_hashes)
        return self._store.lookup(
            sub_hashes, enable_global=enable_global, pin_found=False
        )

    def _pins_still_held(self, admission: Admission) -> list[bytes]:
        """The job's sub-hashes whose pin nothing has spent yet.

        A successful save or local load consumes the pin it was handed, and a
        peer or storage read never took one; releasing either would drop a pin
        the job does not hold. What is left is what a terminal job owes back.
        """
        return [
            sub_hash
            for sub_hash in admission.sub_hashes
            if sub_hash not in admission.consumed_sub_hashes
            and sub_hash not in admission.remote_sub_hashes
        ]

    def _newly_inserted_sub_hashes(
        self, sub_hashes: list[bytes], device_ids: list[int]
    ) -> list[bytes] | None:
        """Return the sub-hashes this admission itself inserted — the ones a
        DMA save must copy to host.

        Called immediately after `insert` pinned the whole batch,
        `sub_hashes[i]` having been admitted with device block `device_ids[i]`.
        The pins hold the directory still, so a single lookup decides every
        sub-hash:
        - HBM bound to the device block this job supplied: this admission put
          it there, so its bytes exist only on device; save it.
        - HOST / HOST_AND_HBM: already host-resident and now pinned in place;
          handing it to save() would trip Raiden's HBM gate and get the whole
          batch rejected.
        - REMOTE: the bytes live on a peer; nothing to transfer locally.

        Returns None when a sub-hash is missing, or sits in a state none of
        the above covers: an HBM entry bound to a device block this job never
        supplied. That entry is the residue of an earlier save that failed and
        exhausted its retries — the store has no removal API, so a dead device
        binding outlives the job that made it and an insert pins such an entry
        in place rather than rebinding it. Its recorded device block has since
        been reused, so the bytes behind it are not this key's; the caller
        fails the job closed rather than ship them. The entry is unpinned and
        evictable, so the key stores normally again once the store reclaims
        the slot.
        """
        # The admission already holds one pin per sub-hash, and that is the
        # pin the save spends; this only needs to read their status.
        matched = self._probe(sub_hashes)
        if len(matched) < len(sub_hashes):
            logger.error(
                "TPURaidenOffloadingConnector: admitted sub-hash vanished under "
                "its own pin (%d of %d resident); failing the store job",
                len(matched),
                len(sub_hashes),
            )
            return None
        to_save: list[bytes] = []
        for i, (sub_hash, block) in enumerate(matched):
            status = block.status
            if status in (
                self._block_status.HOST,
                self._block_status.HOST_AND_HBM,
                self._block_status.REMOTE,
            ):
                continue
            if (
                status == self._block_status.HBM
                and block.device_block_id == device_ids[i]
            ):
                to_save.append(sub_hash)
                continue
            logger.error(
                "TPURaidenOffloadingConnector: admitted sub-hash in unexpected state "
                "(status=%s, device_block_id=%d, expected device %d); failing "
                "the store job",
                status,
                block.device_block_id,
                device_ids[i],
            )
            return None
        return to_save

    # -- OffloadingManager contract --------------------------------------

    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        return RequestOffloadingContext()

    def lookup(
        self,
        key: OffloadKey,
        req_context: ReqContext | None = None,
        *,
        local_only: bool = False,
    ) -> LookupResult:
        if key in self._inflight_store_keys:
            return LookupResult.HIT_PENDING
        sub_hashes = self._sub_hashes(key)
        # A probe across all sub-hashes, not a claim: the store pins every
        # local hit it reports, and those pins go straight back below.
        # `prepare_load` takes them again when the scheduler commits to a load.
        # With the global registry enabled, local misses query remote peer slices
        # unless the caller asked for a local-only probe (e.g. scheduler warmth
        # ranking, which never calls `prepare_load` and must not stall on RPCs
        # or populate `_remote_slices`).
        allow_remote = self._enable_global and not local_only
        matches = self._probe(sub_hashes, enable_global=allow_remote)
        if len(matches) < len(sub_hashes):
            return LookupResult.MISS
        all_local = True
        remote_slices: dict[bytes, object] = {}
        for sub_hash, block in matches:
            status = block.status
            if status in (self._block_status.HOST, self._block_status.HOST_AND_HBM):
                continue
            if status == self._block_status.HBM:
                if sub_hash in self._hash_to_admission:
                    # A save for this sub-hash is genuinely in flight; the
                    # scheduler should come back for it. (The common case is
                    # already caught by the per-key in-flight set above; this
                    # is the sub-hash-level net.)
                    return LookupResult.HIT_PENDING
                # HBM with no live job behind it is not a pending save. It is
                # the residue of a save that failed and exhausted its retries
                # -- `prepare_store` documents the same state from the store
                # side. The store has no removal API, so the entry outlives
                # the job that made it, and a host pool that can no longer
                # accept writes never reclaims it. Answering HIT_PENDING here
                # would park the request on a save that will never complete:
                # the scheduler re-looks-up every step, gets HIT_PENDING
                # again, and the request defers forever. The bytes are not on
                # the host, so a load could not serve it either. It is a miss
                # -- recompute, and let `prepare_store` re-offer the key.
                return LookupResult.MISS
            # A peer's block (REMOTE) and a storage tier's block
            # (SHARED_STORAGE) are both read with read_remote straight into
            # HBM. The storage tier answers whether or not the global registry
            # is enabled, so only a peer hit is gated on it.
            if (
                status == self._block_status.REMOTE and allow_remote
            ) or status == self._block_status.SHARED_STORAGE:
                if sub_hash in self._hash_to_admission:
                    # A read_remote for this sub-hash is already in flight;
                    # a second launch on the same hash must not race it.
                    return LookupResult.HIT_PENDING
                if local_only:
                    # A local-only probe still counts a storage-tier block: the
                    # store answered for it in this same lookup (the storage
                    # tier is asked whatever enable_global is), and a load
                    # would read it. Nothing is stashed for a `prepare_load`
                    # the probe never makes. A peer's block cannot get here:
                    # allow_remote is False for a local-only probe.
                    continue
                all_local = False
                remote_slices[sub_hash] = block
                continue
            return LookupResult.MISS
        if not all_local:
            self._remote_slices.update(remote_slices)
        return LookupResult.HIT

    def probe_warm_chunks(self, keys: Sequence[OffloadKey]) -> int:
        """How many of `keys`, from the first, a load could serve now or soon.

        The scheduler's tier-warmth probe for a run of chunk keys. A key
        counts when `lookup(key, local_only=True)` would answer HIT or
        HIT_PENDING, and the count stops at the first key it would not. Like
        that lookup, the probe never asks the global registry, pins nothing
        and stashes nothing.

        It asks the store once for the whole run instead of once per key: the
        store answers with the resident prefix of what it was asked, host pool
        first and then the storage tier for the tail, and the storage tier
        batches its existence checks and stops at its first absent block.
        Keys with a save in flight count without a store call, as in `lookup`,
        so the store is asked once per run of keys between them.

        One difference from a per-key lookup: past the first block the host
        pool lacks, only the storage tier answers, so a host-pool block that
        follows a storage-tier miss ends the count. Every completed save is
        also written to the storage tier, so this takes storage files pruned
        while the host pool still holds their blocks. The probe then ranks the
        request colder than a load would serve it; it never ranks it warmer.
        """
        keys = list(keys)
        warm = 0
        i = 0
        n_keys = len(keys)
        inflight = self._inflight_store_keys
        factor = self._device_block_size_factor
        servable = self._servable_statuses
        hbm_status = self._block_status.HBM
        hash_to_admission = self._hash_to_admission
        while i < n_keys:
            if keys[i] in inflight:
                warm += 1
                i += 1
                continue
            j = i
            while j < n_keys and keys[j] not in inflight:
                j += 1
            run_len = j - i
            flat_subs = self._expand_keys(keys[i:j])
            matches = self._probe(flat_subs)
            n_matches = len(matches)
            answered = 0
            if factor == 1:
                for idx in range(min(run_len, n_matches)):
                    sub_hash, block = matches[idx]
                    st_val = block.status
                    if st_val in servable or (
                        st_val == hbm_status and sub_hash in hash_to_admission
                    ):
                        answered += 1
                    else:
                        break
            else:
                pos = 0
                for _ in range(run_len):
                    end = pos + factor
                    if end > n_matches:
                        break
                    ok = True
                    for idx in range(pos, end):
                        sub_hash, block = matches[idx]
                        st_val = block.status
                        if st_val in servable or (
                            st_val == hbm_status and sub_hash in hash_to_admission
                        ):
                            continue
                        ok = False
                        break
                    if not ok:
                        break
                    pos = end
                    answered += 1
            warm += answered
            if answered < run_len:
                break
            i = j
        return warm

    def _count_warm_prefix(
        self, run: list[list[bytes]], matches: list[tuple[bytes, Any]]
    ) -> int:
        """The leading keys of `run` (each a list of sub-hashes) that `matches`
        covers in full with blocks a load can serve now or soon."""
        status = self._block_status
        servable = (status.HOST, status.HOST_AND_HBM, status.SHARED_STORAGE)
        pos = 0
        count = 0
        for subs in run:
            chunk = matches[pos : pos + len(subs)]
            if len(chunk) < len(subs):
                break
            for sub_hash, block in chunk:
                if block.status in servable:
                    continue
                if block.status == status.HBM and sub_hash in self._hash_to_admission:
                    # A save in flight: `lookup` answers HIT_PENDING.
                    continue
                return count
            pos += len(subs)
            count += 1
        return count

    def touch(self, keys, req_context: ReqContext) -> None:
        # A lookup pins what it finds and releasing drops the entry back at
        # the Most Recently Used position, so probe-then-release is the touch:
        # it refreshes LRU order and leaves the entry evictable again, holding
        # nothing. A partially resident chain needs no special case — only the
        # entries that were actually found move, and prepare_store re-offers
        # the key on its next appearance.
        #
        # Only host-pool entries were pinned. A SHARED_STORAGE entry holds no
        # pin, and it must not be released: the storage tier answers for the
        # hashes past the first host-pool miss without the host pool having
        # been asked about them, so the pool may still hold the same hash,
        # pinned by an in-flight job, and a release would drop that job's pin.
        #
        # The scheduler touches a request's keys prefix first. Released in
        # that order, the prefix would end up least recent, so the LRU would
        # drop a conversation's head first and strand the rest (a hit needs
        # the prefix). Releasing the tail first leaves the prefix most recent.
        skip = self._skip_pin_statuses
        for key in reversed(list(keys)):
            sub_hashes = self._sub_hashes(key)
            self.store_lookups += 1
            self.store_lookup_keys += len(sub_hashes)
            held = [
                sub_hash
                for sub_hash, block in self._store.lookup(sub_hashes)
                if block.status not in skip
            ]
            if held:
                self._store.release(held)

    def refresh_resident(self, keys: Iterable[OffloadKey]) -> int:
        """Move the host-pool copies of `keys` to the Most Recently Used end,
        in the order given, and return how many whole keys were refreshed.

        Lazy offload calls this for blocks HBM is about to evict while the
        tier already holds them, which `prepare_evicting_store` skips. From
        then on the tier's copy is the only one, but without a refresh it
        keeps the LRU position of its first store, and `touch` never moves it
        while HBM serves the prefix. A long-lived conversation's head is
        stored first, so it would be the first of its chunks the tier evicts,
        stranding the rest (a hit needs the prefix).

        Pass keys in eviction order (the block HBM drops first, first): each
        release lands at the Most Recently Used end, so the last key refreshed
        ends up most recent. A finished request frees its tail block first,
        so its head is refreshed last and outlives its tail, as in `touch`.

        A key with a save in flight is skipped: the save puts it at the Most
        Recently Used end anyway. Only host-pool entries are pinned and
        released; peer (REMOTE) and storage-tier (SHARED_STORAGE) answers hold
        no pin, as in `touch`.
        """
        skip = self._skip_pin_statuses
        whole_statuses = self._whole_host_statuses
        refreshed = 0
        for key in keys:
            if key in self._inflight_store_keys:
                continue
            sub_hashes = self._sub_hashes(key)
            self.store_lookups += 1
            self.store_lookup_keys += len(sub_hashes)
            matches = self._store.lookup(sub_hashes)
            held = [sub_hash for sub_hash, block in matches if block.status not in skip]
            if held:
                self._store.release(held)
            if len(matches) == len(sub_hashes) and all(
                block.status in whole_statuses for _, block in matches
            ):
                refreshed += 1
        return refreshed

    def prepare_load(self, keys, req_context: ReqContext) -> LoadStoreSpec:
        keys = list(keys)
        sub_hashes = self._expand_keys(keys)
        # Split the batch by where the bytes are. A local sub-hash is pinned
        # here so it survives until the load runs; a peer or storage sub-hash
        # carries its slice forward to submit_load_job instead, because such a
        # read borrows nothing from this store — there is no landing capacity
        # to reserve and no local entry to pin.
        #
        # Residency decides, not the stash: a sub-hash the stash calls remote
        # but that is resident here — a concurrent fetch landed it, or another
        # request stored it — is loaded locally, which is both cheaper and the
        # only option once the peer stops advertising it. That is why the batch
        # is walked rather than partitioned in one pass: a lookup answers with
        # the resident PREFIX of what it was asked, stopping at the first hash
        # it cannot find, so each miss is resolved against the stash and the
        # walk resumes after it.
        #
        # A storage tier bends that rule in one place. Past the first host-pool
        # miss the store answers from the storage tier, and its SHARED_STORAGE
        # hits hold no pin and say nothing about the host pool. Looking each of
        # them up again would re-check the whole remainder against storage
        # every time, so a storage run is taken from the stash in one pass: a
        # sub-hash in it that the stash covers is read from where the stash
        # says (a peer or the storage tier) even if it is also resident here.
        # The first one the stash does not cover gets a fresh lookup, which
        # finds it if it is resident.
        #
        # The first host-pool miss itself is known not to be resident, so when
        # the stash does not cover it but this lookup found it in storage — it
        # left the host pool after `lookup` — it is read from storage.
        remote_slices: dict[bytes, object] = {}
        local_hashes: list[bytes] = []
        host_block_of: dict[bytes, int] = {}
        idx = 0
        while idx < len(sub_hashes):
            self.store_lookups += 1
            self.store_lookup_keys += len(sub_hashes) - idx
            matched = self._store.lookup(sub_hashes[idx:])
            local_run = next(
                (
                    i
                    for i, (_, block) in enumerate(matched)
                    if block.status == self._block_status.SHARED_STORAGE
                ),
                len(matched),
            )
            local_hashes.extend(sub_hash for sub_hash, _ in matched[:local_run])
            if self._host_order_dma:
                host_block_of.update(
                    (sub_hash, block.host_block_id)
                    for sub_hash, block in matched[:local_run]
                )
            idx += local_run
            if idx == len(sub_hashes):
                break
            # sub_hashes[idx] missed the host pool; so, perhaps, did the rest
            # of the storage run it starts.
            run_end = idx + max(len(matched) - local_run, 1)
            resolved_to = idx
            for pos in range(idx, run_end):
                block = self._remote_slices.pop(sub_hashes[pos], None)
                if block is None and pos == idx and local_run < len(matched):
                    block = matched[local_run][1]
                if block is None:
                    break
                remote_slices[sub_hashes[pos]] = block
                resolved_to = pos + 1
            if resolved_to == idx:
                # Not resident, not a peer's, not in storage: the entry the
                # lookup promised is gone. Give back the pins taken so far and
                # return an unpinned spec so submit_load_job fails the job
                # cleanly and the blocks recompute.
                if local_hashes:
                    self._store.release(local_hashes)
                logger.warning(
                    "TPURaidenOffloadingConnector: prepare_load lost sub-block "
                    "%d of %d for request %s to eviction; the load job will fail "
                    "cleanly and the blocks recompute",
                    idx + 1,
                    len(sub_hashes),
                    req_context.req_id,
                )
                return RaidenLoadStoreSpec(keys, pinned=False)
            idx = resolved_to
        self._pending_remote_slices.update(remote_slices)
        return RaidenLoadStoreSpec(
            keys,
            host_block_ids=(
                [host_block_of.get(sub_hash, -1) for sub_hash in sub_hashes]
                if self._host_order_dma
                else None
            ),
        )

    def disable_request_stores(self) -> None:
        """Lazy offload: store blocks only on their way out of HBM.

        The scheduler then admits stores through `prepare_evicting_store`
        alone, and `prepare_store` (the request path) offers nothing.
        """
        self._request_stores_enabled = False

    def prepare_store(self, keys, req_context: ReqContext) -> PrepareStoreOutput | None:
        if not self._request_stores_enabled:
            # An empty answer, not None (which counts as an allocation
            # failure): the scheduler advances past these chunks exactly as
            # it does for chunks already stored.
            return PrepareStoreOutput(
                keys_to_store=[],
                store_spec=RaidenLoadStoreSpec([]),
                evicted_keys=[],
            )
        return self._admit_store_keys(keys)

    def prepare_evicting_store(
        self, keys, host_resident: set[OffloadKey] | None = None
    ) -> PrepareStoreOutput | None:
        """Admit stores for HBM blocks the allocator is about to evict.

        The lazy-offload counterpart of `prepare_store`, answered the same
        way: a key already resident or in flight is skipped. `host_resident`,
        when given, receives the skipped keys whose whole chain the probe found
        in the host pool (not on a peer), the answers the lazy incremental scan
        may reuse until `take_lost_keys` reports the key.
        """
        return self._admit_store_keys(keys, host_resident)

    def track_lost_keys(self) -> bool:
        """Start collecting the keys host LRU evictions take from the pool,
        for `take_lost_keys`. Returns False (and collects nothing) when the
        store has no eviction callback, so a loss would go unreported."""
        if not self._supports_eviction_callback:
            return False
        with self._eviction_lock:
            if self._lost_keys is None:
                self._lost_keys = set()
        return True

    def take_lost_keys(self) -> set[OffloadKey]:
        """The keys that lost any sub-hash to a host LRU eviction since the
        previous call (empty unless `track_lost_keys` is on)."""
        with self._eviction_lock:
            lost = self._lost_keys
            if not lost:
                return set()
            self._lost_keys = set()
        return lost

    def _admit_store_keys(
        self, keys, host_resident: set[OffloadKey] | None = None
    ) -> PrepareStoreOutput | None:
        # The Raiden directory is the sole authority on what is stored: probe
        # it per key, so a key whose entries were displaced from the LRU is
        # re-offered here on its next appearance. A key is skipped only when
        # its whole sub-hash chain is host-resident (HOST/HOST_AND_HBM) or
        # cluster-resident (REMOTE — the data exists on a peer; no local
        # re-store). A key found only in the storage tier (SHARED_STORAGE) is
        # offered again on purpose. A storage read that lands also publishes
        # the block into host DRAM, so a key still storage-only here is one
        # that was recomputed — typically because its storage read failed —
        # or whose recall found no host room. The save puts it back in host
        # DRAM and rewrites the files, which also repairs a copy that could
        # not be read.
        keys_to_store: list[OffloadKey] = []
        resident_statuses = self._resident_statuses
        for key in keys:
            if key in self._inflight_store_keys:
                continue
            sub_hashes = self._sub_hashes(key)
            matches = self._probe(sub_hashes)
            if len(matches) == len(sub_hashes) and all(
                block.status in resident_statuses for _, block in matches
            ):
                if host_resident is not None and all(
                    block.status in self._whole_host_statuses for _, block in matches
                ):
                    host_resident.add(key)
                continue
            keys_to_store.append(key)
        if len(keys_to_store) > self._capacity_keys:
            return None
        # Atomic admission happens at job-submit time via insert; in-flight
        # tracking here only stops duplicate admission of the same key from a
        # concurrent request.
        self._inflight_store_keys.update(keys_to_store)
        return PrepareStoreOutput(
            keys_to_store=keys_to_store,
            store_spec=RaidenLoadStoreSpec(keys_to_store),
            evicted_keys=[],
        )

    def _sub_hash_to_offload_key(
        self, sub_hash: bytes
    ) -> tuple[OffloadKey, int] | None:
        """Helper to reverse a Raiden C++ sub_hash to (OffloadKey, sub_idx).

        Structure of sub_hash:
          [key_namespace] + [OffloadKey] + [4-byte sub_idx (big endian)]
        """
        ns_len = len(self._key_namespace)
        if len(sub_hash) < ns_len + 5:
            return None
        if self._key_namespace and not sub_hash.startswith(self._key_namespace):
            return None
        key_bytes = sub_hash[ns_len:-4]
        sub_idx = int.from_bytes(sub_hash[-4:], "big")
        if sub_idx < 0 or sub_idx >= self._device_block_size_factor:
            return None
        return OffloadKey(key_bytes), sub_idx

    def _on_eviction(self, evicted_hashes: list[bytes]) -> None:
        """Callback invoked by Raiden C++ store upon host LRU cache eviction."""
        with self._eviction_lock:
            self.host_evicted_sub_hashes += len(evicted_hashes)
            for sub_hash in evicted_hashes:
                parsed = self._sub_hash_to_offload_key(sub_hash)
                if parsed is None:
                    continue
                key, sub_idx = parsed
                if self._lost_keys is not None:
                    self._lost_keys.add(key)
                sub_indices = self._evicted_sub_hashes.setdefault(key, set())
                if not sub_indices:
                    # Report eviction on the first sub-block loss: the logical
                    # block is no longer intact or retrievable from host cache.
                    self._evicted_keys_queue.append(key)
                    self.host_evicted_keys += 1
                sub_indices.add(sub_idx)
                if len(sub_indices) >= self._device_block_size_factor:
                    self._evicted_sub_hashes.pop(key, None)

    def take_events(self) -> list[OffloadingEvent]:
        with self._eviction_lock:
            if not self._evicted_keys_queue:
                return []
            evicted = list(self._evicted_keys_queue)
            self._evicted_keys_queue.clear()

        return [
            OffloadingEvent(
                keys=evicted,
                medium=Medium.CPU,
                removed=True,
                locality=Locality.LOCAL,
            )
        ]

    def on_schedule_end(self, context: ScheduleEndContext) -> None:
        # Remote slices stashed by lookup() are consumed by prepare_load()
        # within the same scheduler step. A hit that never reaches
        # prepare_load (request aborted, or the scheduler declined it under
        # HBM pressure) would otherwise leave its entries behind forever —
        # and a stale slice popped by a later request could be handed to
        # read_remote. Drop the leftovers each step; a request retried
        # next step re-runs lookup() and repopulates the stash.
        self._remote_slices.clear()

    def reset_cache(self) -> None:
        # Backstop only: TPURaidenOffloadingConnector.reset_cache() reports
        # failure before the upstream scheduler reset can reach this hook.
        # Kept as a raise (not the inherited silent no-op) so any future path
        # that bypasses the connector override cannot falsely report success
        # to POST /reset_prefix_cache?reset_external=true while the Raiden
        # store continues serving cached entries.
        raise NotImplementedError(
            "TPURaidenOffloadingConnector: external cache reset is not supported "
            "by the Raiden offload store."
        )

    def has_pending_work(self) -> bool:
        return bool(self._admissions)

    def shutdown(self) -> None:
        # Unregister first: the callback runs on a Raiden-owned thread and
        # must not fire into a half-torn-down manager while jobs drain.
        if self._supports_eviction_callback:
            try:
                self._store.set_eviction_callback(None)
            except TypeError:
                # pybind11 bindings typed as non-optional std::function reject
                # None; replace with a stateless no-op to detach self.
                self._store.set_eviction_callback(lambda _evicted: None)
        if self._admissions:
            self.drain_jobs(set(self._admissions.keys()))

    # -- job submission bridge (called by the connector scheduler) --------

    def _note_load_runs(self, sub_blocks: int, runs: int, runs_submitted: int) -> None:
        """Counts one ordered local load; logs and restarts the counts once
        _LOAD_RUNS_LOG_INTERVAL_S has passed. Every rank issues the same copies:
        all ranks load the same host and device block ids."""
        counts = self._load_runs
        counts["loads"] += 1
        counts["sub_blocks"] += sub_blocks
        counts["runs"] += runs
        counts["runs_submitted"] += runs_submitted
        now = time.monotonic()
        if now - self._load_runs_t < _LOAD_RUNS_LOG_INTERVAL_S:
            return
        logger.info(
            "TPURaidenOffloadingConnector: load copy runs | wall=%.1fs | loads=%d "
            "sub_blocks=%d runs=%d runs_submitted=%d runs_per_sub_block=%.4f "
            "submitted_per_sub_block=%.4f",
            now - self._load_runs_t,
            counts["loads"],
            counts["sub_blocks"],
            counts["runs"],
            counts["runs_submitted"],
            counts["runs"] / max(counts["sub_blocks"], 1),
            counts["runs_submitted"] / max(counts["sub_blocks"], 1),
        )
        self._load_runs = dict.fromkeys(counts, 0)
        self._load_runs_t = now

    def submit_store_job(
        self, job_id: int, keys: list[OffloadKey], device_block_ids: list[int]
    ) -> None:
        """Admit and launch a store job after all worker ranks acknowledge
        the save fence.

        Atomically admits the batch via insert (pinning pre-existing entries
        in-place, reserving capacity, rolling back on failure), then a
        post-admission lookup picks out the entries this admission inserted
        and dispatches save() for exactly those; completion is tracked
        asynchronously by the finalizer. A directory state that lookup cannot
        account for fails the job closed (rollback + recompute).
        """
        assert len(keys) == len(device_block_ids), (len(keys), len(device_block_ids))
        if self._host_order_dma and keys:
            # Device-block order: the store hands out host blocks in insert
            # order, so a run of consecutive device blocks lands on
            # consecutive host blocks and moves as one copy (`_dma_order`).
            pairs = sorted(zip(device_block_ids, keys), key=lambda p: p[0])
            device_block_ids = [dev for dev, _ in pairs]
            keys = [key for _, key in pairs]
        with self._eviction_lock:
            for key in keys:
                self._evicted_sub_hashes.pop(key, None)
        sub_hashes = self._expand_keys(keys)
        device_ids = self._expand_device_blocks(device_block_ids)
        slices = [
            self._block_id_cls(
                raiden_id=self._raiden_id,
                host_block_id=-1,
                device_block_id=dev_id,
                status=self._block_status.HBM,
            )
            for dev_id in device_ids
        ]
        if not self._store.insert(sub_hashes, slices, on_host=False):
            # Atomically rolled back inside Raiden; no DMA save was issued.
            logger.warning(
                "TPURaidenOffloadingConnector: store job %d: insert rejected %d "
                "sub-blocks (capacity pressure with pinned entries)",
                job_id,
                len(sub_hashes),
            )
            self._inflight_store_keys.difference_update(keys)
            self._finished.append(
                FinishedJob(job_id=job_id, op=AdmissionOp.STORE, success=False)
            )
            return
        to_save = self._newly_inserted_sub_hashes(sub_hashes, device_ids)
        if to_save is None:
            # Broken invariant: unwind the admission and fail the job; the
            # blocks recompute and the key is re-offered on its next miss.
            self._store.release(sub_hashes)
            self._inflight_store_keys.difference_update(keys)
            self._finished.append(
                FinishedJob(job_id=job_id, op=AdmissionOp.STORE, success=False)
            )
            return
        if not to_save:
            # All sub-hashes are already resident: unpin and finish successfully
            # without issuing redundant DMA transfers.
            self._store.release(sub_hashes)
            self._inflight_store_keys.difference_update(keys)
            self._finished.append(
                FinishedJob(job_id=job_id, op=AdmissionOp.STORE, success=True)
            )
            return
        if not self._store.save(to_save):
            # Synchronous launch failure: finalize immediately to revert the
            # admitted entries.
            logger.error(
                "TPURaidenOffloadingConnector: store job %d: save() launch failed "
                "for %d sub-blocks",
                job_id,
                len(to_save),
            )
            self._finalize(
                Admission(
                    job_id=job_id,
                    op=AdmissionOp.STORE,
                    keys=keys,
                    sub_hashes=sub_hashes,
                    pending=set(),
                    failed=True,
                    failed_sub_hashes=list(to_save),
                )
            )
            return
        admission = Admission(
            job_id=job_id,
            op=AdmissionOp.STORE,
            keys=keys,
            sub_hashes=sub_hashes,
            pending=set(to_save),
            saved_sub_hashes=to_save,
            retries_left=_SAVE_RETRIES,
        )
        self._admissions[job_id] = admission
        for sub_hash in to_save:
            self._hash_to_admission[sub_hash] = admission

    def submit_load_job(
        self,
        job_id: int,
        keys: list[OffloadKey],
        device_block_ids: list[int],
        req_id: str,
        pinned: bool = True,
        host_block_ids: Sequence[int] | None = None,
    ) -> None:
        """Launch a load job; entries were pinned in prepare_load.

        `host_block_ids` (from the spec `prepare_load` returned, with
        `TPU_OFFLOAD_HOST_ORDER_DMA`) orders the local transfer (`_dma_order`).
        """
        assert len(keys) == len(device_block_ids), (len(keys), len(device_block_ids))
        if not pinned:
            # prepare_load lost the pin race; nothing is held, so fail the
            # job without touching the store and let vLLM recompute.
            self._finished.append(
                FinishedJob(
                    job_id=job_id,
                    op=AdmissionOp.LOAD,
                    success=False,
                    req_id=req_id,
                    failed_device_block_ids=list(device_block_ids),
                )
            )
            return
        sub_hashes = self._expand_keys(keys)
        device_ids = self._expand_device_blocks(device_block_ids)
        # Partition by where prepare_load found each sub-hash: one that came
        # with a peer or storage slice is read from there, everything else is
        # pinned in the local host pool. The slice is the only record of a peer
        # block — read_remote writes nothing to the local directory, so no live
        # probe could rediscover it. Only the BYTES are non-local: every
        # destination is one of this instance's HBM blocks. The two destination
        # lists are disjoint subsequences of `device_ids`, each preserving its
        # batch's hash-to-block pairing, because load() and read_remote() both
        # require block_hashes[i] to line up with device_block_ids[i]. One
        # read_remote call takes a peer's slices and storage slices together.
        remote_hashes: list[bytes] = []
        remote_slices: list[object] = []
        dst_device_ids_for_remote: list[int] = []
        local_hashes: list[bytes] = []
        dst_device_ids_for_local: list[int] = []
        local_host_ids: list[int] = []
        for i, (sub_hash, dev_id) in enumerate(zip(sub_hashes, device_ids)):
            block = self._pending_remote_slices.pop(sub_hash, None)
            if block is not None:
                remote_hashes.append(sub_hash)
                remote_slices.append(block)
                dst_device_ids_for_remote.append(dev_id)
            else:
                local_hashes.append(sub_hash)
                dst_device_ids_for_local.append(dev_id)
                local_host_ids.append(host_block_ids[i] if host_block_ids else -1)
        if host_block_ids and len(host_block_ids) == len(sub_hashes) and local_hashes:
            runs_submitted = _copy_runs(local_host_ids, dst_device_ids_for_local)
            local_hashes, dst_device_ids_for_local, local_host_ids = _dma_order(
                local_hashes, dst_device_ids_for_local, local_host_ids
            )
            self._note_load_runs(
                len(local_hashes),
                _copy_runs(local_host_ids, dst_device_ids_for_local),
                runs_submitted,
            )

        def _fail_launch(
            what: str, failed_hashes: list[bytes], in_flight: list[bytes]
        ) -> None:
            # failed_hashes is the batch whose launch failed.
            logger.error(
                "TPURaidenOffloadingConnector: load job %d (req %s): %s launch failed "
                "(%d local, %d remote sub-blocks)",
                job_id,
                req_id,
                what,
                len(local_hashes),
                len(remote_hashes),
            )
            admission = Admission(
                job_id=job_id,
                op=AdmissionOp.LOAD,
                keys=keys,
                sub_hashes=sub_hashes,
                pending=set(in_flight),
                failed=True,
                req_id=req_id,
                dst_device_block_ids=list(device_block_ids),
                remote_sub_hashes=set(remote_hashes),
                failed_sub_hashes=list(failed_hashes),
            )
            if in_flight:
                # The other launch already succeeded: the job must stay
                # non-terminal until its transfer resolves, then the
                # finalizer runs the failure cleanup exactly once.
                self._admissions[job_id] = admission
                for sub_hash in in_flight:
                    self._hash_to_admission[sub_hash] = admission
                return
            # Nothing in flight: immediately terminal. The finalizer keeps
            # HOST entries intact, deletes freshly installed REMOTE entries
            # (landing blocks freed, the registry keeps the peer mapping),
            # matching a polled failure.
            self._finalize(admission)

        paced = _LOAD_INFLIGHT_BLOCKS > 0
        if (
            local_hashes
            and not paced
            and not self._store.load(local_hashes, dst_device_ids_for_local)
        ):
            _fail_launch("load()", local_hashes, [])
            return
        if remote_hashes and not self._store.read_remote(
            remote_hashes, remote_slices, dst_device_ids_for_remote
        ):
            _fail_launch("read_remote()", remote_hashes, [] if paced else local_hashes)
            return
        admission = Admission(
            job_id=job_id,
            op=AdmissionOp.LOAD,
            keys=keys,
            sub_hashes=sub_hashes,
            pending=set(sub_hashes),
            req_id=req_id,
            dst_device_block_ids=list(device_block_ids),
            remote_sub_hashes=set(remote_hashes),
        )
        self._admissions[job_id] = admission
        for sub_hash in sub_hashes:
            self._hash_to_admission[sub_hash] = admission
        if paced and local_hashes:
            self._queued_loads.append(
                _QueuedLoad(admission, local_hashes, dst_device_ids_for_local)
            )
            # Launched by the next on_step_started (or poll).

    def on_step_started(self) -> None:
        """Launches queued loads when a step's output arrives, which is when
        the next step has just started its forward on the device. Under
        pipeline parallelism stage 0 uploads the next step's inputs right
        then, so stream_loads_in_wave launches the pieces after them."""
        self._step_started_since_poll = True
        if not self._pipeline:
            self._launch_queued_loads()

    def _engine_waits(self) -> int:
        """How many times the pipeline engine has waited for a step's result
        with this manager's wait hook installed, so far."""
        if self._buffered:
            return self._buffered_waits
        from vllm_torchtpu.distributed import pp_push

        return pp_push.results_read()

    def stream_loads_while_engine_waits(self) -> float | None:
        """Buffered-pipeline engine-wait hook
        (pp_early_load_completion.add_wait_hook): streams load pieces back to
        back (stream_loads) until the step's result arrives. Runs on the
        engine thread, like stream_loads."""
        self._buffered_waits += 1
        return self.stream_loads(math.inf)

    def stream_loads_in_wave(self, wave_start: float, period: float) -> None:
        """Pipeline engine-wait hook (pp_push.add_wait_hook): streams load
        pieces (stream_loads) from _PP_PIECE_LEAD_S after the wave start until
        _PP_PIECE_END of the period, then returns so the engine reads the
        step's result. With no piece in flight the wave launches one
        whatever the window (at the lead when the window reaches it, else at
        once), so loads keep moving behind short or late waves. Runs on the
        engine thread, like stream_loads."""
        deadline = wave_start + _PP_PIECE_END * min(period, _PP_MAX_PERIOD_S)
        first = wave_start + _PP_PIECE_LEAD_S
        if self._queued_loads and not self._local_loads_in_flight:
            now = time.monotonic()
            if now < first < deadline:
                time.sleep(first - now)
            self._launch_queued_loads()
        while self._queued_loads or self._local_loads_in_flight:
            now = time.monotonic()
            if now >= deadline:
                return
            if now < first:
                time.sleep(min(first, deadline) - now)
                continue
            again = self.stream_loads(deadline)
            if again is None:
                return
            time.sleep(max(0.0, min(again, deadline) - time.monotonic()))

    def stream_loads(self, deadline: float) -> float | None:
        """Engine-wait hook: polls the load pieces in flight and launches the
        next one when they have landed and it can land before `deadline` (a
        time.monotonic() value). Returns when to poll again, or None when no
        load is queued or in flight. Its polls also finalize and retry store
        jobs, which is safe on the engine thread (see _STREAM_TICK_S)."""
        if not self._admissions:
            # Nothing can be in flight without an admission to poll.
            self._local_loads_in_flight = 0
        if not self._queued_loads and not self._local_loads_in_flight:
            return None
        if self._local_loads_in_flight:
            launch = self._piece_launch
            self._poll_once()
            if not self._local_loads_in_flight and launch is not None:
                # Only a landing a wait poll saw times a piece: a scheduling
                # poll sees it up to a step late.
                launched, blocks = launch
                elapsed = time.monotonic() - launched
                self._piece_s_per_block = elapsed / blocks
                self._paced["timed"] += 1
                self._paced["timed_blocks"] += blocks
                self._paced_s += elapsed
        now = time.monotonic()
        if not self._local_loads_in_flight and self._queued_loads:
            n = min(_LOAD_INFLIGHT_BLOCKS, len(self._queued_loads[0].sub_hashes))
            if now + n * self._piece_s_per_block < deadline:
                self._launch_queued_loads()
        return now + _STREAM_TICK_S

    def _launch_queued_loads(self) -> None:
        """Launches queued local load sub-blocks, oldest job first, while
        fewer than _LOAD_INFLIGHT_BLOCKS are in flight."""
        while (
            self._queued_loads and self._local_loads_in_flight < _LOAD_INFLIGHT_BLOCKS
        ):
            queued = self._queued_loads[0]
            if queued.admission.failed:
                # The job recomputes anyway; spend no transfer on the rest.
                self._fail_queued_loads({queued.admission.job_id})
                continue
            n = _LOAD_INFLIGHT_BLOCKS - self._local_loads_in_flight
            sub_hashes = queued.sub_hashes[:n]
            device_ids = queued.device_block_ids[:n]
            del queued.sub_hashes[:n]
            del queued.device_block_ids[:n]
            if not queued.sub_hashes:
                self._queued_loads.popleft()
            if self._store.load(sub_hashes, device_ids):
                launched, blocks = self._piece_launch or (time.monotonic(), 0)
                self._piece_launch = (launched, blocks + len(sub_hashes))
                self._local_loads_in_flight += len(sub_hashes)
                self._paced["pieces"] += 1
                self._paced["piece_blocks"] += len(sub_hashes)
                continue
            # Fail the launch and the rest of the job's local part; its
            # transfers already in flight resolve through the polls.
            admission = queued.admission
            unlaunched = sub_hashes + queued.sub_hashes
            if queued.sub_hashes:
                self._queued_loads.popleft()
            logger.error(
                "TPURaidenOffloadingConnector: load job %d (req %s): load() launch "
                "failed (%d of its local sub-blocks not launched)",
                admission.job_id,
                admission.req_id,
                len(unlaunched),
            )
            admission.failed = True
            admission.failed_sub_hashes.extend(unlaunched)
            admission.pending.difference_update(unlaunched)
            if not admission.pending:
                self._finalize(admission)

    def _note_paced_loads(self) -> None:
        """Logs the paced-load counts once _LOAD_RUNS_LOG_INTERVAL_S has
        passed: pieces launched, and the time from launch to landing of the
        pieces a wait poll saw land (a scheduling poll sees one late)."""
        counts = self._paced
        queued = sum(len(q.sub_hashes) for q in self._queued_loads)
        counts["queued_max"] = max(counts["queued_max"], queued)
        now = time.monotonic()
        if now - self._paced_t < _LOAD_RUNS_LOG_INTERVAL_S:
            return
        logger.info(
            "TPURaidenOffloadingConnector: paced loads | wall=%.1fs | pieces=%d "
            "sub_blocks=%d timed=%d timed_sub_blocks=%d ms_per_timed_piece=%.2f "
            "ms_per_sub_block=%.4f queued_max=%d",
            now - self._paced_t,
            counts["pieces"],
            counts["piece_blocks"],
            counts["timed"],
            counts["timed_blocks"],
            1000 * self._paced_s / max(counts["timed"], 1),
            1000 * self._paced_s / max(counts["timed_blocks"], 1),
            counts["queued_max"],
        )
        self._paced = dict.fromkeys(counts, 0)
        self._paced_s = 0.0
        self._paced_t = now

    def _fail_queued_loads(self, job_ids: set[int]) -> None:
        """Fails the unlaunched part of the given load jobs."""
        kept: deque[_QueuedLoad] = deque()
        for queued in self._queued_loads:
            admission = queued.admission
            if admission.job_id not in job_ids:
                kept.append(queued)
                continue
            admission.failed = True
            admission.failed_sub_hashes.extend(queued.sub_hashes)
            admission.pending.difference_update(queued.sub_hashes)
            if not admission.pending:
                self._finalize(admission)
        self._queued_loads = kept

    def on_store_job_cancelled(self, keys: list[OffloadKey]) -> None:
        """A fence-pending (never admitted) store job was cancelled."""
        self._inflight_store_keys.difference_update(keys)

    def is_job_launched(self, job_id: int) -> bool:
        """Whether a job has been admitted+launched and is not yet terminal."""
        return job_id in self._admissions

    # -- finalizer --------------------------------------------------------

    def _finalize(self, admission: Admission) -> None:
        # Launch failures finalize an admission that was never registered,
        # so the pop tolerates absence; both paths share this one terminal
        # transition (cleanup, finished-job report).
        self._admissions.pop(admission.job_id, None)
        for sub_hash in admission.sub_hashes:
            self._hash_to_admission.pop(sub_hash, None)
        success = not (admission.failed or admission.poisoned)
        # Give back only what the job still holds. A transfer that landed
        # already spent its pin and a peer read never took one, so the release
        # covers the admitted entries no transfer accounted for: on a store,
        # the sub-hashes that were pinned in place rather than saved; on any
        # failure, the whole unspent remainder.
        held = self._pins_still_held(admission)
        if held:
            self._store.release(held)
        if admission.op == AdmissionOp.STORE:
            self._inflight_store_keys.difference_update(admission.keys)
            self._finished.append(
                FinishedJob(
                    job_id=admission.job_id, op=AdmissionOp.STORE, success=success
                )
            )
        else:
            self._finished.append(
                FinishedJob(
                    job_id=admission.job_id,
                    op=AdmissionOp.LOAD,
                    success=success,
                    req_id=admission.req_id,
                    failed_device_block_ids=(
                        [] if success else list(admission.dst_device_block_ids)
                    ),
                )
            )

    def _poll_once(self) -> None:
        if not self._admissions:
            return
        has_stores = any(
            admission.op == AdmissionOp.STORE for admission in self._admissions.values()
        )
        has_loads = any(
            admission.op == AdmissionOp.LOAD
            and any(
                sub_hash not in admission.remote_sub_hashes
                for sub_hash in admission.pending
            )
            for admission in self._admissions.values()
        )
        has_remote = any(
            admission.op == AdmissionOp.LOAD
            and any(
                sub_hash in admission.remote_sub_hashes
                for sub_hash in admission.pending
            )
            for admission in self._admissions.values()
        )
        results: list[tuple[list[bytes], list[bytes]]] = []
        if has_stores:
            # Save polls carry two extra lists that annotate why a REMOTE save
            # failed; a hash in either is already in `failed`, and both are
            # empty for the local saves this connector issues.
            done, failed, _pending, _existing, _unregistered = (
                self._store.poll_save_status()
            )
            results.append((done, failed))
        if has_loads:
            done, failed, _pending = self._store.poll_load_status()
            results.append((done, failed))
            self._local_loads_in_flight -= len(done) + len(failed)
            if _LOAD_INFLIGHT_BLOCKS > 0 and self._local_loads_in_flight < 0:
                logger.warning(
                    "TPURaidenOffloadingConnector: load poll reported %d sub-blocks "
                    "more than were launched",
                    -self._local_loads_in_flight,
                )
            if self._local_loads_in_flight < 0:
                self._local_loads_in_flight = 0
            if not self._local_loads_in_flight:
                self._piece_launch = None
        elif self._local_loads_in_flight:
            # No local load is pending, so none is in flight either.
            self._local_loads_in_flight = 0
            self._piece_launch = None
        if has_remote:
            done, failed, _pending = self._store.poll_remote_read_status()
            results.append((done, failed))
        # Keyed by job_id: a mixed batch whose last hashes resolve in the
        # same poll (some done, some failed) must finalize exactly once.
        newly_terminal: dict[int, Admission] = {}
        for done, failed in results:
            for sub_hash in failed:
                admission = self._hash_to_admission.get(sub_hash)
                if admission is None:
                    continue
                admission.failed = True
                admission.failed_sub_hashes.append(sub_hash)
                admission.pending.discard(sub_hash)
                if not admission.pending:
                    newly_terminal[admission.job_id] = admission
            for sub_hash in done:
                admission = self._hash_to_admission.get(sub_hash)
                if admission is None:
                    continue
                if sub_hash not in admission.remote_sub_hashes:
                    # A save or a local load that landed spends the pin the
                    # job was holding for that sub-hash.
                    admission.consumed_sub_hashes.add(sub_hash)
                admission.pending.discard(sub_hash)
                if not admission.pending:
                    newly_terminal[admission.job_id] = admission
        for admission in newly_terminal.values():
            if self._maybe_retry_save(admission):
                continue
            self._finalize(admission)

    def _maybe_retry_save(self, admission: Admission) -> bool:
        """Re-issue the failed subset of a store job's save, at most
        `retries_left` times.

        Safe because a failed save leaves its entries HBM + pinned with the
        host slot freed, and the job stays non-terminal so the connector's
        pending-job gate keeps the source device blocks retained. Committed
        sub-hashes are not re-saved. drain_jobs zeroes retries_left first —
        after a flush the source blocks are about to be reused, so a retry
        would read garbage.

        With a storage tier the failed save also drops the entries' pin, so
        the store refuses the retry's save() and the job fails the way it
        would once out of retries.
        """
        if (
            admission.op != AdmissionOp.STORE
            or not admission.failed
            or admission.retries_left <= 0
        ):
            return False
        retry_hashes = admission.failed_sub_hashes
        admission.retries_left -= 1
        if not self._store.save(retry_hashes):
            logger.error(
                "TPURaidenOffloadingConnector: store job %d: save() retry launch "
                "failed for %d sub-blocks; job fails",
                admission.job_id,
                len(retry_hashes),
            )
            return False
        logger.warning(
            "TPURaidenOffloadingConnector: store job %d: retrying save of %d failed "
            "sub-blocks (%d retries left)",
            admission.job_id,
            len(retry_hashes),
            admission.retries_left,
        )
        admission.pending = set(retry_hashes)
        admission.failed_sub_hashes = []
        admission.failed = False
        return True

    def poll_finished_jobs(self) -> list[FinishedJob]:
        """Poll raiden completion and return newly terminal jobs."""
        self._poll_once()
        # A scheduling pass runs just before the step in flight ends, so a
        # piece launched here would cross the host link beside that step's
        # sampled-token copy back. Launch here only when no step started
        # since the last pass, so loads still move without step outputs.
        if self._pipeline:
            # Pieces stream while the engine waits for step results; launch
            # here only when it has not waited since the last pass, so loads
            # still move while it waits for none (it also fires when the
            # engine schedules twice in a row while filling its batch queue).
            waits = self._engine_waits()
            if waits == self._waits_seen:
                self._launch_queued_loads()
            self._waits_seen = waits
        elif not self._step_started_since_poll:
            self._launch_queued_loads()
        self._step_started_since_poll = False
        if _LOAD_INFLIGHT_BLOCKS > 0:
            self._note_paced_loads()
        finished = self._finished
        self._finished = []
        return finished

    def drain_jobs(self, job_ids: set[int]) -> list[FinishedJob]:
        """Drain in-flight DMA transfers to safely reclaim HBM blocks before reuse.

        Synchronously waits until the specified launched jobs complete (bounded
        by timeout) so active transfers finish before subsequent forward passes
        overwrite the source memory, preventing torn reads and cache corruption.

        On timeout, in-flight admissions are marked as poisoned rather than
        blocking indefinitely. Because Raiden lacks an abort API, poisoned jobs
        remain live until hardware completion, but the finalizer treats them as
        terminal failures to prevent committing corrupted/torn bytes from reused
        blocks. Poisoned jobs are considered drained on subsequent calls.
        """
        # A drained load job's unlaunched part must never launch: its
        # destination blocks are being handed back.
        self._fail_queued_loads(job_ids)
        # Suppress retries for draining jobs: source blocks are being reclaimed,
        # so subsequent reads would transfer invalid/overwritten data.
        for job_id in job_ids:
            admission = self._admissions.get(job_id)
            if admission is not None:
                admission.retries_left = 0
        deadline = time.perf_counter() + _DRAIN_TIMEOUT_S
        drained: list[FinishedJob] = []
        while True:
            self._poll_once()
            drained.extend(f for f in self._finished if f.job_id in job_ids)
            self._finished = [f for f in self._finished if f.job_id not in job_ids]
            live = [
                job_id
                for job_id in job_ids
                if job_id in self._admissions and not self._admissions[job_id].poisoned
            ]
            if not live:
                return drained
            if time.perf_counter() >= deadline:
                for job_id in live:
                    self._admissions[job_id].poisoned = True
                logger.error(
                    "TPURaidenOffloadingConnector: drain timed out after %.1fs; "
                    "poisoned jobs %s (%d keys): their transfers are still in flight "
                    "while their blocks are reused, so they will finalize "
                    "as failures and uncommitted entries revert",
                    _DRAIN_TIMEOUT_S,
                    sorted(live),
                    sum(len(self._admissions[job_id].keys) for job_id in live),
                )
                return drained
            time.sleep(0.0005)


def derive_offload_namespace(
    vllm_config: VllmConfig,
    *,
    kernel_block_size: int,
    per_block_shape: tuple[int, ...] | set[tuple[int, ...]],
    kv_dtype: object,
    device_block_size: int,
    world_size: int,
    num_kv_cache_groups: int,
    num_kv_cache_tensors: int,
    cp_geometry: tuple[int, ...] = (),
    block_major_contract: BlockMajorContract | None = None,
) -> bytes:
    """Derive a deterministic compatibility namespace prefixed to every store and
    registry key.

    Ensures cache keys never collide across incompatible engine deployments by
    hashing all configuration parameters that alter binary KV cache layout:
    - Model identity: model name, revision, quantization.
    - KV cache geometry: KV data type, kernel block size, per-block tensor shape,
      device block size, and cache group/tensor counts.
    - Distributed topology: world size (TP/PP) and context parallelism geometry
      (pcp_size, dcp_size, interleave_size) which alters rank-local token placement.
    - Hash scheme: prefix caching algorithm and namespace version salt.
    - Layout contract: block-major layout version, row bytes, and logical fingerprint.

    Returns:
        A 16-byte SHA-256 digest unique to this engine and layout configuration.
    """
    model_config = vllm_config.model_config
    # A multi-shape layout hands over sets, whose iteration order is not
    # stable across processes -- `torch.dtype` hashes by identity, so
    # `repr({torch.uint8, torch.bfloat16})` differs between runs. Canonicalize
    # to sorted tuples: the namespace must be a pure function of the config,
    # or every restart re-salts the registry keys.
    shape_field: object = (
        tuple(sorted(per_block_shape))
        if isinstance(per_block_shape, (set, frozenset))
        else per_block_shape
    )
    dtype_field: object = (
        tuple(sorted(str(d) for d in kv_dtype))
        if isinstance(kv_dtype, (set, frozenset))
        else str(kv_dtype)
    )
    material_fields = (
        model_config.model,
        model_config.revision,
        model_config.quantization,
        dtype_field,
        kernel_block_size,
        shape_field,
        device_block_size,
        world_size,
        num_kv_cache_groups,
        num_kv_cache_tensors,
        vllm_config.cache_config.prefix_caching_hash_algo,
        "tpu-raiden-offload-ns1",
    ) + cp_geometry
    if block_major_contract is not None:
        # Block-major layout bundles per-block bytes across layers; salt the namespace
        # with the layout fingerprint to isolate cache entries and prevent collisions
        # with layer-major or incompatible bundle geometries.
        material_fields += (
            "tpu-raiden-offload-ns2-block-major",
            block_major_contract.fragment_count,
            block_major_contract.bundle_row_bytes,
            block_major_contract.logical_fingerprint,
        )
    material = repr(material_fields)
    return hashlib.sha256(material.encode()).digest()[:16]


def is_multi_shapes_geometry(per_block_shape: object) -> bool:
    """True when `resolve_kernel_geometry` resolved a multi-shape KV layout.

    A multi-shape layout answers with the *set* of its per-block shapes
    rather than one shape.
    """
    return isinstance(per_block_shape, (set, frozenset))


def _resolve_multi_shapes_kv_geometry(
    kv_cache_config: KVCacheConfig,
) -> tuple[int, set[tuple[int, ...]], set[object], int]:
    from vllm.v1.kv_cache_interface import MLAAttentionSpec, SlidingWindowMLASpec

    groups = kv_cache_config.kv_cache_groups
    for group in groups:
        for leaf in iter_leaf_kv_cache_specs(group.kv_cache_spec):
            assert isinstance(leaf, (MLAAttentionSpec, SlidingWindowMLASpec)), (
                "TPURaidenOffloadingConnector: an aliased KV "
                "layout has only MLA-family layers; got "
                f"{type(leaf).__name__}"
            )

    mla_leaves = [
        leaf
        for group in groups
        for leaf in iter_leaf_kv_cache_specs(group.kv_cache_spec)
        if isinstance(leaf, MLAAttentionSpec)
    ]
    assert mla_leaves
    anchor_block_sizes = sorted({leaf.block_size for leaf in mla_leaves})
    assert len(anchor_block_sizes) == 1
    block_size = anchor_block_sizes[0]

    # One entry per full-attention MLA cache.
    per_block_shapes: set[tuple[int, ...]] = set()
    kv_dtypes: set[object] = set()
    for leaf in mla_leaves:
        shape = (leaf.num_states, leaf.num_kv_heads, leaf.head_size)
        per_block_shapes.add(shape)
        kv_dtypes.add(leaf.dtype)
    return block_size, per_block_shapes, kv_dtypes, block_size


def resolve_attention_geometry(
    vllm_config: VllmConfig, kv_cache_config: KVCacheConfig
) -> tuple[AttentionSpec, int, tuple[int, ...]]:
    """Resolves the attention KV cache geometry from `VllmConfig` and `KVCacheConfig`.

    Returns `(attention_spec, kernel_block_size, per_block_shape)`.

    Supported architectures:
    - Dense models: Defined directly by the single group's full-attention spec.
    - Hybrid (Attention + Mamba) models: Requires TPU's unified block pool, where all
      groups share uniform, attention-sized page rows. Attention geometry defines the
      common row unit, allowing the dense sub-hash expansion to apply uniformly.
    Multi-kv-shape models are handled by `resolve_kernel_geometry`.
    """
    from vllm.v1.kv_cache_interface import AttentionSpec
    from vllm.v1.worker.utils import select_common_block_size

    from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

    groups = kv_cache_config.kv_cache_groups
    assert groups, "TPURaidenOffloadingConnector: no KV cache groups"

    if len(groups) == 1:
        spec0 = groups[0].kv_cache_spec
        assert isinstance(spec0, FullAttentionSpec), (
            "TPURaidenOffloadingConnector: single-group models must be full-attention; "
            f"got {type(spec0).__name__}"
        )
    else:
        # In hybrid models, group 0 may be a Mamba layer; filter for attention groups.
        from vllm_torchtpu.platforms.tpu_block_size_utils import (
            unified_kv_layout_enabled,
        )

        assert unified_kv_layout_enabled(vllm_config), (
            "TPURaidenOffloadingConnector: hybrid models require the unified "
            "block pool (TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL=1)"
        )
        attn_specs = [
            g.kv_cache_spec
            for g in groups
            if isinstance(g.kv_cache_spec, AttentionSpec)
        ]
        assert attn_specs, (
            "TPURaidenOffloadingConnector: hybrid model has no attention KV group"
        )
        spec0 = attn_specs[0]
        assert all(
            (s.block_size, s.num_kv_heads, s.head_size, s.dtype, s.page_size_bytes)
            == (
                spec0.block_size,
                spec0.num_kv_heads,
                spec0.head_size,
                spec0.dtype,
                spec0.page_size_bytes,
            )
            for s in attn_specs
        ), "TPURaidenOffloadingConnector: attention groups disagree on geometry"
        # Ensure all groups share the unified pool's padded page size.
        assert all(
            g.kv_cache_spec.page_size_bytes == spec0.page_size_bytes for g in groups
        ), (
            "TPURaidenOffloadingConnector: unified pool groups must share one "
            "padded page size"
        )

    from vllm.config import set_current_vllm_config

    attn_backend = TpuPlatform._find_non_ssm_backend(vllm_config)
    if attn_backend is None:
        # In the EngineCore process, the model is not instantiated, so
        # _find_non_ssm_backend returns None. Resolve the attention backend
        # directly via get_attn_backend using the model configuration.
        from vllm.v1.attention.selector import get_attn_backend

        model_config = vllm_config.model_config
        with set_current_vllm_config(vllm_config):
            attn_backend = get_attn_backend(
                head_size=model_config.get_head_size(),
                dtype=cast("torch.dtype", model_config.dtype),
                kv_cache_dtype=vllm_config.cache_config.cache_dtype,
                use_mla=model_config.use_mla,
            )
    assert attn_backend is not None, (
        "TPURaidenOffloadingConnector: requires a non-SSM attention backend"
    )
    assert not attn_backend.is_ssm(), (
        "TPURaidenOffloadingConnector: resolved attention backend is SSM: "
        f"{attn_backend.get_name()}"
    )
    # Both calls resolve the KV cache layout, which falls through to the KV
    # connector and so needs a current config.
    with set_current_vllm_config(vllm_config):
        kernel_block_size = select_common_block_size(spec0.block_size, [attn_backend])
        full_5d_shape = attn_backend.get_kv_cache_shape(
            num_blocks=1,
            block_size=kernel_block_size,
            num_kv_heads=spec0.num_kv_heads,
            head_size=spec0.head_size,
            cache_dtype_str=spec0.dtype,
        )
    per_block_shape = tuple(full_5d_shape[1:])
    return spec0, kernel_block_size, per_block_shape


def resolve_kernel_geometry(
    vllm_config: VllmConfig, kv_cache_config: KVCacheConfig
) -> tuple[int, tuple[int, ...] | set[tuple[int, ...]], object, int]:
    """Resolve physical TPU kernel geometry:
    (kernel_block_size, per_block_shape, kv_dtype, device_block_size).

    Shared between the scheduler (capacity sizing, sub-hash factor) and worker ranks
    (device view reconstruction) to guarantee exact geometry parity.
    """
    if has_multi_shapes_kv_caches(vllm_config):
        return _resolve_multi_shapes_kv_geometry(kv_cache_config)
    spec0, kernel_block_size, per_block_shape = resolve_attention_geometry(
        vllm_config, kv_cache_config
    )
    if unified_block_major_enabled(vllm_config):
        # Register the block-major unified pool at scheduler-block granularity:
        # each Raiden block corresponds to one manager block containing `split`
        # kernel blocks per region so each block transfers as a single DMA.
        from vllm_torchtpu.kv_cache_materializer import resolve_block_major_pool_layout

        layout = resolve_block_major_pool_layout(kv_cache_config, kernel_block_size)
        return (
            spec0.block_size,
            (layout.split,) + per_block_shape,
            spec0.dtype,
            spec0.block_size,
        )
    return kernel_block_size, per_block_shape, spec0.dtype, spec0.block_size


class RaidenStoreOffloadingWorker(OffloadingWorker):
    """Worker-side endpoint that registers local TPU HBM device buffers with
    the Controller.

    Acts as a passive DMA target for controller-driven transfers. Offload jobs are
    managed centrally by the controller and never dispatched to workers directly;
    the worker submit hooks assert fail loudly if invoked.

    Registration is eager but asynchronous: worker initialization occurs
    before the scheduler creates the controller server, so a background
    thread probes the controller endpoint and registers as soon as it is
    reachable — normally while engine init is still loading/compiling, which
    keeps the host-pool allocation and registration RPCs off the first
    request's critical path. The scheduler side blocks KVCacheStore
    construction on all ranks registering, so a rank that cannot register
    fails engine startup when that barrier times out — and conversely, no
    inference step can ever run unregistered, so there is no per-step
    registration hook.
    """

    def __init__(
        self,
        kv_caches: CanonicalKVCaches,
        *,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        host_blocks_to_allocate: int,
        controller_address: str,
        rank: int,
        block_major_contract: BlockMajorContract | None = None,
        # This rank's storage-tier config, from
        # `build_worker_storage_backend_config`. Empty registers no storage
        # backend, which is right only when the store has no storage tier:
        # with one, every save needs every worker to write its shard.
        backend_configs: Sequence[object] = (),
    ):
        import numpy as np
        import torch

        # Set before either branch below starts the registration thread.
        self._backend_configs = list(backend_configs)

        (kernel_block_size, per_block_shape, kv_dtype, device_block_size) = (
            resolve_kernel_geometry(vllm_config, kv_cache_config)
        )
        assert device_block_size % kernel_block_size == 0
        device_block_size_factor = device_block_size // kernel_block_size

        if is_multi_shapes_geometry(per_block_shape):
            # Branch for models whose kv cache consists of multiple tensors
            # with different shapes. The resolved shapes describe those
            # arrays but do not tile a common row, so registration walks the
            # canonical tensors instead of computing bytes per kernel block.
            assert block_major_contract is None, (
                "block-major bundling not yet implemented for this code path"
            )
            assert device_block_size_factor == 1
            device_tensors: list[torch.Tensor] = []
            for kv_cache_tensor in kv_caches.tensors:
                int8_view = kv_cache_tensor.tensor
                page_size_bytes = kv_cache_tensor.page_size_bytes
                storage_bytes = int8_view.numel() * int8_view.element_size()
                assert storage_bytes == int8_view.shape[0] * page_size_bytes, (
                    "canonical KV array is not whole pages: "
                    f"storage_bytes={storage_bytes}, "
                    f"rows={int8_view.shape[0]}, page={page_size_bytes}"
                )
                device_tensors.append(int8_view)
            self._init_registration(
                device_tensors, host_blocks_to_allocate, controller_address, rank
            )
            return

        assert isinstance(per_block_shape, tuple)
        assert isinstance(kv_dtype, torch.dtype)
        bytes_per_kernel_block = (
            int(np.prod(per_block_shape))
            * torch.empty(0, dtype=kv_dtype).element_size()
        )

        if block_major_contract is not None:
            # Block-major registration: Register the entire multi-layer bundle as a
            # single canonical storage ([kernel_blocks, F, *R]). Raiden views the bundle
            # as 1 block array, executing 1 hardware DMA per block transfer rather than
            # F DMAs.
            #
            # Safety invariants:
            # - Consistent row geometry: Validates that fragment_row_bytes matches
            #   physical row bytes.
            # - Deployment protection: Layer-major peers registering fragment_row_bytes
            #   are rejected by Raiden's block_array_bytes consistency check against
            #   our bundle_row_bytes.
            assert block_major_contract.fragment_row_bytes == bytes_per_kernel_block, (
                "block-major contract kernel-row bytes "
                f"{block_major_contract.fragment_row_bytes} != "
                f"resolved geometry {bytes_per_kernel_block}"
            )
            assert len(kv_caches.tensors) == 1, (
                "block-major requires the device bundle to be one canonical "
                f"storage; got {len(kv_caches.tensors)} — the runner did not "
                "materialize the [kernel_blocks, F, *R] bundle"
            )
            per_block_shape = (block_major_contract.fragment_count,) + per_block_shape
            bytes_per_kernel_block = block_major_contract.bundle_row_bytes

        # Rebuild typed tensor views shaped by physical kernel blocks from the
        # underlying storage, ensuring leading dimensions match DMA tile layouts.
        device_tensors: list[torch.Tensor] = []
        for kv_cache_tensor in kv_caches.tensors:
            # Verify that one canonical scheduler page equals exactly
            # device_block_size_factor physical kernel rows. For hybrid models
            # using the unified pool, this confirms that all group pages are
            # uniformly padded and fungible across pool rows.
            assert kv_cache_tensor.page_size_bytes == (
                device_block_size_factor * bytes_per_kernel_block
            ), (
                "canonical page size does not match the kernel-row "
                f"geometry: page={kv_cache_tensor.page_size_bytes}, "
                f"factor={device_block_size_factor}, "
                f"kernel_row_bytes={bytes_per_kernel_block}"
            )
            int8_view = kv_cache_tensor.tensor
            storage_bytes = int8_view.numel() * int8_view.element_size()
            assert storage_bytes % bytes_per_kernel_block == 0, (
                "KV cache storage must contain whole physical kernel blocks:"
                f" storage_bytes={storage_bytes}, "
                f"bytes_per_kernel_block={bytes_per_kernel_block}"
            )
            num_kernel_blocks = storage_bytes // bytes_per_kernel_block
            assert num_kernel_blocks == (
                int8_view.shape[0] * device_block_size_factor
            ), (
                "canonical KV cache geometry does not match physical "
                f"kernel-block geometry: canonical={int8_view.shape[0]}, "
                f"factor={device_block_size_factor}, "
                f"kernel_blocks={num_kernel_blocks}"
            )
            device_tensors.append(
                torch.empty(0, dtype=kv_dtype, device=int8_view.device)
                .set_(int8_view.untyped_storage())
                .view((num_kernel_blocks,) + per_block_shape)
            )

        self._init_registration(
            device_tensors, host_blocks_to_allocate, controller_address, rank
        )

    def _init_registration(
        self,
        device_tensors: list[torch.Tensor],
        host_blocks_to_allocate: int,
        controller_address: str,
        rank: int,
    ) -> None:
        # Hold strong references to ensure PyTorch tensors remain allocated
        # while Raiden C++ retains raw pointers to their underlying storage.
        self._device_tensors = [[t] for t in device_tensors]
        self._host_blocks_to_allocate = host_blocks_to_allocate
        self._controller_address = controller_address
        self._rank = rank
        self._mgr = None
        self._stop_registration = threading.Event()
        self._register_thread = threading.Thread(
            target=self._register_loop,
            name=f"raiden-offload-register-rank{rank}",
            daemon=True,
        )
        self._register_thread.start()

    def _controller_reachable(self) -> bool:
        """TCP-probe the controller endpoint (a listening server is a
        precondition for registering, not proof of registration)."""
        host, _, port = self._controller_address.rpartition(":")
        host = host.strip("[]")
        try:
            with socket.create_connection((host, int(port)), timeout=1.0):
                return True
        except OSError:
            return False

    def _register_loop(self) -> None:
        """Background registration: wait for the controller server to come up
        (it is created scheduler-side after this worker), then register.

        Retries with backoff until it succeeds or shutdown() stops it. The
        verdict lives scheduler-side: KVCacheStore construction blocks until
        every rank has registered and fails engine startup on timeout, so
        this loop only has to keep trying, never to give up or escalate.
        """
        delay = 0.5
        next_note = time.monotonic() + 30.0
        while not self._stop_registration.is_set():
            if self._controller_reachable():
                try:
                    from tpu_sync.api.torch import kv_cache_manager as _kcm

                    # Registers the storage backend this rank writes its
                    # shards through; omitted when there is no storage tier.
                    # Any, not the inferred list type: a type checker matches
                    # an unpacked dict's value type against every keyword
                    # parameter the call does not pass explicitly.
                    storage_kwargs: dict[str, Any] = (
                        {"backend_configs": self._backend_configs}
                        if self._backend_configs
                        else {}
                    )
                    self._mgr = _kcm.KVCacheManager(
                        kv_caches=self._device_tensors,
                        local_control_port=0,
                        host_blocks_to_allocate=self._host_blocks_to_allocate,
                        raiden_worker_port=0,
                        raiden_controller_address=self._controller_address,
                        worker_id=f"shard_{self._rank}",
                        node_id=self._rank,
                        **storage_kwargs,
                    )
                    logger.info(
                        "TPURaidenOffloadingConnector: rank %d registered with offload "
                        "controller at %s (%d host kernel blocks%s)",
                        self._rank,
                        self._controller_address,
                        self._host_blocks_to_allocate,
                        ", storage tier on" if self._backend_configs else "",
                    )
                    return
                except Exception:
                    # A persistent failure escalates via the
                    # scheduler's construction barrier timeout.
                    logger.warning(
                        "TPURaidenOffloadingConnector: rank %d: background "
                        "registration attempt failed; retrying in %.1fs",
                        self._rank,
                        delay,
                        exc_info=True,
                    )
            elif time.monotonic() >= next_note:
                # The unreachable case produces no exception to log, so this
                # throttled note is its only signal (and names the probed
                # address, the thing a misconfigured recipe gets wrong).
                logger.warning(
                    "TPURaidenOffloadingConnector: rank %d: offload controller at %s "
                    "not reachable yet; still probing (the scheduler's "
                    "registration barrier will fail engine startup if "
                    "registration does not succeed in time)",
                    self._rank,
                    self._controller_address,
                )
                next_note = time.monotonic() + 30.0
            self._stop_registration.wait(delay)
            delay = min(delay * 2, 5.0)

    def submit_store(self, job_id, src_spec, dst_spec) -> bool:
        raise AssertionError(
            "TPURaidenOffloadingConnector: submit_store reached a worker; "
            "transfers are controller-driven and jobs must be stripped scheduler-side"
        )

    def submit_load(self, job_id, src_spec, dst_spec) -> bool:
        raise AssertionError(
            "TPURaidenOffloadingConnector: submit_load reached a worker; transfers are "
            "controller-driven and jobs must be stripped scheduler-side"
        )

    def get_finished(self) -> list[TransferResult]:
        return []

    def wait(self, job_ids: set[int]) -> None:
        # No-op on workers: jobs are drained centrally on the controller.
        return

    def shutdown(self) -> None:
        self._stop_registration.set()
        self._register_thread.join(timeout=5.0)
        self._mgr = None


# -- storage tier ---------------------------------------------------------------

# kv_connector_extra_config keys for the storage tier. A non-empty value wins
# over the environment variable named by the key in upper case, where there is
# one; raiden_storage_properties and RAIDEN_STORAGE_PROPERTIES merge key by key.
_STORAGE_PATH_KEY = "raiden_storage_path"
_STORAGE_TYPE_KEY = "raiden_storage_type"
_STORAGE_CAPACITY_GB_KEY = "raiden_storage_capacity_gb"
_STORAGE_MODEL_NAME_KEY = "raiden_storage_model_name"
_STORAGE_PROPERTIES_KEY = "raiden_storage_properties"
# Experimental, for testing only: see resolve_storage_config.
_STORAGE_SKIP_PARALLELISM_CHECK_KEY = (
    "experimental_raiden_storage_skip_parallelism_check"
)

# The only storage backend type raiden accepts today.
_POSIX_STORAGE_TYPE = "posix"

# Backend properties the connector sets itself, mapped to where each comes
# from. The pass-through properties may not set them, so each has one source.
_MANAGED_STORAGE_PROPERTIES = {
    "root_dir": f"{_STORAGE_PATH_KEY} / RAIDEN_STORAGE_PATH",
    "model_name": _STORAGE_MODEL_NAME_KEY,
    "capacity_bytes": f"{_STORAGE_CAPACITY_GB_KEY} / RAIDEN_STORAGE_CAPACITY_GB",
    "tp_size": "the parallel config",
    "tp_rank": "the parallel config",
    "pcp_size": "the parallel config",
    "pcp_rank": "the parallel config",
    "pp_size": "the parallel config",
    "pp_rank": "the parallel config",
}


@dataclass(frozen=True)
class RaidenStorageConfig:
    """Resolved settings for the storage tier behind the host DRAM pool.

    Each rank writes its shard of a block to
    `<root_dir>/<model_name>/<topology_dir>/...`, where `<topology_dir>` joins
    `pp<P>_r<p>`, `pcp<C>_r<c>`, and `tp<T>_r<t>` for the declared axes from
    `StorageRankCoords` (always `tp`, plus `pcp` and `pp` when greater than 1).
    Raiden replaces characters outside `[A-Za-z0-9._-]` in `model_name` with `_`.
    """

    storage_type: str
    root_dir: str
    model_name: str
    # Reported to raiden as the tier's capacity; 0 leaves it unset. Raiden
    # does not enforce it, and nothing deletes files from root_dir.
    capacity_bytes: int = 0
    # Further backend properties as (key, value) pairs sorted by key, passed
    # to the store and every worker unread, so a new backend tunable needs no
    # change here. The store's metadata cache (metadata_cache_max_entries,
    # metadata_cache_ttl_secs) is set this way too; workers check those but
    # do not use them. Raiden checks every value when it builds the backend.
    properties: tuple[tuple[str, str], ...] = ()


def _storage_setting(extra_config: Mapping[str, Any], key: str, env_value: str) -> str:
    """One storage setting: a non-empty extra-config value, else the env value."""
    value = extra_config.get(key)
    value = "" if value is None else str(value).strip()
    return value or env_value


def _parse_storage_capacity(value: str) -> int:
    """GiB as a string -> bytes. "" means unset and reads as 0."""
    if not value:
        return 0
    try:
        gib = float(value)
    except ValueError:
        gib = math.nan
    if not (math.isfinite(gib) and gib > 0):
        raise ValueError(
            "TPURaidenOffloadingConnector: storage capacity "
            f"({_STORAGE_CAPACITY_GB_KEY} / RAIDEN_STORAGE_CAPACITY_GB) must be "
            f"a positive number of GiB, got {value!r}"
        )
    return int(gib * (1 << 30))


def _parse_storage_flag(value: Any, *, default: bool, what: str) -> bool:
    """A yes/no setting from extra config: a boolean, or one of the strings
    env_bool takes for an env var. None or "" reads as `default`; anything
    else raises, as a misspelled env var does. `what` names the setting."""
    if isinstance(value, bool):
        return value
    text = "" if value is None else str(value).strip().lower()
    if not text:
        return default
    if text in ("true", "1", "yes", "on"):
        return True
    if text in ("false", "0", "no", "off"):
        return False
    raise ValueError(
        f"TPURaidenOffloadingConnector: {what} must be true or false, got {value!r}"
    )


def _parse_storage_properties(value: Any, source: str) -> dict[str, str]:
    """Pass-through backend properties from one source: a mapping, or a
    string of comma-separated key=value pairs.

    Only their shape is checked; raiden checks the values. Each becomes the
    string raiden takes, a boolean "true" or "false". An empty value leaves
    its key out, so the other source or raiden's default applies.
    """
    where = f"TPURaidenOffloadingConnector: storage properties ({source})"
    if value is None or isinstance(value, Mapping):
        items = list((value or {}).items())
    elif isinstance(value, str):
        items = []
        for item in filter(str.strip, value.split(",")):
            key, sep, item_value = item.partition("=")
            if not sep:
                raise ValueError(f"{where}: {item.strip()!r} is not key=value")
            items.append((key, item_value))
    else:
        raise ValueError(
            f"{where} must be a mapping or a string of key=value pairs, got "
            f"{type(value).__name__}"
        )
    properties: dict[str, str] = {}
    for key, item_value in items:
        key = str(key).strip()
        if key in _MANAGED_STORAGE_PROPERTIES:
            raise ValueError(
                f"{where}: {key!r} is set by the connector, from "
                f"{_MANAGED_STORAGE_PROPERTIES[key]}"
            )
        if not key or key in properties:
            raise ValueError(f"{where}: empty or repeated key {key!r}")
        if isinstance(item_value, bool):
            item_value = "true" if item_value else "false"
        elif item_value is None or isinstance(item_value, int | float):
            item_value = "" if item_value is None else str(item_value)
        elif not isinstance(item_value, str):
            raise ValueError(
                f"{where}: {key!r} must be a string, number or boolean, got "
                f"{type(item_value).__name__}"
            )
        if item_value.strip():
            properties[key] = item_value.strip()
    return properties


def _ensure_writable_dir(path: str) -> None:
    """Create `path` if needed and check that this process can write to it,
    so a bad directory stops startup instead of failing every save."""
    try:
        os.makedirs(path, exist_ok=True)
    except OSError as exc:
        raise ValueError(
            "TPURaidenOffloadingConnector: cannot create storage directory "
            f"{path!r}: {exc}"
        ) from exc
    if not os.access(path, os.W_OK | os.X_OK):
        raise ValueError(
            f"TPURaidenOffloadingConnector: storage directory {path!r} is not "
            "writable by this process"
        )


def resolve_storage_config(
    extra_config: Mapping[str, Any],
    *,
    model_name: str,
    pp_size: int,
) -> RaidenStorageConfig | None:
    """Read and check the storage-tier settings. None means the tier is off.

    The tier is on when a storage path is set, through `raiden_storage_path`
    in kv_connector_extra_config or RAIDEN_STORAGE_PATH; the other settings
    are read only then. Every check raises ValueError, so a bad setting stops
    engine startup: raiden itself would only log it, and every save would
    fail.

    Pipeline parallelism is refused by default until end-to-end validation
    completes. For testing only,
    `experimental_raiden_storage_skip_parallelism_check` or
    EXPERIMENTAL_RAIDEN_STORAGE_SKIP_PARALLELISM_CHECK turns that refusal
    into a warning.
    """
    root_dir = _storage_setting(
        extra_config, _STORAGE_PATH_KEY, envs.RAIDEN_STORAGE_PATH
    )
    if not root_dir:
        return None
    storage_type = (
        _storage_setting(extra_config, _STORAGE_TYPE_KEY, envs.RAIDEN_STORAGE_TYPE)
        or _POSIX_STORAGE_TYPE
    ).lower()
    if storage_type != _POSIX_STORAGE_TYPE:
        raise ValueError(
            f"TPURaidenOffloadingConnector: storage type {storage_type!r} "
            f"({_STORAGE_TYPE_KEY} / RAIDEN_STORAGE_TYPE) is not supported; the "
            f"only type is {_POSIX_STORAGE_TYPE!r}"
        )
    if not os.path.isabs(root_dir):
        raise ValueError(
            f"TPURaidenOffloadingConnector: storage path {root_dir!r} "
            f"({_STORAGE_PATH_KEY} / RAIDEN_STORAGE_PATH) must be absolute"
        )
    skip_parallelism_check = _parse_storage_flag(
        extra_config.get(_STORAGE_SKIP_PARALLELISM_CHECK_KEY),
        default=envs.EXPERIMENTAL_RAIDEN_STORAGE_SKIP_PARALLELISM_CHECK,
        what=_STORAGE_SKIP_PARALLELISM_CHECK_KEY,
    )
    if pp_size > 1:
        problem = (
            "the storage tier does not support pipeline parallelism by default "
            f"(pp_size={pp_size})"
        )
        if not skip_parallelism_check:
            raise ValueError(
                f"TPURaidenOffloadingConnector: {problem}. For testing only, "
                f"{_STORAGE_SKIP_PARALLELISM_CHECK_KEY} / "
                "EXPERIMENTAL_RAIDEN_STORAGE_SKIP_PARALLELISM_CHECK skips this "
                "check."
            )
        logger.warning(
            "TPURaidenOffloadingConnector: %s. Starting anyway, because the "
            "experimental skip of this check is set. Use it for testing only.",
            problem,
        )
    if not os.environ.get("PYTHONHASHSEED"):
        raise ValueError(
            "TPURaidenOffloadingConnector: the storage tier requires "
            "PYTHONHASHSEED to be set, to the same value on every engine that "
            "shares the directory: unseeded engines derive fresh block hashes "
            "on every start, so nothing they write could be found again."
        )
    capacity_bytes = _parse_storage_capacity(
        _storage_setting(
            extra_config, _STORAGE_CAPACITY_GB_KEY, envs.RAIDEN_STORAGE_CAPACITY_GB
        )
    )
    properties = _parse_storage_properties(
        envs.RAIDEN_STORAGE_PROPERTIES, "RAIDEN_STORAGE_PROPERTIES"
    )
    properties.update(
        _parse_storage_properties(
            extra_config.get(_STORAGE_PROPERTIES_KEY), _STORAGE_PROPERTIES_KEY
        )
    )
    root_dir = os.path.normpath(root_dir)
    _ensure_writable_dir(root_dir)
    return RaidenStorageConfig(
        storage_type=storage_type,
        root_dir=root_dir,
        model_name=(
            _storage_setting(extra_config, _STORAGE_MODEL_NAME_KEY, "") or model_name
        ),
        capacity_bytes=capacity_bytes,
        properties=tuple(sorted(properties.items())),
    )


@dataclass(frozen=True)
class StorageRankCoords:
    """Where one rank's shards sit in the storage layout.

    Raiden keys storage directories by the declared parallelism axes in order
    `pp`, `pcp`, `tp`: `<axis><size>_r<rank>` joined by `_`. `tp` is always
    declared; `pcp` and `pp` are declared when their size exceeds 1, keeping
    pure-TP directory names unchanged (`tp<T>_r<t>`).
    """

    tp_rank: int
    tp_size: int
    pcp_rank: int = 0
    pcp_size: int = 1
    pp_rank: int = 0
    pp_size: int = 1

    def __post_init__(self) -> None:
        for name, rank, size in (
            ("TP", self.tp_rank, self.tp_size),
            ("PCP", self.pcp_rank, self.pcp_size),
            ("PP", self.pp_rank, self.pp_size),
        ):
            if not 0 <= rank < size:
                raise ValueError(
                    f"TPURaidenOffloadingConnector: storage {name} rank {rank} "
                    f"is outside [0, {size})"
                )

    @property
    def storage_rank(self) -> int:
        """Which of a block's shard files this rank writes."""
        return (
            self.pp_rank * (self.pcp_size * self.tp_size)
            + self.pcp_rank * self.tp_size
            + self.tp_rank
        )

    @property
    def storage_size(self) -> int:
        """How many shard files a block has."""
        return self.pp_size * self.pcp_size * self.tp_size


def worker_storage_rank_coords() -> StorageRankCoords:
    """This worker's storage coordinates, read from its TP, PCP, and PP groups.

    Not from the world rank: with data parallelism that counts the ranks of
    every replica, while storage paths are per TP, PCP, and PP rank.
    """
    from vllm.distributed import parallel_state

    from vllm_torchtpu.distributed.pcp import get_pcp_rank, get_pcp_world_size

    pp_group = parallel_state.get_pp_group()
    return StorageRankCoords(
        tp_rank=parallel_state.get_tensor_model_parallel_rank(),
        tp_size=parallel_state.get_tensor_model_parallel_world_size(),
        pcp_rank=get_pcp_rank(),
        pcp_size=get_pcp_world_size(),
        pp_rank=pp_group.rank_in_group,
        pp_size=pp_group.world_size,
    )


def _new_storage_backend_config(impl: Any, storage: RaidenStorageConfig) -> Any:
    backend_config_cls = getattr(impl, "BackendConfig", None)
    if backend_config_cls is None:
        raise RuntimeError(
            "TPURaidenOffloadingConnector: the installed tpu_sync has no "
            "BackendConfig, so it cannot configure the storage tier; upgrade "
            "tpu-sync-torch or unset the storage path"
        )
    cfg = backend_config_cls()
    cfg.type = storage.storage_type
    for key, value in storage.properties:
        cfg.set_property(key, value)
    cfg.set_property("root_dir", storage.root_dir)
    cfg.set_property("model_name", storage.model_name)
    if storage.capacity_bytes:
        cfg.set_property("capacity_bytes", str(storage.capacity_bytes))
    return cfg


def build_store_storage_backend_config(
    impl: Any, storage: RaidenStorageConfig, coords: StorageRankCoords
) -> Any:
    """The scheduler-side store's config for the storage tier.

    The store decides whether storage has a block by looking for the block's
    shard files across every declared parallelism axis (`tp`, and `pcp` or `pp`
    when greater than 1).
    """
    cfg = _new_storage_backend_config(impl, storage)
    parallelism = impl.ParallelismConfig()
    parallelism.tp_size = coords.tp_size
    if coords.pcp_size > 1:
        parallelism.pcp_size = coords.pcp_size
    if coords.pp_size > 1:
        parallelism.pp_size = coords.pp_size
    cfg.parallelism = parallelism
    return cfg


def build_worker_storage_backend_config(
    impl: Any, storage: RaidenStorageConfig, coords: StorageRankCoords
) -> Any:
    """One worker's config for the storage tier: which shard file of each
    block it writes, passed as its coordinates on each declared parallelism
    axis (`tp`, and `pcp` or `pp` when greater than 1).
    """
    cfg = _new_storage_backend_config(impl, storage)
    parallelism = impl.ParallelismConfig()
    parallelism.tp_rank = coords.tp_rank
    parallelism.tp_size = coords.tp_size
    if coords.pcp_size > 1:
        parallelism.pcp_rank = coords.pcp_rank
        parallelism.pcp_size = coords.pcp_size
    if coords.pp_size > 1:
        parallelism.pp_rank = coords.pp_rank
        parallelism.pp_size = coords.pp_size
    cfg.parallelism = parallelism
    return cfg


class TPURaidenStoreOffloadingSpec(OffloadingSpec):
    """Configuration specification wiring the Raiden offloading manager and
    per-rank workers.

    Constructed directly by TPURaidenOffloadingConnector to encapsulate full engine
    and KV cache configurations, compute hardware block capacities, and configure
    distributed registry settings.
    """

    def __init__(
        self,
        config: OffloadingConfig,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
    ):
        super().__init__(config)
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config

        assert config.cache.blocks_per_chunk == 1, (
            "TPURaidenOffloadingConnector: requires blocks_per_chunk == 1 "
            "(one OffloadKey = one scheduler device block); got "
            f"{config.cache.blocks_per_chunk}"
        )
        parallel = config.parallel
        assert not (parallel.pcp_size > 1 and parallel.dcp_size > 1), (
            "TPURaidenOffloadingConnector: concurrent PCP and DCP is not "
            f"supported: got pcp={parallel.pcp_size}, dcp={parallel.dcp_size}"
        )
        # Count all ranks in the distributed execution group (TP * PP * PCP)
        # for registration barriers, save fanout, and total host capacity sizing.
        self.world_size = parallel.world_size

        # Ensure model-level hybrid flag and KV cache group specs agree before
        # resolving attention kernel geometry.
        from vllm.v1.kv_cache_interface import MambaSpec

        self.is_hybrid_model = vllm_config.model_config.is_hybrid
        has_mamba_group = any(
            isinstance(g.kv_cache_spec, MambaSpec)
            for g in kv_cache_config.kv_cache_groups
        )
        assert self.is_hybrid_model == has_mamba_group, (
            "TPURaidenOffloadingConnector: model_config.is_hybrid="
            f"{self.is_hybrid_model} but the KV cache groups "
            f"{'contain' if has_mamba_group else 'lack'} a MambaSpec group"
        )

        cpu_bytes_to_use = self.extra_config.get("cpu_bytes_to_use")
        if not cpu_bytes_to_use:
            raise ValueError(
                "cpu_bytes_to_use must be specified in "
                "kv_connector_extra_config (--kv-offloading-size)"
            )

        (kernel_block_size, per_block_shape, kv_dtype, device_block_size) = (
            resolve_kernel_geometry(vllm_config, kv_cache_config)
        )
        assert device_block_size % kernel_block_size == 0
        self.device_block_size_factor = device_block_size // kernel_block_size

        # Derive the block-major layout contract (returns None if disabled).
        # Ensures scheduler and worker ranks agree on namespace salt and bundle geometry
        # ahead of tensor allocation.
        self.block_major_contract = resolve_block_major_contract(
            vllm_config, kv_cache_config
        )

        # Verify CP scaling invariant: scheduler chunks at the logical all-CP-rank
        # block span, whereas KV cache specs are rank-local. Ensure tokens_per_block
        # scales by pcp_size * dcp_size so OffloadKey spans match scheduler blocks.
        for group_config, group in zip(config.groups, kv_cache_config.kv_cache_groups):
            if isinstance(group.kv_cache_spec, AttentionSpec):
                expected_cp_scale = parallel.pcp_size * parallel.dcp_size
                assert group_config.tokens_per_block == (
                    group.kv_cache_spec.block_size * expected_cp_scale
                ), (
                    "TPURaidenOffloadingConnector: offloading group tokens_per_block="
                    f"{group_config.tokens_per_block} != rank-local "
                    f"block_size={group.kv_cache_spec.block_size} x "
                    f"cp={expected_cp_scale}; the CP-aware "
                    "OffloadingConfig build patch did not run"
                )

        # Include context parallelism dimensions in key namespace only when CP
        # is active, preserving namespace compatibility for standard pcp=1 runs.
        cp_geometry: tuple[int, ...] = ()
        if parallel.pcp_size > 1 or parallel.dcp_size > 1:
            cp_geometry = (
                parallel.pcp_size,
                parallel.dcp_size,
                vllm_config.parallel_config.cp_kv_cache_interleave_size,
            )

        # Calculate host block capacity from total bytes per logical block across
        # all worker ranks, sizing both manager and worker pools consistently.
        # The recorded sum over the per-worker configs covers pipeline stages
        # that hold different layers; without it, every rank holds the same
        # bytes only on a single stage.
        bytes_per_block_all_ranks = all_ranks_kv_bytes_per_block()
        if bytes_per_block_all_ranks is None:
            if parallel.pp_size > 1:
                raise ValueError(
                    "TPURaidenOffloadingConnector: the per-worker KV bytes per "
                    "block were not recorded before the spec was built, so the "
                    "host capacity cannot be sized for pipeline stages holding "
                    "different layers"
                )
            bytes_per_block_all_ranks = (
                config.worker_kv_bytes_per_block * self.world_size
            )
        assert bytes_per_block_all_ranks > 0
        self.offload_logical_blocks_capacity = int(
            int(cpu_bytes_to_use) // bytes_per_block_all_ranks
        )
        assert self.offload_logical_blocks_capacity > 0, (
            "TPURaidenOffloadingConnector: cpu_bytes_to_use too small for even one "
            f"offloaded block ({bytes_per_block_all_ranks} bytes)"
        )
        self.kernel_physical_blocks_capacity = (
            self.offload_logical_blocks_capacity * self.device_block_size_factor
        )

        # Cross-instance KV sharing: configured via extra_config. Setting
        # global_registry_address enables remote lookups and RDMA fetches;
        # store_server_ip advertises the pod IP that peers dial for remote reads.
        self.global_registry_address = str(
            self.extra_config.get("global_registry_address", "")
        )
        self.store_server_ip = str(self.extra_config.get("store_server_ip", ""))
        # KV pool group this store's KVTransferSpec is published under; the
        # store nodes absorbing this pool's evictions name the same group.
        # Empty falls back to the raiden job name, which the DP suffix below
        # makes per-replica -- set it explicitly whenever another party must
        # resolve this pool's spec.
        self.kv_pool_group = str(self.extra_config.get("kv_pool_group", ""))

        # Generate the compatibility namespace hash to isolate global registry
        # entries across incompatible engine configurations.
        self.key_namespace = derive_offload_namespace(
            vllm_config,
            kernel_block_size=kernel_block_size,
            per_block_shape=per_block_shape,
            kv_dtype=kv_dtype,
            device_block_size=device_block_size,
            world_size=self.world_size,
            num_kv_cache_groups=len(kv_cache_config.kv_cache_groups),
            num_kv_cache_tensors=len(kv_cache_config.kv_cache_tensors),
            cp_geometry=cp_geometry,
            block_major_contract=self.block_major_contract,
        )

        # Shared-memory host pools (RAIDEN_SHM_KEY) are currently unsupported.
        # Fail fast during initialization to prevent serving corrupted cache.
        if envs.RAIDEN_SHM_KEY:
            raise ValueError(
                "TPURaidenOffloadingConnector: RAIDEN_SHM_KEY is not supported: "
                "shm-backed host pools are unsupported."
            )

        # Optional storage tier behind the host DRAM pool; None when off. The
        # spec is built in the scheduler and in every worker, so each process
        # checks the settings, the directory included, on its own host.
        self.tp_size = parallel.tp_size
        self.pcp_size = parallel.pcp_size
        self.pp_size = parallel.pp_size
        self.storage_config = resolve_storage_config(
            self.extra_config,
            model_name=vllm_config.model_config.model,
            pp_size=parallel.pp_size,
        )

        # Offset controller port by local data parallel (DP) rank so multiple
        # DP replicas colocated on the same host bind unique control ports.
        dp_rank = vllm_config.parallel_config.data_parallel_rank
        dp_rank_local = vllm_config.parallel_config.data_parallel_rank_local
        if dp_rank_local is None:
            dp_rank_local = dp_rank
        self.raiden_controller_port = dp_rank_local + int(
            self.extra_config.get("raiden_controller_port", _DEFAULT_CONTROLLER_PORT)
        )
        self.raiden_job_name = str(
            self.extra_config.get("raiden_job_name", f"vllm-offload-{config.engine_id}")
        )
        # Suffix by global DP rank to ensure distinct RaidenId and registry
        # entries across multi-node data parallel replicas.
        if dp_rank:
            self.raiden_job_name = f"{self.raiden_job_name}-dp{dp_rank}"

        self._manager: RaidenOffloadingManager | None = None
        self._worker: RaidenStoreOffloadingWorker | None = None

    def get_manager(self) -> OffloadingManager:
        if self._manager is None:
            secondary_backend_configs: list[object] = []
            storage = self.storage_config
            if storage is not None:
                from tpu_sync.api.torch.kv_cache_manager import _torch_impl

                # The store holds no shard; it needs only the shard count.
                store_coords = StorageRankCoords(
                    tp_rank=0,
                    tp_size=self.tp_size,
                    pcp_size=self.pcp_size,
                    pp_size=self.pp_size,
                )
                secondary_backend_configs.append(
                    build_store_storage_backend_config(
                        _torch_impl(), storage, store_coords
                    )
                )
                logger.info(
                    "TPURaidenOffloadingConnector: storage tier on: %s under %s "
                    "(model dir %r, %d shards per block (TP %d x PCP %d x PP %d), "
                    "capacity %s, properties %s)",
                    storage.storage_type,
                    storage.root_dir,
                    storage.model_name,
                    store_coords.storage_size,
                    self.tp_size,
                    self.pcp_size,
                    self.pp_size,
                    (
                        f"{storage.capacity_bytes / (1 << 30):g} GiB"
                        if storage.capacity_bytes
                        else "unset"
                    ),
                    dict(storage.properties) or "none",
                )
            self._manager = RaidenOffloadingManager(
                kernel_physical_blocks_capacity=self.kernel_physical_blocks_capacity,
                offload_logical_blocks_capacity=self.offload_logical_blocks_capacity,
                device_block_size_factor=self.device_block_size_factor,
                world_size=self.world_size,
                raiden_controller_port=self.raiden_controller_port,
                raiden_job_name=self.raiden_job_name,
                global_registry_address=self.global_registry_address,
                store_server_ip=self.store_server_ip,
                kv_pool_group=self.kv_pool_group,
                key_namespace=self.key_namespace,
                secondary_backend_configs=secondary_backend_configs,
                pipeline_stages=self.pp_size,
            )
        return self._manager

    def get_worker(self, kv_caches: CanonicalKVCaches) -> OffloadingWorker:
        if self._worker is None:
            from vllm.distributed import parallel_state

            rank = parallel_state.get_world_group().rank_in_group
            # Direct workers to dial the controller on store_server_ip when configured
            # (bind-and-advertise), falling back to loopback (127.0.0.1) for local runs.
            controller_address = (
                f"{self.store_server_ip or '127.0.0.1'}:{self.raiden_controller_port}"
            )
            backend_configs: list[object] = []
            if self.storage_config is not None:
                from tpu_sync.api.torch.kv_cache_manager import _torch_impl

                coords = worker_storage_rank_coords()
                # The store looks for a block's files under the shard count
                # from the config; a worker that disagreed would write where
                # the store never looks.
                assert (coords.tp_size, coords.pcp_size, coords.pp_size) == (
                    self.tp_size,
                    self.pcp_size,
                    self.pp_size,
                ), (
                    "TPURaidenOffloadingConnector: worker group sizes TP="
                    f"{coords.tp_size}, PCP={coords.pcp_size}, PP={coords.pp_size} != "
                    f"configured TP={self.tp_size}, PCP={self.pcp_size}, "
                    f"PP={self.pp_size}"
                )
                backend_configs.append(
                    build_worker_storage_backend_config(
                        _torch_impl(), self.storage_config, coords
                    )
                )
                logger.info(
                    "TPURaidenOffloadingConnector: rank %d writes storage shard "
                    "%d of %d (TP rank %d, PCP rank %d, PP rank %d) under %s",
                    rank,
                    coords.storage_rank,
                    coords.storage_size,
                    coords.tp_rank,
                    coords.pcp_rank,
                    coords.pp_rank,
                    self.storage_config.root_dir,
                )
            self._worker = RaidenStoreOffloadingWorker(
                kv_caches,
                vllm_config=self.vllm_config,
                kv_cache_config=self.kv_cache_config,
                host_blocks_to_allocate=self.kernel_physical_blocks_capacity,
                controller_address=controller_address,
                rank=rank,
                block_major_contract=self.block_major_contract,
                backend_configs=backend_configs,
            )
        return self._worker
