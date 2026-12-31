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

import collections
import enum
import hashlib
import itertools
import math
import os
import socket
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, cast, runtime_checkable

from vllm.config import VllmConfig
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheSpec,
)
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
    get_offload_block_hash,
    get_offload_group_idx,
)
from vllm.v1.kv_offload.config import OffloadingConfig

from vllm_torchtpu import envs
from vllm_torchtpu.block_major_pool import unified_block_major_enabled
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.offload import host_pool_size
from vllm_torchtpu.offload.block_major_layout import (
    BlockMajorContract,
    resolve_block_major_contract,
)
from vllm_torchtpu.offload.raiden_staging import (
    STAGING_BLOCKS_KEY,
    parse_eager_load_refill,
    parse_load_rows,
    parse_load_stats_interval,
    parse_staging_blocks,
    validate_load_rows,
)
from vllm_torchtpu.offload.remote_touch import (
    ROLE_UNKNOWN,
    RemoteTouchTransport,
    infer_touch_role,
    parse_host_port,
    parse_peer_list,
)

if TYPE_CHECKING:
    import torch

    from vllm_torchtpu.offload.slru import SlruStats, SlruTracker

logger = init_logger(__name__)

# Keys in `count_resident_prefix`'s first probe; each later probe doubles it.
_RESIDENT_PROBE_FIRST_BATCH = 4

# Cap global lookup rounds in `prefetch_lookup_prefix` (crosses alternating
# peer/local islands without falling back to per-key RPCs).
_PREFETCH_MAX_ROUNDS = 8

# Cap binary-search probes in batched remote store dedup (at most 2 + 6 = 8
# global RPCs even on a 2048-block flush with a missing head or mid-chain hole).
_DEDUP_MAX_BISECT_PROBES = 6

# Upper bound (seconds) on a scheduler-side drain of in-flight store/load
# jobs whose source/destination blocks are about to be reused.
_DRAIN_TIMEOUT_S = envs.VLLM_TPU_OFFLOAD_WAIT_TIMEOUT_S

# A save whose transfer failed is retried this many times (a failed save
# leaves the entry HBM+pinned, so a second save() works). Retries are
# suppressed for drained jobs: a drain means the source blocks are about to
# be reused, so re-reading them would ship garbage.
_SAVE_RETRIES = envs.VLLM_TPU_OFFLOAD_SAVE_RETRIES

# Keep the default controller port below Linux's default ephemeral range
# (net.ipv4.ip_local_port_range = 32768..60999) so kernel-assigned client
# sockets cannot claim the port or trigger TCP loopback self-connects while
# workers poll before KVCacheStore binds.
_DEFAULT_CONTROLLER_PORT = 27800


def _bracket_ipv6(host: str) -> str:
    """IPv6 literals get brackets (`::1` -> `[::1]`); others are unchanged."""
    if ":" in host and not host.startswith("["):
        return f"[{host}]"
    return host


def _host_port(host: str, port: int) -> str:
    """`host:port` for dialing; IPv6 literals get brackets (`[::1]:27800`)."""
    return f"{_bracket_ipv6(host)}:{port}"


def _store_server_ip(store_server_ip: str) -> str:
    """store_server_ip as KVCacheStore needs it.

    The C++ RaidenController binds its gRPC server on
    `store_server_ip + ":" + port` without bracketing, so a bare IPv6 literal
    becomes `::1:27800`, which gRPC resolves as a DNS name. The bind fails
    with only a log line, and construction then times out waiting for
    workers. Bracketing (`[::1]`) makes it bind `[::1]:27800`. Local-only runs
    default to 127.0.0.1 to satisfy the C++ non-empty check.
    """
    return _bracket_ipv6(store_server_ip) if store_server_ip else "127.0.0.1"


_IP_LOCAL_PORT_RANGE_PATH = "/proc/sys/net/ipv4/ip_local_port_range"
_DEFAULT_EPHEMERAL_PORT_RANGE = (32768, 60999)


def _get_ephemeral_port_range(
    path: str = _IP_LOCAL_PORT_RANGE_PATH,
) -> tuple[int, int]:
    """Read the host kernel's ephemeral port range (low, high) from procfs."""
    try:
        with open(path, encoding="utf-8") as f:
            low_str, high_str = f.read().split()[:2]
        low, high = int(low_str), int(high_str)
        if 0 < low <= high <= 65535:
            return low, high
    except (OSError, ValueError):
        pass
    return _DEFAULT_EPHEMERAL_PORT_RANGE


# Host bytes behind one offloaded block, summed over every worker rank, as
# recorded from the per-worker KV cache configs before the offloading spec is
# built (see ``_patch_vllm_offload_all_ranks_kv_bytes``). None until recorded.
_all_ranks_kv_bytes_per_block: int | None = None
_all_ranks_draft_kv_bytes_per_block: int | None = None


def _worker_kv_bytes_per_block(kv_cache_config: Any) -> int:
    """One worker's bytes per block, as vLLM's ``build_offloading_config``
    derives ``worker_kv_bytes_per_block`` from that worker's config."""
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
        _group_kv_bytes_per_block,
        get_offloading_group_ids,
    )

    if kv_cache_config.num_blocks <= 0:
        return 0
    if (
        kv_cache_config.hisparse_host_num_blocks is None
        and kv_cache_config.kv_cache_tensors
    ):
        return kv_cache_config.kv_cache_tensors[0].size // kv_cache_config.num_blocks
    return sum(
        _group_kv_bytes_per_block(kv_cache_config.kv_cache_groups[group_id])
        for group_id in get_offloading_group_ids(kv_cache_config)
    )


_CGROUP_DIR = "/sys/fs/cgroup"
# Headroom kept below the cgroup limit for the page cache, kernel memory and
# growth after registration.
_HOST_POOL_CGROUP_MARGIN = 0.03


def _read_cgroup_memory(cgroup_dir: str = _CGROUP_DIR) -> tuple[int, int] | None:
    """(memory.max, non-reclaimable bytes in use) of this cgroup (v2), or None.

    Non-reclaimable = anon + shmem from memory.stat: process heaps and tmpfs
    (/dev/shm compile caches) cannot be dropped to make room for pinned pages,
    while the page cache (e.g. checkpoint reads) can.
    """
    try:
        with open(os.path.join(cgroup_dir, "memory.max")) as f:
            raw_max = f.read().strip()
        if raw_max == "max":
            return None
        limit = int(raw_max)
        stats: dict[str, int] = {}
        with open(os.path.join(cgroup_dir, "memory.stat")) as f:
            for line in f:
                key, _, value = line.partition(" ")
                if key in ("anon", "shmem"):
                    stats[key] = int(value)
    except (OSError, ValueError):
        return None
    if len(stats) != 2:
        return None
    return limit, stats["anon"] + stats["shmem"]


def check_host_pool_fits_cgroup(pool_bytes: int, cgroup_dir: str = _CGROUP_DIR) -> None:
    """Raise if pinning `pool_bytes` more would exceed the container limit.

    Logs the figures either way; does nothing when the cgroup is unreadable or
    unlimited.
    """
    memory = _read_cgroup_memory(cgroup_dir)
    if memory is None:
        return
    limit, in_use = memory
    budget = int(limit * (1 - _HOST_POOL_CGROUP_MARGIN))
    gib = float(1 << 30)
    logger.info(
        "TPURaidenOffloadingConnector: host pool %.1f GiB to pin; container "
        "limit %.1f GiB, non-reclaimable in use (anon+shmem) %.1f GiB",
        pool_bytes / gib,
        limit / gib,
        in_use / gib,
    )
    if in_use + pool_bytes > budget:
        raise ValueError(
            "TPURaidenOffloadingConnector: the host pool does not fit the "
            f"container: pinning {pool_bytes / gib:.1f} GiB on top of "
            f"{in_use / gib:.1f} GiB non-reclaimable (anon+shmem) exceeds "
            f"{budget / gib:.1f} GiB ({1 - _HOST_POOL_CGROUP_MARGIN:.0%} of the "
            f"{limit / gib:.1f} GiB limit); lower cpu_bytes_to_use "
            "(--kv-offloading-size)"
        )


def draft_kv_layer_names(kv_cache_config: Any) -> set[str]:
    """Layers holding a speculative drafter's K/V in a multi-shape KV group.

    With the hybrid manager off, a sliding-window drafter's layers (DSpark)
    are promoted to `FullAttentionSpec` that keeps its `sliding_window`, and
    join the target's MLA caches in one `UniformTypeKVCacheSpecs` group. Those
    leaves -- non-MLA full attention with a window, next to MLA leaves -- are
    what `skip_draft_kv` leaves out of the host store. The rule only reads
    specs; the operator asserts by setting `skip_draft_kv` that such layers
    are the drafter's (a target sliding-window layer must not be skipped).
    """
    from vllm.v1.kv_cache_interface import MLAAttentionSpec, UniformTypeKVCacheSpecs

    names: set[str] = set()
    for group in getattr(kv_cache_config, "kv_cache_groups", None) or ():
        spec = group.kv_cache_spec
        if not isinstance(spec, UniformTypeKVCacheSpecs):
            continue
        leaves = spec.kv_cache_specs
        if not any(isinstance(leaf, MLAAttentionSpec) for leaf in leaves.values()):
            continue
        for name, leaf in leaves.items():
            if (
                isinstance(leaf, FullAttentionSpec)
                and not isinstance(leaf, MLAAttentionSpec)
                and getattr(leaf, "sliding_window", None) is not None
            ):
                names.add(name)
    return names


def _worker_draft_kv_bytes_per_block(kv_cache_config: Any) -> int:
    """One worker's bytes per block in `draft_kv_layer_names` leaves."""
    if kv_cache_config.num_blocks <= 0:
        return 0
    names = draft_kv_layer_names(kv_cache_config)
    if not names:
        return 0
    total = 0
    for group in kv_cache_config.kv_cache_groups:
        leaves = getattr(group.kv_cache_spec, "kv_cache_specs", None) or {}
        total += sum(leaves[name].page_size_bytes for name in names if name in leaves)
    return total


def record_all_ranks_kv_bytes_per_block(kv_cache_configs: Sequence[Any]) -> int:
    """Sum the per-worker bytes per block over all workers and remember it.

    Every process that builds the offloading spec (the engine core and each
    worker) sees the same list, so each computes the same host capacity.
    Under pipeline parallelism the stages hold different layers, and the sum
    over the per-worker configs is what one worker's figure times the world
    size cannot give.
    """
    global _all_ranks_kv_bytes_per_block, _all_ranks_draft_kv_bytes_per_block
    total = sum(_worker_kv_bytes_per_block(cfg) for cfg in kv_cache_configs)
    _all_ranks_kv_bytes_per_block = total
    _all_ranks_draft_kv_bytes_per_block = sum(
        _worker_draft_kv_bytes_per_block(cfg) for cfg in kv_cache_configs
    )
    return total


def all_ranks_kv_bytes_per_block() -> int | None:
    return _all_ranks_kv_bytes_per_block


def all_ranks_draft_kv_bytes_per_block() -> int | None:
    """The drafter's share of `all_ranks_kv_bytes_per_block` (see
    `draft_kv_layer_names`), recorded from the same per-worker configs."""
    return _all_ranks_draft_kv_bytes_per_block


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

    Model packages declare such architectures through
    `multi_shapes_kv.register_multi_shapes_kv_architectures`.
    """
    from vllm_torchtpu.offload.multi_shapes_kv import is_multi_shapes_kv_architecture

    architecture = vllm_config.model_config.architecture
    return architecture in (
        "DeepseekV4ForCausalLM",
        "GlmMoeDsaForCausalLM",
    ) or is_multi_shapes_kv_architecture(architecture)


class RaidenLoadStoreSpec(LoadStoreSpec):
    """Offload-side specification describing the ordered keys for a job.

    Device block IDs are bound later at submit time from the matching
    `GPULoadStoreSpec` (as they are not yet known during prepare).

    `pinned` is set to False if `prepare_load` lost the race against eviction
    before acquiring pins. The load job then fails cleanly at submit time,
    allowing vLLM to recompute the blocks.
    """

    def __init__(
        self,
        keys: list[OffloadKey],
        pinned: bool = True,
        host_block_ids: list[int] | None = None,
        remote_slices: dict[OffloadKey, dict[bytes, object]] | None = None,
    ):
        self.keys = keys
        self.pinned = pinned
        # Loads only: the host block of each sub-hash of `keys` (expanded, in
        # order), -1 for one not in the local host pool; None if unknown.
        self.host_block_ids = host_block_ids
        # Loads only: peer/storage slices claimed for this job in prepare_load
        # (key -> {sub_hash: BlockId}). Scoped per job so a queued remote load
        # cannot collide with a concurrent local load that holds host pins.
        self.remote_slices = remote_slices

    def __repr__(self) -> str:
        return (
            f"RaidenLoadStoreSpec({len(self.keys)} keys"
            f"{'' if self.pinned else ', unpinned'})"
        )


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
    # Loads only: owning request and destination device block IDs. A failed
    # load reaches vLLM by req_id (failed_recving); the block IDs only fill
    # FinishedJob.failed_device_block_ids, the record of what it left unwritten.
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
    # Stores only: caller's logical (prefix) key order before device_block_id
    # sorting for DMA coalescing, so SLRU promotion on completion keeps prefix
    # heads newest in `protected`.
    logical_keys: list[OffloadKey] = field(default_factory=list)
    # Sub-hashes that failed: the polls append transfer failures (stores
    # retry exactly this subset), and launch failures pre-fill the batch.
    failed_sub_hashes: list[bytes] = field(default_factory=list)
    retries_left: int = 0


@dataclass
class FinishedJob:
    job_id: int
    op: AdmissionOp
    success: bool
    req_id: str | None = None
    failed_device_block_ids: list[int] = field(default_factory=list)


@dataclass
class _PacedStore:
    """A store job split into pieces of whole keys."""

    queued: deque[tuple[list[OffloadKey], list[int]]]
    logical_keys: list[OffloadKey] = field(default_factory=list)
    erased_saved: set[OffloadKey] = field(default_factory=set)
    live: set[int] = field(default_factory=set)
    failed: bool = False


@dataclass
class _QueuedLoad:
    """The not yet launched part of an admitted load (local and/or remote).
    `run_starts[i]`: local pair i begins a new copy (not consecutive with pair
    i-1 on both host and device, `_run_starts`); empty when the copy bound is
    off."""

    admission: Admission
    hashes: list[bytes]
    device_ids: list[int]
    run_starts: list[bool] = field(default_factory=list)
    remote_batches: deque[_ReadBatch] = field(default_factory=deque)


def _run_starts(device_ids: list[int], host_ids: list[int]) -> list[bool]:
    """Per (device, host) pair in DMA order: whether Raiden starts a new copy
    there, i.e. the pair does not extend the previous one's run on both sides
    (with the host block unknown, -1, on the device side only)."""
    return [
        i == 0
        or device_ids[i] != device_ids[i - 1] + 1
        or (host_ids[i] >= 0 and host_ids[i] != host_ids[i - 1] + 1)
        for i in range(len(device_ids))
    ]


def _prefix_within_runs(run_starts: list[bool], limit: int, runs: int) -> int:
    """The longest prefix (at most `limit`, at least 1) of a queued load whose
    pairs start at most `runs` copies, its first pair counting as one."""
    used = 1
    for i in range(1, limit):
        used += run_starts[i]
        if used > runs:
            return i
    return limit


class _LoadStats:
    """VLLM_TPU_OFFLOAD_MAX_INFLIGHT_LOAD_RUNS: launched local-load pieces,
    sub-blocks and copies, logged once a minute. Copies per sub-block show how
    well loads coalesce; the submitted loads' runs on each side alone show
    which side scatters."""

    PERIOD_S = 60.0

    def __init__(self) -> None:
        self._reset()

    def _reset(self) -> None:
        self.pieces = self.sub_blocks = self.runs = self.capped = 0
        self.submitted = self.device_runs = self.host_runs = 0
        self.since = time.monotonic()

    def add(self, sub_blocks: int, runs: int) -> None:
        self.pieces += 1
        self.sub_blocks += sub_blocks
        self.runs += runs

    def add_submitted(self, device_ids: list[int], host_ids: list[int]) -> None:
        """A local load in DMA order: its runs of consecutive ids per side."""
        self.submitted += len(device_ids)
        self.device_runs += sum(_run_starts(device_ids, [-1] * len(device_ids)))
        self.host_runs += sum(_run_starts(host_ids, [-1] * len(host_ids)))

    def maybe_log(self) -> None:
        now = time.monotonic()
        if now - self.since < self.PERIOD_S:
            return
        if self.pieces:
            logger.info(
                "TPURaidenOffloadingConnector: load pacing %.0fs: %d pieces, %d "
                "sub-blocks, %d copies (%.1f sub-blocks/copy), %d capped polls; "
                "submitted %d sub-blocks in %d HBM runs, %d host runs",
                now - self.since,
                self.pieces,
                self.sub_blocks,
                self.runs,
                self.sub_blocks / max(self.runs, 1),
                self.capped,
                self.submitted,
                self.device_runs,
                self.host_runs,
            )
        self._reset()


def _dma_order(
    sub_hashes: list[bytes], device_ids: list[int], host_ids: list[int]
) -> tuple[list[bytes], list[int], list[int]]:
    """Order a local load's (sub-hash, device block) pairs by host block.

    Raiden moves a run of pairs consecutive on both host and device as one
    copy per KV array, and every other pair as a copy of its own; each copy
    holds the core's in-order DMA/launch queue, so a scattered 100k-token load
    parks every kernel behind it ~30x longer than a contiguous one. The pairs
    are independent, so their order in one call is free.
    """
    order = sorted(range(len(sub_hashes)), key=host_ids.__getitem__)
    return (
        [sub_hashes[i] for i in order],
        [device_ids[i] for i in order],
        [host_ids[i] for i in order],
    )


@dataclass
class _ReadBatch:
    """The arguments of one read_remote call, index-aligned: the sub-hashes,
    the slices naming where each lives, and each one's destination block."""

    hashes: list[bytes] = field(default_factory=list)
    slices: list[object] = field(default_factory=list)
    device_ids: list[int] = field(default_factory=list)

    def add(self, sub_hash: bytes, block: object, device_id: int) -> None:
        self.hashes.append(sub_hash)
        self.slices.append(block)
        self.device_ids.append(device_id)

    def extend(self, other: _ReadBatch) -> None:
        self.hashes.extend(other.hashes)
        self.slices.extend(other.slices)
        self.device_ids.extend(other.device_ids)


@runtime_checkable
class _DemotableStore(Protocol):
    def demote(self, block_hashes: Sequence[bytes]) -> int: ...


@runtime_checkable
class _EvictableStore(Protocol):
    def evict(self, block_hashes: Sequence[bytes]) -> int: ...


class RaidenOffloadingManager(OffloadingManager):
    """Scheduler-side OffloadingManager backed by raiden's KVCacheStore.

    The store owns the directory, LRU, pins, and transfers; this class maps
    vLLM's manager contract onto it and owns the failure-aware job finalizer
    (`poll_finished_jobs`).
    """

    # TPU_RAIDEN_LRU_REFRESH >= 1: `prepare_store` refreshes the resident keys
    # it skips. Class-level so instances built without __init__ (tests) work.
    _lru_refresh_on_store: bool = False
    # TPU_RAIDEN_OFFLOAD_STATS counters (always counted; logged when on).
    _stats: collections.Counter | None = None
    # Peer/storage-tier (L3) remote-read counters and last log timestamp.
    _l3_stats: collections.Counter | None = None
    _l3_last_log: float | None = None
    _max_inflight_remote_load_chunks: int = 0
    _remote_load_chunk_sub_blocks: int = 0
    _remote_busy_since: float | None = None
    _remote_busy_s: float = 0.0
    # Peer-sharing controls & per-step prefix prefetch cache (class defaults so
    # bare instances built without __init__ in tests keep working).
    _enable_global: bool = False
    _allow_remote_reads: bool = False
    _dedup_remote_stores: bool = False
    _lookup_cache: dict[bytes, Any] | None = None
    _store_dedup_cache: dict[OffloadKey, bool] | None = None
    _step_prepared_remote: set[bytes] | None = None
    _queued_remote_probe: Callable[[bytes], bool] | None = None
    _stored_key_count: int = 0
    _evicted_key_count: int = 0
    # TPU_RAIDEN_LOSS_TRACE: key -> (last event, monotonic time); None when off.
    _key_events: dict | None = None
    _key_refreshed: dict | None = None
    _key_stored_at: dict | None = None
    # Exclusive host-tier restore mode ("off", "demote", "evict", or "lazy_evict").
    # Class defaults cover partial instances built without __init__ in tests.
    _exclusive_mode: str = "off"
    _pending_exclusive: (
        dict[str, list[tuple[int, list[OffloadKey], list[bytes]]]] | None
    ) = None
    _lazy_evict_pool: collections.OrderedDict[OffloadKey, float] | None = None
    _lazy_evict_grace_s: float = 0.0
    _erased_keys: collections.OrderedDict[OffloadKey, float] | None = None
    _erased_block_hashes: set[bytes] | None = None
    _erased_overflow: bool = False
    _excl_evicting: frozenset[bytes] = frozenset()
    _excl_evicted_keys: set[OffloadKey] | None = None
    _ERASED_KEYS_CAP: int = 1 << 19
    _ERASED_BLOCK_HASHES_CAP: int = 1 << 16
    # Scan-resistant host-tier SLRU shadow tracker (None when off).
    _slru: SlruTracker | None = None
    # Tail-first post-store LRU ordering (keeps prefix head #0 newest MRU while
    # preserving ascending DMA coalescing during save()).
    _tail_first_store_order: bool = False
    # Elastic SaveRemote victim spillover to peer DRAM (default off).
    _spill_to_peer: bool = False
    _spill_high_watermark: float = 0.90
    _spill_batch_size: int = 16
    _spill_max_inflight: int = 128
    _spill_demoted_only: bool = True
    _spill_max_keys_per_s: float = 0.0
    _spill_peer_raiden_id: Any = None
    _spill_inflight_hashes: dict[bytes, OffloadKey] | None = None
    _spill_inflight_keys: dict[OffloadKey, set[bytes]] | None = None
    _spill_failed_keys: set[OffloadKey] | None = None
    _spill_unreg_until: dict[OffloadKey, float] | None = None
    _SPILL_UNREG_TTL_S: float = 30.0
    _spill_backoff_until: float = 0.0
    _spill_tokens: float = 0.0
    _spill_tokens_ts: float = 0.0
    _spill_save_supported: bool = True
    # Positive-only short-TTL cache for global-registry REMOTE slices used
    # strictly for admission scoring (`count_resident_prefix_tiers`).
    _remote_lookup_ttl_s: float = 0.0
    _remote_ttl_cache: collections.OrderedDict[bytes, tuple[float, Any]] | None = None
    _REMOTE_TTL_CACHE_CAP: int = 65536
    _lookup_match_mode_subset: Any = None
    _remote_touch: RemoteTouchTransport | None = None
    _remote_touch_max_drain: int = 4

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
        allow_remote_reads: bool = True,
        dedup_remote_stores: bool = False,
        key_namespace: bytes = b"",
        # Storage tier behind the host DRAM pool: raiden BackendConfigs from
        # `build_store_storage_backend_config`. Empty keeps the store DRAM-only.
        secondary_backend_configs: Sequence[object] = (),
        dp_rank: int = 0,
        # Most load sub-blocks (local and remote) in flight at once (0: no
        # bound); see `_launch_queued_loads`.
        max_inflight_load_sub_blocks: int = 0,
        # Most local load copies (runs of host- and HBM-consecutive
        # sub-blocks) in flight at once, with the sub-block bound on (0: no
        # bound); see `_launch_queued_loads`.
        max_inflight_load_runs: int = 0,
        # Separate chunked remote-read pacing (0: legacy shared budget).
        max_inflight_remote_load_chunks: int = 0,
        remote_load_chunk_sub_blocks: int = 0,
        # Most save sub-blocks in flight at once (0: no bound); see
        # `_launch_queued_stores`.
        max_inflight_store_sub_blocks: int = 0,
        # Optional scan-resistant eviction policy layered over stock KVCacheStore
        # LRU (None: off; float in (0, 1): two-segment SLRU via offload/slru.py).
        slru_probation_frac: float | None = None,
        # Re-order freshly saved multi-key batches tail-first (head #0 MRU)
        # after DMA completion without breaking ascending DMA coalescing.
        tail_first_store_order: bool = False,
        # Elastic SaveRemote victim spillover from local host DRAM to peer DRAM.
        spill_to_peer: bool = False,
        spill_high_watermark: float = 0.90,
        spill_batch_size: int = 16,
        spill_max_inflight: int = 128,
        spill_demoted_only: bool = True,
        spill_max_keys_per_s: float = 0.0,
        # Positive-only TTL cache (ms) for global-registry REMOTE slices used
        # strictly for admission scoring (0: off).
        remote_lookup_ttl_ms: float = 0.0,
        # Non-blocking UDP cross-instance DRAM MRU touch hints (0: off).
        remote_touch_port: int = 0,
        remote_touch_peers: Sequence[tuple[str, int]] = (),
        remote_touch_role: int = ROLE_UNKNOWN,
        remote_touch_max_drain_per_step: int = 4,
        # Test overrides: allow injecting mock store instance and type bindings.
        store: Any = None,
        store_types: Any = None,
    ):
        assert kernel_physical_blocks_capacity == (
            offload_logical_blocks_capacity * device_block_size_factor
        )
        if dp_rank < 0:
            raise ValueError(
                "TPURaidenOffloadingConnector: dp_rank must be non-negative "
                f"(from parallel_config.data_parallel_index), got {dp_rank}."
            )
        self._capacity_keys = offload_logical_blocks_capacity
        self._device_block_size_factor = device_block_size_factor
        self._key_namespace = key_namespace
        # Cross-instance sharing: publishing blocks to the global registry
        # requires a peer-reachable store_server_ip.
        self._enable_global = bool(global_registry_address)
        self._allow_remote_reads = self._enable_global and allow_remote_reads
        self._dedup_remote_stores = self._enable_global and dedup_remote_stores
        self._lookup_cache = None
        self._store_dedup_cache = None
        self._stored_key_count = 0
        self._evicted_key_count = 0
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
                raiden_id=store_types.RaidenId(
                    raiden_job_name, "0", "kv_cache", dp_rank
                ),
                # Transfer fanout is dynamically driven by registered workers.
                num_shards=1,
                shard_size_bytes=1,
                raiden_controller_port=raiden_controller_port,
                global_registry_address=global_registry_address,
                store_server_ip=_store_server_ip(store_server_ip),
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
                    f" (remote_reads={'on' if self._allow_remote_reads else 'off'}, "
                    f"dedup_remote={'on' if self._dedup_remote_stores else 'off'})"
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
        lookup_match_mode = store_types.__dict__.get("LookupMatchMode")
        self._lookup_match_mode_subset = (
            lookup_match_mode.SUBSET if lookup_match_mode is not None else None
        )
        self._tail_first_store_order = bool(tail_first_store_order)
        if not (0.0 < float(spill_high_watermark) <= 1.0):
            raise ValueError(
                f"spill_high_watermark must be in (0, 1], got {spill_high_watermark!r}"
            )
        if int(spill_batch_size) <= 0:
            raise ValueError(
                f"spill_batch_size must be positive, got {spill_batch_size!r}"
            )
        if int(spill_max_inflight) <= 0:
            raise ValueError(
                f"spill_max_inflight must be positive, got {spill_max_inflight!r}"
            )
        if float(spill_max_keys_per_s) < 0.0 or not math.isfinite(
            float(spill_max_keys_per_s)
        ):
            raise ValueError(
                "spill_max_keys_per_s must be finite >= 0, "
                f"got {spill_max_keys_per_s!r}"
            )
        if float(remote_lookup_ttl_ms) < 0.0 or not math.isfinite(
            float(remote_lookup_ttl_ms)
        ):
            raise ValueError(
                "remote_lookup_ttl_ms must be finite >= 0, "
                f"got {remote_lookup_ttl_ms!r}"
            )
        spill_enabled = bool(spill_to_peer)
        if spill_enabled:
            if not self._enable_global:
                raise ValueError(
                    "TPURaidenOffloadingConnector: spill_to_peer requires "
                    "global_registry_address to be configured"
                )
            if slru_probation_frac is None:
                raise ValueError(
                    "TPURaidenOffloadingConnector: spill_to_peer requires "
                    "SLRU eviction (VLLM_TPU_OFFLOAD_TIER_EVICT_POLICY=slru)"
                )
            if not isinstance(self._store, _EvictableStore):
                raise ValueError(
                    "TPURaidenOffloadingConnector: spill_to_peer requires a "
                    "Raiden build with KVCacheStore.evict()"
                )
        self._spill_to_peer = spill_enabled
        self._spill_high_watermark = float(spill_high_watermark)
        self._spill_batch_size = int(spill_batch_size)
        self._spill_max_inflight = int(spill_max_inflight)
        self._spill_demoted_only = bool(spill_demoted_only)
        self._spill_max_keys_per_s = float(spill_max_keys_per_s)
        self._spill_peer_raiden_id = None
        self._spill_inflight_hashes = {}
        self._spill_inflight_keys = {}
        self._spill_failed_keys = set()
        self._spill_unreg_until = {}
        self._spill_backoff_until = 0.0
        self._spill_tokens = float(self._spill_batch_size)
        self._spill_tokens_ts = time.monotonic()
        self._spill_save_supported = True
        self._remote_lookup_ttl_s = float(remote_lookup_ttl_ms) / 1000.0
        self._remote_ttl_cache = (
            collections.OrderedDict()
            if self._remote_lookup_ttl_s > 0.0 and self._allow_remote_reads
            else None
        )
        self._remote_touch = None
        self._remote_touch_max_drain = max(int(remote_touch_max_drain_per_step), 1)
        if remote_touch_port > 0 and (self._enable_global or remote_touch_peers):
            parsed_reg = parse_host_port(global_registry_address)
            reg_host = parsed_reg[0] if parsed_reg is not None else ""
            bind_host = "::" if ":" in store_server_ip else "0.0.0.0"
            try:
                self._remote_touch = RemoteTouchTransport(
                    port=int(remote_touch_port),
                    key_namespace=key_namespace,
                    bind_host=bind_host,
                    registry_host=reg_host,
                    store_server_ip=store_server_ip,
                    static_peers=remote_touch_peers,
                    role=remote_touch_role,
                )
            except OSError as exc:
                logger.warning(
                    "TPURaidenOffloadingConnector: remote-touch UDP bind on "
                    "%s:%d failed (%s); continuing without cross-instance touch",
                    bind_host,
                    remote_touch_port,
                    exc,
                )

        # Eviction tracking and callback registration with host LRU cache.
        self._eviction_lock = threading.Lock()
        self._evicted_sub_hashes: dict[OffloadKey, set[int]] = {}
        self._evicted_keys_queue: list[OffloadKey] = []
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
        self._lru_refresh_on_store = envs.TPU_RAIDEN_LRU_REFRESH >= 1
        self._stats = collections.Counter()

        # Per request: keys whose load failed (could not pin, or the transfer
        # failed). That request's lookups answer MISS for them so it
        # recomputes instead of retrying the same failing load every step.
        self._unloadable: dict[str, set[OffloadKey]] = {}
        # Requests between on_new_request and on_request_finished. A load can
        # finalize after its request finished (vLLM signals the finish while
        # transfers are still in flight); recording that failure would leak.
        self._live_req_ids: set[str] = set()

        # Peer and storage-tier location slices cached from lookups and
        # consumed during `prepare_load`.
        self._remote_slices: dict[bytes, object] = {}

        # Single-step fallback for callers that call submit_load_job /
        # abandon_load without passing `RaidenLoadStoreSpec.remote_slices`.
        # Production callers carry remote_slices per job/part; both this dict
        # and `_step_prepared_remote` are cleared in `on_schedule_end`, so a
        # prepared load that never submits can never leak or livelock lookup().
        self._pending_remote_slices: dict[bytes, object] = {}
        self._step_prepared_remote = set()
        self._queued_remote_probe = None

        self._admissions: dict[int, Admission] = {}
        self._hash_to_admission: dict[bytes, Admission] = {}
        self._finished: list[FinishedJob] = []

        # Load pacing: launched-but-unresolved load sub-hashes (local and
        # remote), and the loads still waiting for room.
        if max_inflight_remote_load_chunks < 0 or remote_load_chunk_sub_blocks < 0:
            raise ValueError(
                "TPURaidenOffloadingConnector: remote load pacing bounds must be "
                "non-negative, got "
                f"chunks={max_inflight_remote_load_chunks}, "
                f"chunk_sub_blocks={remote_load_chunk_sub_blocks}."
            )
        if (
            max_inflight_remote_load_chunks > 0
            and remote_load_chunk_sub_blocks == 0
            and max_inflight_load_sub_blocks <= 0
        ):
            raise ValueError(
                "TPURaidenOffloadingConnector: separate remote load budget "
                "requires a positive chunk size or local inflight load bound."
            )
        self._max_inflight_loads = max_inflight_load_sub_blocks
        self._inflight_loads: set[bytes] = set()
        self._max_inflight_remote_load_chunks = max_inflight_remote_load_chunks
        self._remote_load_chunk_sub_blocks = remote_load_chunk_sub_blocks
        self._inflight_remote_chunks: list[set[bytes]] = []
        self._inflight_remote_loads: set[bytes] = set()
        self._remote_busy_since: float | None = None
        self._remote_busy_s: float = 0.0
        self._queued_loads: deque[_QueuedLoad] = deque()
        # Copies in flight (the in-flight sub-hashes that start one), bounded
        # by `_max_inflight_load_runs` (0: no bound). A copy holds the core's
        # in-order queue whatever its size, so once host and HBM blocks
        # scatter, the same bytes cost many more copies and the byte bound
        # alone lets the step wait grow. A copy counts as landed with its
        # first sub-hash: Raiden resolves a copy's sub-blocks together.
        self._max_inflight_load_runs = max_inflight_load_runs
        self._inflight_run_starts: set[bytes] = set()
        self._load_stats = _LoadStats()

        # Store pacing: a store job runs as pieces, each its own admission
        # (insert + save) under a negative piece id, launched while fewer than
        # `_max_inflight_stores` sub-blocks are saving.
        self._max_inflight_stores = max_inflight_store_sub_blocks
        self._store_jobs: dict[int, _PacedStore] = {}
        self._piece_parent: dict[int, int] = {}
        self._piece_sub_blocks: dict[int, int] = {}
        self._next_piece_id = -1

        # Scan-resistant SLRU controller (default OFF: None). All reads/writes
        # run under self._eviction_lock; NEVER hold the lock across calls into
        # self._store so a synchronous eviction callback cannot deadlock.
        self._slru = None
        if slru_probation_frac is not None:
            from vllm_torchtpu.offload.slru import SlruTracker

            slru = SlruTracker(
                offload_logical_blocks_capacity,
                slru_probation_frac,
            )
            self._slru = slru
            if not self._supports_eviction_callback:
                logger.warning(
                    "TPURaidenOffloadingConnector: SLRU enabled without "
                    "set_eviction_callback(); shadow eviction tracking will prune "
                    "stale entries lazily on rescue misses."
                )
            logger.info(
                "TPURaidenOffloadingConnector: SLRU eviction enabled for %s "
                "(capacity=%d, protected_cap=%d, probation_frac=%.2f)",
                raiden_job_name,
                offload_logical_blocks_capacity,
                slru.protected_cap,
                slru_probation_frac,
            )

    # -- sub-hash / block-id expansion ----------------------------------

    def _sub_hashes(self, key: OffloadKey) -> list[bytes]:
        # The namespace prefix makes registry keys byte-distinct
        # across incompatible engines; locally it is inert.
        return [
            self._key_namespace + key + i.to_bytes(4, "big")
            for i in range(self._device_block_size_factor)
        ]

    def _expand_keys(self, keys: list[OffloadKey]) -> list[bytes]:
        out: list[bytes] = []
        for key in keys:
            out.extend(self._sub_hashes(key))
        return out

    def _expand_device_blocks(self, device_block_ids: list[int]) -> list[int]:
        f = self._device_block_size_factor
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

    # -- exclusive restore (demote / evict / lazy_evict on scheduled load) -

    @property
    def exclusive_mode(self) -> str:
        """Active load-side exclusive mode ('off', 'demote', 'evict', 'lazy_evict')."""
        return self._exclusive_mode

    def enable_exclusive_restore(
        self, mode: str, *, lazy_evict_grace_s: float = 0.0
    ) -> str:
        """Enable load-side exclusive restore using KVCacheStore.demote or
        KVCacheStore.evict.

        ``mode`` must be ``"auto"``, ``"demote"``, ``"evict"``, or
        ``"lazy_evict"``. Explicit modes fail fast if the Raiden build lacks
        that method; ``"lazy_evict"`` marks loaded keys as evictable duplicates
        without immediately calling ``evict()``, allowing 0-DMA rescue if HBM
        evicts them before DRAM needs space and JIT-evicting oldest eligible
        entries (older than ``lazy_evict_grace_s``) right before ``insert()``.
        """
        if mode not in ("auto", "demote", "evict", "lazy_evict"):
            raise ValueError(
                "exclusive_restore mode must be 'auto', 'demote', 'evict', or "
                f"'lazy_evict', got {mode!r}"
            )
        grace_s = float(lazy_evict_grace_s)
        if not math.isfinite(grace_s) or grace_s < 0.0:
            raise ValueError(
                f"lazy_evict_grace_s must be finite >= 0, got {lazy_evict_grace_s!r}"
            )
        has_demote = isinstance(self._store, _DemotableStore)
        has_evict = isinstance(self._store, _EvictableStore)
        if mode == "demote":
            if not has_demote:
                raise ValueError(
                    "TPURaidenOffloadingConnector: exclusive_restore='demote' "
                    "requires a Raiden build with KVCacheStore.demote()"
                )
            resolved = "demote"
        elif mode in ("evict", "lazy_evict"):
            if not has_evict:
                raise ValueError(
                    f"TPURaidenOffloadingConnector: exclusive_restore={mode!r} "
                    "requires a Raiden build with KVCacheStore.evict()"
                )
            resolved = mode
        elif has_demote:
            resolved = "demote"
        elif has_evict:
            resolved = "evict"
        else:
            logger.warning(
                "TPURaidenOffloadingConnector: exclusive_restore='auto' found "
                "neither KVCacheStore.demote() nor KVCacheStore.evict() on "
                "this Raiden build; staying victim-only (inclusive on load)"
            )
            self._exclusive_mode = "off"
            return "off"

        self._exclusive_mode = resolved
        self._pending_exclusive = {}
        # Promote resident entries back to MRU when HBM evicts them so a
        # demoted/lazy-evict entry still sitting in DRAM is rescued with 0 DMA.
        self._lru_refresh_on_store = True
        if resolved in ("evict", "lazy_evict"):
            self._erased_keys = collections.OrderedDict()
            self._erased_block_hashes = set()
            self._erased_overflow = False
        if resolved == "lazy_evict":
            self._lazy_evict_pool = collections.OrderedDict()
            self._lazy_evict_grace_s = grace_s
        else:
            self._lazy_evict_pool = None
            self._lazy_evict_grace_s = 0.0
        method = "evict" if resolved == "lazy_evict" else resolved
        logger.info(
            "TPURaidenOffloadingConnector: exclusive restore enabled "
            "(mode=%s, method=KVCacheStore.%s, grace_s=%.1f; deferred until scheduled)",
            resolved,
            method,
            self._lazy_evict_grace_s,
        )
        return resolved

    def _queue_exclusive_loaded(self, admission: Admission) -> None:
        """Queue a landed load's local host copies for deferred demote/evict
        once the owning request is scheduled and its blocks are cached in HBM.

        Peer/storage sub-hashes (`admission.remote_sub_hashes`) do not live in
        the local host pool and are excluded so remote reads never incur wasted
        local `demote`/`evict` calls or false erasure records.
        """
        req_id = admission.req_id
        if req_id is None or req_id not in self._live_req_ids:
            return
        remote = admission.remote_sub_hashes
        if remote:
            local_hashes = [h for h in admission.sub_hashes if h not in remote]
            if not local_hashes:
                return
            local_keys = [
                key
                for key in admission.keys
                if any(h not in remote for h in self._sub_hashes(key))
            ]
        else:
            local_hashes = list(admission.sub_hashes)
            local_keys = list(admission.keys)
        pending = self._pending_exclusive
        if pending is None:
            pending = self._pending_exclusive = {}
        pending.setdefault(req_id, []).append(
            (admission.job_id, local_keys, local_hashes)
        )
        if self._stats is not None:
            self._stats["exclusive_restore_deferred"] += 1

    def release_pending_exclusive(self, req_ids: Iterable[str]) -> None:
        """Demote or evict landed loads of ``req_ids`` scheduled this step.

        Multi-part staged loads are sorted by part/job id so sub-hashes are
        always passed in logical prefix order (for ``demote``, the last hash
        is evicted first, keeping prefix heads ahead of tails). Pinned entries
        (concurrent sibling loads) and absent/peer-only hashes are skipped by
        the native store.
        """
        pending = self._pending_exclusive
        if not pending or self._exclusive_mode == "off":
            return
        for req_id in req_ids:
            parts = pending.pop(req_id, None)
            if not parts or self._exclusive_mode == "off":
                continue
            if req_id not in self._live_req_ids:
                continue
            if len(parts) > 1:
                parts.sort(key=lambda item: item[0])
            keys: list[OffloadKey] = []
            sub_hashes: list[bytes] = []
            for _, part_keys, part_hashes in parts:
                keys.extend(part_keys)
                sub_hashes.extend(part_hashes)
            self._apply_exclusive_now(keys, sub_hashes)

    def drop_pending_exclusive(self, req_id: str) -> None:
        """Keep the host copy when a request aborts, is preempted, or fails
        a load before its loaded blocks are scheduled and cached in HBM."""
        pending = self._pending_exclusive
        if (
            pending
            and pending.pop(req_id, None) is not None
            and self._stats is not None
        ):
            self._stats["exclusive_restore_dropped"] += 1

    def _apply_exclusive_now(
        self, keys: list[OffloadKey], sub_hashes: list[bytes]
    ) -> None:
        if not sub_hashes:
            return
        mode = self._exclusive_mode
        if mode == "demote":
            try:
                moved = int(self._store.demote(sub_hashes) or 0)
            except Exception:  # noqa: BLE001 - a broken demote must not stop serving
                logger.exception(
                    "TPURaidenOffloadingConnector: KVCacheStore.demote failed; "
                    "exclusive restore turned off"
                )
                self._exclusive_mode = "off"
                if self._pending_exclusive:
                    self._pending_exclusive.clear()
                return
            if self._stats is not None:
                self._stats["exclusive_demote_calls"] += 1
                self._stats["exclusive_demoted_entries"] += moved
            if moved > 0:
                self._trace(keys, "demoted")
            return

        if mode == "lazy_evict":
            now = time.monotonic()
            slru = self._slru
            with self._eviction_lock:
                pool = self._lazy_evict_pool
                if pool is None:
                    pool = self._lazy_evict_pool = collections.OrderedDict()
                # Insert in reverse prefix order so tails sit at the front of
                # `_lazy_evict_pool` and are JIT-evicted before prefix heads.
                for key in reversed(keys):
                    pool[key] = now
                    pool.move_to_end(key)
                    if slru is not None:
                        slru.demote_to_probation(key, mark_demoted=False)
            if self._stats is not None:
                self._stats["exclusive_lazy_marked"] += len(keys)
            return

        if mode != "evict":
            return
        self._evict_exclusive_keys(keys, sub_hashes)

    def _evict_exclusive_keys(
        self, keys: list[OffloadKey], sub_hashes: list[bytes]
    ) -> int:
        if not sub_hashes:
            return 0
        # Not under _eviction_lock: KVCacheStore.evict invokes _on_eviction
        # synchronously before returning, and _on_eviction acquires that lock.
        self._excl_evicting = frozenset(sub_hashes)
        self._excl_evicted_keys = set() if self._supports_eviction_callback else None
        try:
            evicted = int(self._store.evict(sub_hashes) or 0)
        except Exception:  # noqa: BLE001 - a broken evict must not stop serving
            logger.exception(
                "TPURaidenOffloadingConnector: KVCacheStore.evict failed; "
                "exclusive restore turned off"
            )
            self._exclusive_mode = "off"
            if self._pending_exclusive:
                self._pending_exclusive.clear()
            with self._eviction_lock:
                if self._lazy_evict_pool:
                    self._lazy_evict_pool.clear()
            return 0
        finally:
            with self._eviction_lock:
                self._excl_evicting = frozenset()
                actual_keys_set = self._excl_evicted_keys
                self._excl_evicted_keys = None
        if self._stats is not None:
            self._stats["exclusive_evict_calls"] += 1
            self._stats["exclusive_evicted_entries"] += evicted
        if evicted <= 0:
            return 0
        if actual_keys_set is not None:
            evicted_keys = [k for k in keys if k in actual_keys_set]
        else:
            evicted_keys = keys
            self._trace(evicted_keys, "erased")
        if not evicted_keys:
            return evicted
        now = time.monotonic()
        erased_keys = self._erased_keys
        if erased_keys is None:
            erased_keys = self._erased_keys = collections.OrderedDict()
        for key in evicted_keys:
            erased_keys[key] = now
            erased_keys.move_to_end(key)
        while len(erased_keys) > self._ERASED_KEYS_CAP:
            erased_keys.popitem(last=False)
        hashes = self._erased_block_hashes
        if hashes is not None:
            hashes.update(get_offload_block_hash(key) for key in evicted_keys)
            if len(hashes) > self._ERASED_BLOCK_HASHES_CAP:
                self._erased_block_hashes = None
                self._erased_overflow = True
        return evicted

    def _lazy_evict_before_insert(self, keys: list[OffloadKey]) -> int:
        """JIT-evict oldest eligible lazy-exclusive duplicates only when
        incoming ``keys`` would exceed host DRAM capacity."""
        if (
            self._exclusive_mode != "lazy_evict"
            or not self._lazy_evict_pool
            or not keys
        ):
            return 0
        exclude = set(keys)
        slru = self._slru
        now = time.monotonic()
        grace_s = self._lazy_evict_grace_s
        victims: list[OffloadKey] = []
        with self._eviction_lock:
            pool = self._lazy_evict_pool
            if not pool:
                return 0
            if slru is not None:
                live_est = slru.tracked_count
                new_count = sum(1 for k in keys if not slru.contains(k))
            else:
                inflight_stored = sum(
                    len(adm.keys)
                    for adm in self._admissions.values()
                    if adm.op == AdmissionOp.STORE
                )
                live_est = max(
                    0,
                    self._stored_key_count + inflight_stored - self._evicted_key_count,
                )
                new_count = len(keys)
            deficit = live_est + new_count - self._capacity_keys
            if deficit <= 0:
                return 0
            stale: list[OffloadKey] = []
            for key, marked_at in pool.items():
                if slru is not None and not slru.contains(key):
                    stale.append(key)
                    continue
                if grace_s > 0.0 and (now - marked_at) < grace_s:
                    # `_lazy_evict_pool` is ordered by mark time, so all later
                    # entries are also within the grace window.
                    break
                if key in exclude:
                    continue
                victims.append(key)
                if len(victims) >= deficit:
                    break
            for key in stale:
                pool.pop(key, None)
            for key in victims:
                pool.pop(key, None)
        if not victims:
            return 0
        return self._evict_exclusive_keys(victims, self._expand_keys(victims))

    # -- positive-only TTL cache, subset local host helpers, SaveRemote spill -

    def _record_peer_raiden_id(self, block: Any) -> None:
        """Auto-discover the peer RaidenId from any observed REMOTE slice."""
        if not self._spill_to_peer or self._spill_peer_raiden_id is not None:
            return
        if block.status != self._block_status.REMOTE:
            return
        peer_id = block.raiden_id
        if peer_id is None or peer_id == self._raiden_id:
            return
        self._spill_peer_raiden_id = peer_id
        logger.info(
            "TPURaidenOffloadingConnector: discovered SaveRemote spill peer %s "
            "(watermark=%.2f, batch=%d, max_inflight=%d, demoted_only=%s, "
            "max_keys_per_s=%.1f)",
            peer_id,
            self._spill_high_watermark,
            self._spill_batch_size,
            self._spill_max_inflight,
            self._spill_demoted_only,
            self._spill_max_keys_per_s,
        )

    def _remote_ttl_get(self, sub_hash: bytes, now: float) -> Any | None:
        cache = self._remote_ttl_cache
        if cache is None:
            return None
        entry = cache.get(sub_hash)
        if entry is None:
            return None
        expires_at, block = entry
        if expires_at <= now:
            cache.pop(sub_hash, None)
            return None
        cache.move_to_end(sub_hash)
        return block

    def _remote_ttl_put(self, sub_hash: bytes, block: Any, now: float) -> None:
        cache = self._remote_ttl_cache
        if cache is None or block.status != self._block_status.REMOTE:
            return
        cache[sub_hash] = (now + self._remote_lookup_ttl_s, block)
        cache.move_to_end(sub_hash)
        while len(cache) > self._REMOTE_TTL_CACHE_CAP:
            cache.popitem(last=False)

    def _remote_ttl_invalidate(self, sub_hashes: Iterable[bytes]) -> None:
        cache = self._remote_ttl_cache
        if not cache:
            return
        for sub_hash in sub_hashes:
            cache.pop(sub_hash, None)

    def _subset_host_lookup(
        self, sub_hashes: list[bytes], *, pin_found: bool
    ) -> list[tuple[bytes, Any]]:
        """Check local host DRAM residency for every hash independently
        (skipping misses and remote/storage entries, zero network RPCs)."""
        if not sub_hashes:
            return []
        subset_mode = self._lookup_match_mode_subset
        if subset_mode is not None:
            try:
                return self._store.lookup(
                    sub_hashes,
                    enable_global=False,
                    pin_found=pin_found,
                    host_resident_only=True,
                    mode=subset_mode,
                )
            except TypeError:
                self._lookup_match_mode_subset = None
        host = (self._block_status.HOST, self._block_status.HOST_AND_HBM)
        skip = (self._block_status.REMOTE, self._block_status.SHARED_STORAGE)
        factor = max(self._device_block_size_factor, 1)
        out: list[tuple[bytes, Any]] = []
        try:
            for i in range(0, len(sub_hashes), factor):
                chunk = sub_hashes[i : i + factor]
                matches = self._store.lookup(chunk) if pin_found else self._probe(chunk)
                extra_pins: list[bytes] = []
                for sub_hash, block in matches:
                    if block.status in host:
                        out.append((sub_hash, block))
                    elif pin_found and block.status not in skip:
                        extra_pins.append(sub_hash)
                if extra_pins:
                    self._store.release(extra_pins)
        except Exception:
            if pin_found and out:
                self._store.release([h for h, _ in out])
            raise
        return out

    def _refresh_tail_first_keys(
        self, keys: Sequence[OffloadKey], *, count_entries: bool = False
    ) -> int:
        """Pin locally resident sub-hashes of ``keys`` (across gaps, 0 RPCs)
        and release in reverse order so ``keys[0]`` lands newest MRU."""
        if not keys:
            return 0
        key_list = list(keys)
        sub_hashes = self._expand_keys(key_list)
        matches = self._subset_host_lookup(sub_hashes, pin_found=True)
        if not matches:
            return 0
        held = [sub_hash for sub_hash, _ in matches]
        self._store.release(held[::-1])
        held_set = set(held)
        refreshed_keys = [
            key for key in key_list if all(h in held_set for h in self._sub_hashes(key))
        ]
        if self._key_refreshed is not None and refreshed_keys:
            now = time.monotonic()
            for key in refreshed_keys:
                self._key_refreshed[key] = now
        slru = self._slru
        if slru is not None and refreshed_keys:
            with self._eviction_lock:
                for key in reversed(refreshed_keys):
                    slru.record_lru_refresh(key)
        if self._stats is not None:
            self._stats["refreshed_entries"] += len(held)
        return len(held) if count_entries else len(refreshed_keys)

    def touch_local_resident(self, keys: Sequence[OffloadKey]) -> int:
        """Zero-RPC arrival-time refresh of local host DRAM entries (skipping
        lazy-evict duplicates already cached in HBM)."""
        if not keys:
            return 0
        if self._exclusive_mode == "lazy_evict" and self._lazy_evict_pool:
            with self._eviction_lock:
                lazy_pool = self._lazy_evict_pool or ()
                filtered = [k for k in keys if k not in lazy_pool]
        else:
            filtered = list(keys)
        if not filtered:
            return 0
        return self._refresh_tail_first_keys(filtered)

    @property
    def remote_touch_enabled(self) -> bool:
        return self._remote_touch is not None

    def send_remote_touch(self, keys: Sequence[OffloadKey]) -> int:
        """Non-blocking UDP MRU touch hint for peer-owned prefix keys."""
        rt = self._remote_touch
        if rt is None or not keys:
            return 0
        return rt.send_keys(keys)

    def _drain_remote_touch_inbox(self) -> int:
        """EngineCore main-thread drain of incoming peer MRU touch hints."""
        rt = self._remote_touch
        if rt is None:
            return 0
        batches = rt.drain_inbox(self._remote_touch_max_drain)
        if not batches:
            return 0
        touched = 0
        for batch in batches:
            touched += self.touch_local_resident(batch)
        if touched > 0:
            rt.record_refreshed(touched)
        return touched

    def _maybe_spill_victims_to_peer(self) -> int:
        """Proactively spill oldest eligible probation/demoted victims from
        local host DRAM to peer DRAM via native C++ ``SaveRemote``."""
        if (
            not self._spill_to_peer
            or not self._spill_save_supported
            or self._spill_peer_raiden_id is None
            or self._slru is None
            or not isinstance(self._store, _EvictableStore)
        ):
            return 0
        now = time.monotonic()
        if now < self._spill_backoff_until:
            return 0
        inflight_keys = self._spill_inflight_keys
        inflight_hashes = self._spill_inflight_hashes
        if inflight_keys is None or inflight_hashes is None:
            return 0
        room = self._spill_max_inflight - len(inflight_keys)
        if room <= 0:
            return 0
        take = min(self._spill_batch_size, room)
        if self._spill_max_keys_per_s > 0.0:
            elapsed = max(0.0, now - self._spill_tokens_ts)
            self._spill_tokens_ts = now
            self._spill_tokens = min(
                float(self._spill_batch_size),
                self._spill_tokens + elapsed * self._spill_max_keys_per_s,
            )
            allowed = int(self._spill_tokens)
            if allowed <= 0:
                return 0
            take = min(take, allowed)
        unreg_until = self._spill_unreg_until
        if unreg_until:
            expired = [k for k, exp in unreg_until.items() if exp <= now]
            for k in expired:
                del unreg_until[k]
        slru = self._slru
        watermark_keys = int(self._capacity_keys * self._spill_high_watermark)
        with self._eviction_lock:
            if slru.tracked_count < watermark_keys:
                return 0
            exclude: set[OffloadKey] = set(inflight_keys)
            exclude.update(self._inflight_store_keys)
            if self._lazy_evict_pool:
                exclude.update(self._lazy_evict_pool)
            if unreg_until:
                exclude.update(unreg_until)
            candidates = slru.tail_spill_candidates(
                take,
                exclude=exclude,
                demoted_only=self._spill_demoted_only,
            )
        if not candidates:
            return 0
        # Verify every candidate is currently intact in local host DRAM and
        # not owned by an active local admission before calling SaveRemote.
        cand_subs = self._expand_keys(candidates)
        found = {h for h, _ in self._subset_host_lookup(cand_subs, pin_found=False)}
        ready_keys: list[OffloadKey] = []
        ready_subs: list[bytes] = []
        missing_keys: list[OffloadKey] = []
        for key in candidates:
            subs = self._sub_hashes(key)
            if any(h in self._hash_to_admission or h in inflight_hashes for h in subs):
                continue
            if all(h in found for h in subs):
                ready_keys.append(key)
                ready_subs.extend(subs)
            else:
                missing_keys.append(key)
        if missing_keys:
            with self._eviction_lock:
                for key in missing_keys:
                    slru.mark_missing(key)
        if not ready_keys:
            return 0
        store: Any = self._store
        try:
            ok = bool(store.save(ready_subs, dst_raiden_id=self._spill_peer_raiden_id))
        except TypeError:
            logger.warning(
                "TPURaidenOffloadingConnector: KVCacheStore.save does not "
                "accept dst_raiden_id; disabling SaveRemote spillover"
            )
            self._spill_save_supported = False
            return 0
        except Exception:  # noqa: BLE001 - spillover must never disrupt serving
            logger.exception(
                "TPURaidenOffloadingConnector: SaveRemote spill raised; backing off"
            )
            self._spill_backoff_until = now + 2.0
            self._l3_count("spill_launch_failed", 1)
            return 0
        if not ok:
            self._spill_backoff_until = now + 1.0
            self._l3_count("spill_launch_failed", 1)
            return 0
        for key in ready_keys:
            subs = self._sub_hashes(key)
            inflight_keys[key] = set(subs)
            for h in subs:
                inflight_hashes[h] = key
        if self._spill_max_keys_per_s > 0.0:
            self._spill_tokens = max(0.0, self._spill_tokens - len(ready_keys))
        self._l3_count("spill_submitted_keys", len(ready_keys))
        return len(ready_keys)

    def _handle_spill_poll(
        self,
        done: list[bytes],
        failed: list[bytes],
        existing: list[bytes],
        unregistered: list[bytes],
    ) -> None:
        """Process SaveRemote poll verdicts and evict locally only after the
        peer confirmed persistence and global-registry publication."""
        inflight_hashes = self._spill_inflight_hashes
        inflight_keys = self._spill_inflight_keys
        failed_keys = self._spill_failed_keys
        if not inflight_hashes or inflight_keys is None or failed_keys is None:
            return
        existing_set = set(existing)
        unreg_set = set(unregistered)
        # Note: C++ poll_save_status places `existing` and `unregistered` inside
        # `failed` as failure annotations; `existing` (and not `unregistered`)
        # means the peer already hosts and advertises the block.
        evictable_subs = (
            (set(done) | existing_set) - unreg_set
        ) & inflight_hashes.keys()
        bad_subs = ((set(failed) - existing_set) | unreg_set) & inflight_hashes.keys()
        if not evictable_subs and not bad_subs:
            return
        keys_to_evict: list[OffloadKey] = []
        unreg_keys: set[OffloadKey] = set()
        had_failure = False
        for sub_hash in bad_subs:
            key = inflight_hashes.pop(sub_hash, None)
            if key is None:
                continue
            failed_keys.add(key)
            had_failure = True
            if sub_hash in unreg_set:
                unreg_keys.add(key)
                self._l3_count("spill_unregistered_sub", 1)
            else:
                self._l3_count("spill_failed_sub", 1)
            rem = inflight_keys.get(key)
            if rem is not None:
                rem.discard(sub_hash)
                if not rem:
                    inflight_keys.pop(key, None)
                    failed_keys.discard(key)
        for sub_hash in evictable_subs:
            key = inflight_hashes.pop(sub_hash, None)
            if key is None:
                continue
            if sub_hash in existing_set:
                self._l3_count("spill_existing_sub", 1)
            else:
                self._l3_count("spill_done_sub", 1)
            rem = inflight_keys.get(key)
            if rem is not None:
                rem.discard(sub_hash)
                if not rem:
                    inflight_keys.pop(key, None)
                    if key in failed_keys:
                        failed_keys.discard(key)
                    else:
                        keys_to_evict.append(key)
        now = time.monotonic()
        if unreg_keys:
            unreg_until = self._spill_unreg_until
            if unreg_until is None:
                unreg_until = self._spill_unreg_until = {}
            expire = now + self._SPILL_UNREG_TTL_S
            for key in unreg_keys:
                unreg_until[key] = expire
        if had_failure:
            self._spill_backoff_until = now + 1.0
        if keys_to_evict:
            # Evict locally WITHOUT marking `_erased_keys`: the block remains
            # cluster-resident on the peer and discoverable via global lookup.
            try:
                evicted = int(self._store.evict(self._expand_keys(keys_to_evict)) or 0)
            except Exception:  # noqa: BLE001 - spill cleanup must not stop serving
                logger.exception(
                    "TPURaidenOffloadingConnector: spill local evict failed"
                )
                return
            if self._spill_unreg_until:
                for key in keys_to_evict:
                    self._spill_unreg_until.pop(key, None)
            self._l3_count("spill_evicted_keys", len(keys_to_evict))
            self._l3_count("spill_evicted_entries", evicted)

    def take_erased_block_hashes(self) -> set[bytes] | None:
        """Block hashes erased since the last drain (empty when none or not
        in evict mode); ``None`` on overflow so callers drop all cached
        external-warmth estimates."""
        if self._erased_overflow:
            self._erased_overflow = False
            self._erased_block_hashes = set()
            return None
        hashes = self._erased_block_hashes
        if not hashes:
            return set()
        self._erased_block_hashes = set()
        return hashes

    def is_erased(self, key: OffloadKey) -> bool:
        """Whether exclusive evict removed ``key`` and no store replaced it."""
        erased = self._erased_keys
        return bool(erased) and key in erased

    def erased_age(self, key: OffloadKey) -> float:
        """Seconds since exclusive evict removed ``key`` (-1 when absent)."""
        erased = self._erased_keys
        at = erased.get(key) if erased else None
        return -1.0 if at is None else time.monotonic() - at

    # -- OffloadingManager contract --------------------------------------

    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        self._live_req_ids.add(req_context.req_id)
        return RequestOffloadingContext()

    def on_request_finished(self, req_context: ReqContext) -> None:
        self._live_req_ids.discard(req_context.req_id)
        if self._pending_exclusive:
            self.drop_pending_exclusive(req_context.req_id)
        self._unloadable.pop(req_context.req_id, None)

    def set_queued_remote_probe(self, probe: Callable[[bytes], bool] | None) -> None:
        """Register the staged scheduler's check for queued remote sub-hashes."""
        self._queued_remote_probe = probe

    def mark_step_remote_loads(
        self, remote_slices: Mapping[OffloadKey, Mapping[bytes, object]] | None
    ) -> list[bytes]:
        """Mark prepared remote sub-hashes as busy across store-vs-load dispatch.

        `on_schedule_end` clears `_step_prepared_remote` before unstaged
        `build_connector_meta` drains urgent late-stores and submits loads;
        re-marking this step's remote loads ensures an urgent late-store skips
        colliding remote keys while non-colliding late-stores still drain
        strictly before any load writes into reallocated HBM blocks.
        """
        if not remote_slices:
            return []
        if self._step_prepared_remote is None:
            self._step_prepared_remote = set()
        added: list[bytes] = []
        for sub_map in remote_slices.values():
            for sub_hash in sub_map:
                self._step_prepared_remote.add(sub_hash)
                added.append(sub_hash)
        return added

    def clear_step_remote_loads(self, sub_hashes: Sequence[bytes]) -> None:
        """Remove temporary markers added by `mark_step_remote_loads`."""
        if self._step_prepared_remote is not None and sub_hashes:
            self._step_prepared_remote.difference_update(sub_hashes)

    def _is_remote_sub_hash_busy(self, sub_hash: bytes) -> bool:
        """Whether a remote/storage load for `sub_hash` is active, prepared
        this step, or queued in the staged scheduler."""
        return (
            sub_hash in self._hash_to_admission
            or (
                self._step_prepared_remote is not None
                and sub_hash in self._step_prepared_remote
            )
            or (
                self._queued_remote_probe is not None
                and self._queued_remote_probe(sub_hash)
            )
        )

    @property
    def remote_reads_enabled(self) -> bool:
        """Whether `lookup()` queries peer slices from the global registry."""
        return self._allow_remote_reads

    @property
    def dedup_remote_stores_enabled(self) -> bool:
        """Whether store preparation deduplicates keys resident on peers."""
        return self._dedup_remote_stores

    def begin_store_dedup_cache(self) -> None:
        """Enable a single-step cache of global dedup probe verdicts.

        Shared across all store probes within one scheduler step (both
        per-block write-back's store-ahead scan and every request's
        `prepare_store` under write-back or write-through), avoiding duplicate
        global RPCs for overlapping candidate keys in the same step.
        """
        if self._dedup_remote_stores:
            self._store_dedup_cache = {}

    def end_store_dedup_cache(self) -> None:
        """Drop the per-step global dedup verdict cache."""
        self._store_dedup_cache = None

    def prefetch_lookup_prefix(self, keys: Sequence[OffloadKey]) -> None:
        """Batch-probe a request's candidate prefix keys in one store lookup.

        Upstream `OffloadingConnectorScheduler._maximal_prefix_lookup` calls
        `lookup()` one key at a time. When global peer reads are enabled,
        probing a 50-block peer prefix key-by-key incurs 50 sequential gRPC
        round trips; batched probes resolve the whole prefix across peer/local
        islands in O(islands) RPCs and negative-cache the terminal miss so
        `lookup()` avoids a duplicate RPC.
        """
        if not self._allow_remote_reads or not keys:
            self._lookup_cache = None
            return
        sub_hashes = self._expand_keys(list(keys))
        cache: dict[bytes, Any] = {}
        pos = 0
        total_global_hits = 0
        ttl_cache = self._remote_ttl_cache
        now = time.monotonic() if ttl_cache is not None else 0.0
        for _ in range(_PREFETCH_MAX_ROUNDS):
            if pos >= len(sub_hashes):
                break
            # Never serve `_remote_ttl_cache` slices into `cache`: `prepare_load`
            # / `read_remote` must only consume fresh registry-validated slices.
            matches = self._probe(sub_hashes[pos:], enable_global=True)
            cache.update(matches)
            for h, blk in matches:
                if blk.status == self._block_status.REMOTE:
                    self._record_peer_raiden_id(blk)
                    if ttl_cache is not None:
                        self._remote_ttl_put(h, blk, now)
            total_global_hits += len(matches)
            pos += len(matches)
            if pos >= len(sub_hashes):
                break
            saw_storage = any(
                block.status == self._block_status.SHARED_STORAGE
                for _, block in matches
            )
            saw_remote = saw_storage or any(
                block.status == self._block_status.REMOTE for _, block in matches
            )
            if not saw_remote:
                # `sub_hashes[pos]` missed both local and global.
                if ttl_cache is not None:
                    self._remote_ttl_invalidate((sub_hashes[pos],))
                cache[sub_hashes[pos]] = None
                break
            local_matches = self._probe(sub_hashes[pos:])
            cache.update(local_matches)
            if not local_matches:
                if not saw_storage:
                    # `sub_hashes[pos]` missed both local and global.
                    # Storage-terminated prefixes skip Tier 0 for later keys, so
                    # leave those uncached for `lookup()` to check globally.
                    if ttl_cache is not None:
                        self._remote_ttl_invalidate((sub_hashes[pos],))
                    cache[sub_hashes[pos]] = None
                break
            pos += len(local_matches)
        self._lookup_cache = cache
        self._l3_count("prefetch_calls", 1)
        self._l3_count("prefetch_hit_sub", total_global_hits)

    def clear_lookup_cache(self) -> None:
        """Drop any per-request prefetched lookup answers."""
        self._lookup_cache = None

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        if key in self._unloadable.get(req_context.req_id, ()):
            return LookupResult.MISS
        if key in self._inflight_store_keys:
            return LookupResult.HIT_PENDING
        sub_hashes = self._sub_hashes(key)
        # A probe across all sub-hashes, not a claim: the store pins every
        # local hit it reports, and those pins go straight back below.
        # `prepare_load` takes them again when the scheduler commits to a load.
        # With the global registry enabled (and `allow_remote_reads`), local
        # misses query remote peer slices. If the registry is unreachable or
        # times out, the error is swallowed and lookup safely falls back to
        # local-only caching without failing requests.
        allow_remote = self._allow_remote_reads
        cache = self._lookup_cache
        from_cache = False
        if cache is not None and any(
            h in cache and cache[h] is None for h in sub_hashes
        ):
            return LookupResult.MISS
        if cache is not None and all(h in cache for h in sub_hashes):
            matches = [(h, cache[h]) for h in sub_hashes]
            from_cache = True
        else:
            matches = self._probe(sub_hashes, enable_global=allow_remote)
        if len(matches) < len(sub_hashes):
            return LookupResult.MISS
        all_local = True
        remote_slices: dict[bytes, Any] = {}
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
                if status == self._block_status.REMOTE:
                    self._record_peer_raiden_id(block)
                if self._is_remote_sub_hash_busy(sub_hash):
                    # A read_remote for this sub-hash is already prepared,
                    # queued, or in flight; a second launch on the same hash
                    # would collide in `_hash_to_admission` and C++ ReadRemote.
                    self._l3_count("lookup_remote_pending", 1)
                    return LookupResult.HIT_PENDING
                all_local = False
                remote_slices[sub_hash] = block
                continue
            return LookupResult.MISS
        if not all_local:
            self._remote_slices.update(remote_slices)
            peer = sum(
                1
                for b in remote_slices.values()
                if b.status == self._block_status.REMOTE
            )
            self._l3_count("lookup_remote_keys", 1)
            self._l3_count("lookup_peer_sub", peer)
            self._l3_count("lookup_storage_sub", len(remote_slices) - peer)
        elif self._enable_global:
            self._l3_count("lookup_local_keys", 1)
            if cache is not None and not from_cache:
                self._l3_count("prefetch_fallback_local_keys", 1)
        return LookupResult.HIT

    def record_store_range_skipped(self, count: int) -> None:
        """Record keys skipped by `store_chunk_index_range` partitioning."""
        self._l3_count("store_keys_range_skipped", count)

    def _l3_count(self, name: str, n: int) -> None:
        """Accumulate peer/storage-tier (L3) read counters for periodic logging."""
        if not n:
            return
        if self._l3_stats is None:
            self._l3_stats = collections.Counter()
        self._l3_stats[name] += n

    def _maybe_log_l3(self, interval_s: float = 30.0) -> None:
        """Emit one cumulative line per interval once any L3/peer counter moved."""
        slru = self._slru
        has_pool_activity = (self._enable_global or slru is not None) and (
            self._stored_key_count > 0 or self._evicted_key_count > 0
        )
        if not self._l3_stats and not has_pool_activity:
            return
        now = time.monotonic()
        if self._l3_last_log is not None and now - self._l3_last_log < interval_s:
            return
        self._l3_last_log = now
        if self._remote_busy_since is not None:
            self._remote_busy_s += max(0.0, now - self._remote_busy_since)
            self._remote_busy_since = now
        if self._remote_busy_s > 0.0:
            if self._l3_stats is None:
                self._l3_stats = collections.Counter()
            self._l3_stats["read_remote_busy_ms"] = round(self._remote_busy_s * 1000.0)
        parts = [f"{k}={v}" for k, v in sorted((self._l3_stats or {}).items())]
        if self._enable_global or slru is not None:
            with self._eviction_lock:
                evicted = self._evicted_key_count
                slru_st = slru.stats() if slru is not None else None
            parts.append(f"stored_keys={self._stored_key_count}")
            parts.append(f"evicted_keys={evicted}")
            parts.append(f"cap_keys={self._capacity_keys}")
            if slru_st is not None:
                parts.append(f"slru_prob={slru_st.probation}")
                parts.append(f"slru_prot={slru_st.protected}/{slru_st.protected_cap}")
                parts.append(f"slru_prom={slru_st.promotes}")
                parts.append(f"slru_dem={slru_st.demotes}")
                parts.append(f"slru_resc={slru_st.rescues}")
                parts.append(f"slru_pruned={slru_st.pruned}")
        logger.info("KV remote (peer/L3) reads: %s", " ".join(parts))

    def count_resident_prefix_tiers(self, keys: Iterable[OffloadKey]) -> list[bool]:
        """Per-chunk remote flags for the leading resident prefix of ``keys``.

        Each entry corresponds to one leading resident ``OffloadKey``: ``False``
        when every sub-hash of the key is locally resident (or pending local
        admission), and ``True`` when at least one sub-hash requires a remote
        peer read. Side-effect free (same unpinned probes as
        ``count_resident_prefix``).
        """
        if not self._allow_remote_reads:
            return [False] * self.count_resident_prefix(keys)
        all_keys = list(keys)
        if not all_keys:
            return []
        host = (self._block_status.HOST, self._block_status.HOST_AND_HBM)
        hbm = self._block_status.HBM
        remote = self._block_status.REMOTE
        # Probe local host memory first (in-memory, zero network RPC): if
        # the whole prefix is local we skip the global registry altogether;
        # otherwise issue one batched global probe over only the remaining
        # suffix, then continue across any peer->local boundary locally.
        sub_hashes = self._expand_keys(all_keys)
        sub_is_remote: list[bool] = []
        for sub_hash, block in self._probe(sub_hashes):
            status = block.status
            if status in host or (
                status == hbm and sub_hash in self._hash_to_admission
            ):
                sub_is_remote.append(False)
            else:
                break
        found = len(sub_is_remote)
        if found < len(sub_hashes):
            ttl_cache = self._remote_ttl_cache
            now = time.monotonic() if ttl_cache is not None else 0.0
            saw_remote = False
            if ttl_cache is not None:
                ttl_hits = 0
                while found < len(sub_hashes):
                    cached_block = self._remote_ttl_get(sub_hashes[found], now)
                    if cached_block is None:
                        break
                    sub_is_remote.append(True)
                    saw_remote = True
                    found += 1
                    ttl_hits += 1
                if ttl_hits:
                    self._l3_count("remote_ttl_hit_sub", ttl_hits)
            if found < len(sub_hashes):
                for sub_hash, block in self._probe(
                    sub_hashes[found:], enable_global=True
                ):
                    status = block.status
                    if status in host or (
                        status == hbm and sub_hash in self._hash_to_admission
                    ):
                        sub_is_remote.append(False)
                    elif status == remote:
                        self._record_peer_raiden_id(block)
                        if ttl_cache is not None:
                            self._remote_ttl_put(sub_hash, block, now)
                        sub_is_remote.append(True)
                        saw_remote = True
                    else:
                        break
            found = len(sub_is_remote)
            if saw_remote and found < len(sub_hashes):
                for sub_hash, block in self._probe(sub_hashes[found:]):
                    status = block.status
                    if status in host or (
                        status == hbm and sub_hash in self._hash_to_admission
                    ):
                        sub_is_remote.append(False)
                    else:
                        break
        factor = self._device_block_size_factor
        num_keys = len(sub_is_remote) // factor
        if factor == 1:
            return sub_is_remote[:num_keys]
        return [
            any(sub_is_remote[i * factor : (i + 1) * factor]) for i in range(num_keys)
        ]

    def count_resident_prefix(self, keys: Iterable[OffloadKey]) -> int:
        """Number of leading `keys` whose bytes are (or are being saved) on host
        (or on a peer when remote reads are enabled).

        For admission ranking only (`ExternalPrefixProbe`): unpinned probes,
        so it leaves no pins, no LRU reorder and no per-request state. A save
        in flight counts as resident, as `lookup` would answer HIT_PENDING.
        Storage-tier entries are not counted.

        `keys` is consumed in doubling batches up to the first miss, so a
        lazy iterable of a long cold prompt costs a few keys, not all of them.
        """
        if self._allow_remote_reads:
            return len(self.count_resident_prefix_tiers(keys))
        host = (self._block_status.HOST, self._block_status.HOST_AND_HBM)
        hbm = self._block_status.HBM
        it = iter(keys)
        resident = 0
        batch = _RESIDENT_PROBE_FIRST_BATCH
        while chunk := list(itertools.islice(it, batch)):
            sub_hashes = self._expand_keys(chunk)
            found = 0
            for sub_hash, block in self._probe(sub_hashes):
                status = block.status
                if status in host or (
                    status == hbm and sub_hash in self._hash_to_admission
                ):
                    found += 1
                else:
                    break
            resident += found
            if found < len(sub_hashes):
                break
            batch *= 2
        return resident // self._device_block_size_factor

    def _count_global_resident_prefix(
        self,
        keys: Sequence[OffloadKey],
        resident_statuses: tuple[Any, ...],
    ) -> int:
        """Batch-probe `keys` globally and return the leading full-key hit count."""
        if not keys:
            return 0
        sub_hashes = self._expand_keys(list(keys))
        matches = self._probe(sub_hashes, enable_global=True)
        self._l3_count("dedup_global_rpcs", 1)
        factor = self._device_block_size_factor
        full_keys = 0
        for i in range(len(matches) // factor):
            chunk = matches[i * factor : (i + 1) * factor]
            if all(block.status in resident_statuses for _, block in chunk):
                full_keys += 1
            else:
                break
        return full_keys

    def _find_remote_resident_keys(
        self,
        non_local: Sequence[OffloadKey],
        resident_statuses: tuple[Any, ...],
    ) -> set[OffloadKey]:
        """Return the subset of `non_local` resident on a peer in O(1) RPCs.

        `KVCacheStore.lookup(..., enable_global=True)` stops at the first miss,
        so probing one key at a time on a 1024-block write-back flush stalls
        EngineCore with 1024 sequential gRPCs. Instead:
        1. One batched prefix probe resolves all-remote flushes (1 RPC) and any
           remote prefix preceding a cold suffix.
        2. When unprobed keys remain past the first miss, one tail probe checks
           for a missing-head / remote-tail or mid-chain hole (leaving all-cold
           and prefix-remote+cold-suffix flushes at <= 2 RPCs).
        3. Only if the tail is remote, bounded binary search (<= 6 RPCs, each
           batch-resolving `[mid:hi]`) locates the remote suffix in <= 8 RPCs
           total.
        """
        cache = self._store_dedup_cache
        remote: set[OffloadKey] = set()
        uncached: list[OffloadKey] = []
        seen_uncached: set[OffloadKey] = set()
        cache_hits = 0
        for key in non_local:
            if cache is not None and key in cache:
                cache_hits += 1
                if cache[key]:
                    remote.add(key)
            elif key not in seen_uncached:
                seen_uncached.add(key)
                uncached.append(key)
        if cache_hits:
            self._l3_count("dedup_cache_hits", cache_hits)
        if not uncached:
            return remote

        found: set[OffloadKey] = set()
        prefix = self._count_global_resident_prefix(uncached, resident_statuses)
        if prefix:
            found.update(uncached[:prefix])
        if prefix < len(uncached) - 1:
            tail_idx = len(uncached) - 1
            if self._count_global_resident_prefix(
                uncached[tail_idx:], resident_statuses
            ):
                found.add(uncached[tail_idx])
                lo = prefix + 1
                hi = tail_idx
                for _ in range(_DEDUP_MAX_BISECT_PROBES):
                    if lo >= hi:
                        break
                    mid = (lo + hi) // 2
                    hit = self._count_global_resident_prefix(
                        uncached[mid:hi], resident_statuses
                    )
                    if hit:
                        found.update(uncached[mid : mid + hit])
                        hi = mid
                    else:
                        lo = mid + 1
        if cache is not None:
            for key in uncached:
                cache[key] = key in found
        remote.update(found)
        return remote

    def _classify_store_keys(
        self, keys: Sequence[OffloadKey]
    ) -> tuple[list[OffloadKey], list[OffloadKey], int]:
        """Classify candidate store `keys` into `(to_store, local_resident,
        remote_skipped)`.

        Checks local residency first (0 network RPCs), then batch-probes any
        remaining non-local keys globally when `dedup_remote_stores` is enabled.
        """
        resident_statuses = (
            self._block_status.HOST,
            self._block_status.HOST_AND_HBM,
            self._block_status.REMOTE,
        )
        non_local: list[OffloadKey] = []
        resident_keys: list[OffloadKey] = []
        remote_skipped = 0
        for key in keys:
            if key in self._inflight_store_keys:
                continue
            sub_hashes = self._sub_hashes(key)
            matches = self._probe(sub_hashes)
            if len(matches) == len(sub_hashes) and all(
                block.status in resident_statuses for _, block in matches
            ):
                if all(
                    block.status != self._block_status.REMOTE for _, block in matches
                ):
                    resident_keys.append(key)
                else:
                    remote_skipped += 1
                continue
            non_local.append(key)
        if not self._dedup_remote_stores or not non_local:
            return non_local, resident_keys, remote_skipped
        remote_set = self._find_remote_resident_keys(non_local, resident_statuses)
        to_store: list[OffloadKey] = []
        for key in non_local:
            if key in remote_set:
                remote_skipped += 1
            else:
                to_store.append(key)
        return to_store, resident_keys, remote_skipped

    def keys_to_store(self, keys: Sequence[OffloadKey]) -> set[OffloadKey]:
        """The `keys` `prepare_store` would save now. Unpinned probes, so it
        refreshes nothing, unlike `prepare_store`'s refresh of resident keys."""
        to_store, _, _ = self._classify_store_keys(keys)
        return set(to_store)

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
        skip = (self._block_status.REMOTE, self._block_status.SHARED_STORAGE)
        for key in keys:
            sub_hashes = self._sub_hashes(key)
            held = [
                sub_hash
                for sub_hash, block in self._store.lookup(sub_hashes)
                if block.status not in skip
            ]
            if held:
                self._store.release(held)

    def slru_stats(self) -> SlruStats | None:
        """Point-in-time ``SlruStats``, or ``None`` when SLRU is disabled."""
        slru = self._slru
        if slru is None:
            return None
        with self._eviction_lock:
            return slru.stats()

    def _slru_rescue_before_insert(self, keys: list[OffloadKey]) -> None:
        """Move protected SLRU entries sitting at the C++ LRU tail back to MRU
        via pin-balanced ``lookup`` + ``release`` (``Δpin == 0``) before
        ``insert()`` evicts cold probation entries.

        Probes each candidate independently because ``KVCacheStore.lookup``
        stops at the first miss; a single stale entry therefore cannot cancel
        or prune live protected candidates behind it.
        """
        slru = self._slru
        if slru is None or not keys:
            return
        with self._eviction_lock:
            new_count = sum(1 for key in keys if not slru.contains(key))
            if new_count <= 0:
                return
            exclude: set[OffloadKey] = set(keys)
            if self._spill_inflight_keys:
                exclude.update(self._spill_inflight_keys)
            # Cap rescues per batch so a single insert cannot spin across the
            # whole protected segment when probation is temporarily empty.
            to_rescue = slru.rescue_candidates(
                new_count,
                exclude=exclude,
                max_rescues=max(64, new_count * 16),
            )
        if not to_rescue:
            return
        factor = max(self._device_block_size_factor, 1)
        host = (self._block_status.HOST, self._block_status.HOST_AND_HBM)
        skip = (self._block_status.REMOTE, self._block_status.SHARED_STORAGE)
        outcomes: list[tuple[OffloadKey, bool]] = []
        for key in to_rescue:
            sub_hashes = self._sub_hashes(key)
            host_count = 0
            held: list[bytes] = []
            try:
                for sub_hash, block in self._store.lookup(sub_hashes):
                    if block.status not in skip:
                        held.append(sub_hash)
                    if block.status in host:
                        host_count += 1
            finally:
                if held:
                    self._store.release(held)
            outcomes.append((key, host_count >= factor))
        with self._eviction_lock:
            for key, ok in outcomes:
                if ok:
                    slru.mark_rescued(key)
                else:
                    slru.mark_missing(key)

    def refresh_resident(self, keys: Sequence[OffloadKey]) -> int:
        """Move the host-resident leading run of `keys` to the LRU's MRU end.

        One pinned lookup over the chain's sub-hashes (it stops at the first
        one that is not resident, which is also where a prefix lookup would
        stop), then one release in reverse, so the chain head is released
        last and is the last of the chain to be evicted: without it the head,
        stored first and then served from HBM where the host is never asked,
        ages out first and strands the rest of the chain behind a miss.
        Entries a store or load holds keep their pins (the lookup's pin is
        handed straight back); storage-tier and peer entries hold no pin and
        are not released, as in `touch`. Returns the entries refreshed.
        """
        if not keys:
            return 0
        if self._dedup_remote_stores:
            # A sibling may own any chunk, so a local gap is not the chain's end.
            return self._refresh_tail_first_keys(keys, count_entries=True)
        host = (self._block_status.HOST, self._block_status.HOST_AND_HBM)
        held: list[bytes] = []
        stop = False
        for sub_hash, block in self._store.lookup(self._expand_keys(list(keys))):
            # The lookup pinned every local hit; give back the ones past the
            # host run (an in-flight save's HBM entry) right away, unrefreshed.
            if stop or block.status not in host:
                stop = True
                if block.status not in (
                    self._block_status.REMOTE,
                    self._block_status.SHARED_STORAGE,
                ):
                    self._store.release([sub_hash])
                continue
            held.append(sub_hash)
        if held:
            self._store.release(held[::-1])
            refreshed_keys = list(keys)[
                : len(held) // max(self._device_block_size_factor, 1)
            ]
            if self._key_refreshed is not None:
                now = time.monotonic()
                for key in refreshed_keys:
                    self._key_refreshed[key] = now
            slru = self._slru
            if slru is not None and refreshed_keys:
                with self._eviction_lock:
                    for key in reversed(refreshed_keys):
                        slru.record_lru_refresh(key)
        stats = self._stats
        if stats is not None:
            stats["refreshed_entries"] += len(held)
        return len(held)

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
        key_remote_slices: dict[OffloadKey, dict[bytes, object]] = {}
        local_hashes: list[bytes] = []
        host_block_of: dict[bytes, int] = {}
        idx = 0
        in_empty_remote_run = False
        while idx < len(sub_hashes):
            stashed: Any = self._remote_slices.get(sub_hashes[idx])
            is_stashed_remote = (
                stashed is not None and stashed.status == self._block_status.REMOTE
            )
            if in_empty_remote_run and is_stashed_remote:
                # Once a peer REMOTE slice missed both local DRAM and any
                # storage tier, probe subsequent stashed REMOTE hashes singly
                # so long peer runs stay O(N) instead of O(N^2) suffix copies
                # while preserving local-residency precedence.
                probe_end = idx + 1
            elif in_empty_remote_run and self._remote_slices:
                probe_end = len(sub_hashes)
                for j in range(idx, len(sub_hashes)):
                    entry: Any = self._remote_slices.get(sub_hashes[j])
                    if entry is not None and entry.status == self._block_status.REMOTE:
                        probe_end = j
                        break
            else:
                probe_end = len(sub_hashes)
            matched = self._store.lookup(sub_hashes[idx:probe_end])
            local_run = next(
                (
                    i
                    for i, (_, block) in enumerate(matched)
                    if block.status == self._block_status.SHARED_STORAGE
                ),
                len(matched),
            )
            local_hashes.extend(sub_hash for sub_hash, _ in matched[:local_run])
            host_block_of.update(
                (sub_hash, block.host_block_id)
                for sub_hash, block in matched[:local_run]
            )
            idx += local_run
            if idx == len(sub_hashes):
                break
            if idx == probe_end:
                continue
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
                key = keys[pos // self._device_block_size_factor]
                key_remote_slices.setdefault(key, {})[sub_hashes[pos]] = block
                resolved_to = pos + 1
            if resolved_to == idx:
                # Not resident, not a peer's, not in storage: the entry the
                # lookup promised is gone. Give back the pins taken so far and
                # return an unpinned spec so submit_load_job fails the job
                # cleanly and the blocks recompute.
                if local_hashes:
                    self._store.release(local_hashes)
                lost_key = keys[idx // self._device_block_size_factor]
                num_unloadable = self._record_unloadable(
                    req_context.req_id, keys, {lost_key}
                )
                logger.warning(
                    "TPURaidenOffloadingConnector: prepare_load lost sub-block "
                    "%d of %d for request %s to eviction; the load job will fail "
                    "cleanly, the blocks recompute, and this request is not "
                    "offered %d of its %d keys again",
                    idx + 1,
                    len(sub_hashes),
                    req_context.req_id,
                    num_unloadable,
                    len(keys),
                )
                return RaidenLoadStoreSpec(keys, pinned=False)
            if local_run == len(matched):
                resolved_block: Any = remote_slices.get(sub_hashes[idx])
                if (
                    resolved_block is not None
                    and resolved_block.status == self._block_status.REMOTE
                ):
                    in_empty_remote_run = True
            idx = resolved_to
        if remote_slices:
            self._pending_remote_slices.update(remote_slices)
            if self._step_prepared_remote is not None:
                self._step_prepared_remote.update(remote_slices)
        return RaidenLoadStoreSpec(
            keys,
            host_block_ids=[host_block_of.get(sub_hash, -1) for sub_hash in sub_hashes],
            remote_slices=key_remote_slices,
        )

    _KEY_TRACE_CAP = 4_000_000

    def enable_loss_trace(self) -> None:
        """Remember each key's last store-side event (TPU_RAIDEN_LOSS_TRACE)."""
        self._key_events = {}
        self._key_refreshed = {}
        self._key_stored_at = {}

    def _trace(self, keys: Iterable[OffloadKey], event: str) -> None:
        events = self._key_events
        if events is None:
            return
        now = time.monotonic()
        stored_at = self._key_stored_at
        for key in keys:
            if key in events or len(events) < self._KEY_TRACE_CAP:
                events[key] = (event, now)
                if event == "stored" and stored_at is not None:
                    stored_at[key] = now

    def explain_missing(self, key: OffloadKey) -> tuple[str, float, float, float]:
        """(last event, seconds since it, seconds since the last refresh,
        seconds since the last successful store), each -1 when unknown, for a
        key a host lookup did not find; "never" for a key no store offered."""
        events = self._key_events or {}
        now = time.monotonic()
        event, at = events.get(key, ("never", None))
        refreshed = (self._key_refreshed or {}).get(key)
        stored = (self._key_stored_at or {}).get(key)
        return (
            event,
            -1.0 if at is None else now - at,
            -1.0 if refreshed is None else now - refreshed,
            -1.0 if stored is None else now - stored,
        )

    def prepare_store(self, keys, req_context: ReqContext) -> PrepareStoreOutput | None:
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
        keys_to_store, resident_keys, remote_skipped = self._classify_store_keys(keys)
        stats = self._stats
        if stats is not None:
            stats["store_keys_offered"] += len(keys)
            stats["store_keys_resident"] += len(resident_keys)
            stats["store_keys_remote_skipped"] += remote_skipped
            stats["store_keys_new"] += len(keys_to_store)
        if remote_skipped:
            self._l3_count("store_keys_remote_skipped", remote_skipped)
        slru = self._slru
        lazy_rescued: list[OffloadKey] = []
        if (
            resident_keys
            and self._exclusive_mode == "lazy_evict"
            and self._lazy_evict_pool
        ):
            with self._eviction_lock:
                pool = self._lazy_evict_pool
                if pool:
                    for key in resident_keys:
                        if pool.pop(key, None) is not None:
                            lazy_rescued.append(key)
            if lazy_rescued and stats is not None:
                stats["exclusive_lazy_rescued"] += len(lazy_rescued)
        if resident_keys and (
            self._lru_refresh_on_store
            or (slru is not None and self._exclusive_mode == "off")
        ):
            # The store skips these, and nothing else refreshes them while HBM
            # serves the chain; this flush is the last look before HBM evicts
            # it. Under SLRU (non-exclusive) we also refresh even when
            # TPU_RAIDEN_LRU_REFRESH=0 so physical C++ LRU order stays aligned
            # with the SLRU promotion below.
            self.refresh_resident(resident_keys)
        if slru is not None and resident_keys and self._exclusive_mode == "off":
            # A key already resident in local host DRAM on a subsequent
            # prepare_store is a true multi-turn reuse (Turn 1 inserts go into
            # keys_to_store, not resident_keys). Promote in reverse order so
            # chain head #0 remains newest in both C++ LRU and SLRU shadow.
            with self._eviction_lock:
                for key in reversed(resident_keys):
                    slru.record_hit(key)
        elif slru is not None and lazy_rescued:
            # Under lazy_evict, only keys rescued from `_lazy_evict_pool`
            # (loaded from DRAM and spilled back from HBM with 0 DMA) promote
            # into SLRU protected, keeping HBM duplicates from saturating it.
            with self._eviction_lock:
                for key in reversed(lazy_rescued):
                    slru.record_hit(key)
        if len(keys_to_store) > self._capacity_keys:
            return None
        # Atomic admission happens at job-submit time via insert; in-flight
        # tracking here only stops duplicate admission of the same key from a
        # concurrent request.
        self._inflight_store_keys.update(keys_to_store)
        self._trace(keys_to_store, "offered")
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
        """Callback invoked by Raiden C++ store upon host LRU cache eviction,
        and synchronously during an exclusive-restore evict."""
        with self._eviction_lock:
            discarding = self._excl_evicting
            evicted_sink = self._excl_evicted_keys
            for sub_hash in evicted_hashes:
                parsed = self._sub_hash_to_offload_key(sub_hash)
                if parsed is None:
                    continue
                key, sub_idx = parsed
                slru = self._slru
                if slru is not None:
                    slru.on_evict(key)
                if self._lazy_evict_pool:
                    self._lazy_evict_pool.pop(key, None)
                if sub_hash in discarding:
                    self._trace((key,), "erased")
                    if evicted_sink is not None:
                        evicted_sink.add(key)
                    if self._stats is not None:
                        self._stats["exclusive_discarded_entries"] += 1
                else:
                    self._trace((key,), "evicted")
                sub_indices = self._evicted_sub_hashes.setdefault(key, set())
                if not sub_indices:
                    # Report eviction on the first sub-block loss: the logical
                    # block is no longer intact or retrievable from host cache.
                    self._evicted_keys_queue.append(key)
                    self._evicted_key_count += 1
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
        self._pending_remote_slices.clear()
        if self._step_prepared_remote is not None:
            self._step_prepared_remote.clear()
        self._lookup_cache = None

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
        return bool(self._admissions) or bool(self._store_jobs)

    def shutdown(self) -> None:
        # Unregister first: the callback runs on a Raiden-owned thread and
        # must not fire into a half-torn-down manager while jobs drain.
        if self._remote_touch is not None:
            self._remote_touch.close()
        if self._supports_eviction_callback:
            self._store.set_eviction_callback(None)
        if self._admissions or self._store_jobs:
            self.drain_jobs(set(self._admissions) | set(self._store_jobs))

    # -- job submission bridge (called by the connector scheduler) --------

    def submit_store_job(
        self, job_id: int, keys: list[OffloadKey], device_block_ids: list[int]
    ) -> None:
        """Admit and launch a store job, as pieces when saves are paced."""
        if self._max_inflight_stores <= 0 or not keys:
            self._submit_store_batch(job_id, keys, device_block_ids)
            return
        keys_per_piece = max(
            self._max_inflight_stores // self._device_block_size_factor, 1
        )
        # Device-block order, so each piece keeps runs of consecutive blocks,
        # while retaining the full job's caller prefix order for SLRU promotion.
        logical_keys = list(keys)
        device_block_ids, keys = map(
            list, zip(*sorted(zip(device_block_ids, keys), key=lambda p: p[0]))
        )
        self._store_jobs[job_id] = _PacedStore(
            queued=deque(
                (keys[i : i + keys_per_piece], device_block_ids[i : i + keys_per_piece])
                for i in range(0, len(keys), keys_per_piece)
            ),
            logical_keys=logical_keys,
        )
        self._launch_queued_stores()

    def _launch_queued_stores(self) -> None:
        """Launch store pieces while fewer than `_max_inflight_stores`
        sub-blocks are saving.

        A save reads the KV pool from HBM while the next forward writes it, and
        the forward waits for every read already issued, so one large save
        stalls every running request for its whole duration. Each piece is
        its own insert + save, so the store's host-capacity check covers
        exactly what the piece saves.
        """
        self._fold_store_pieces()
        for job_id, job in list(self._store_jobs.items()):
            while job.queued:
                if sum(self._piece_sub_blocks.values()) >= self._max_inflight_stores:
                    return
                keys, device_block_ids = job.queued.popleft()
                piece_id = self._next_piece_id
                self._next_piece_id -= 1
                self._piece_parent[piece_id] = job_id
                self._piece_sub_blocks[piece_id] = (
                    len(keys) * self._device_block_size_factor
                )
                job.live.add(piece_id)
                self._submit_store_batch(piece_id, keys, device_block_ids)
                # A piece can finish inside the submit (insert rejected,
                # nothing new to save): give its room back at once.
                self._fold_store_pieces()

    def _promote_paced_erased(self, job: _PacedStore) -> None:
        slru = self._slru
        if slru is None or not job.erased_saved:
            return
        with self._eviction_lock:
            for key in reversed(job.logical_keys):
                if key in job.erased_saved:
                    slru.promote_if_present(key)

    def _fold_store_pieces(self) -> None:
        """Replace finished pieces by their job's finish, once its last piece
        is done."""
        kept: list[FinishedJob] = []
        for finished in self._finished:
            job_id = self._piece_parent.pop(finished.job_id, None)
            if job_id is None:
                kept.append(finished)
                continue
            self._piece_sub_blocks.pop(finished.job_id, None)
            job = self._store_jobs[job_id]
            job.live.discard(finished.job_id)
            job.failed |= not finished.success
            if not job.live and not job.queued:
                del self._store_jobs[job_id]
                self._promote_paced_erased(job)
                if (
                    not job.failed
                    and self._tail_first_store_order
                    and len(job.logical_keys) > 1
                ):
                    self._refresh_tail_first_keys(job.logical_keys)
                kept.append(
                    FinishedJob(
                        job_id=job_id, op=AdmissionOp.STORE, success=not job.failed
                    )
                )
        self._finished = kept

    def _cancel_queued_store_pieces(self, job_ids: set[int]) -> set[int]:
        """Drop the unlaunched pieces of `job_ids` (their source blocks are
        about to be reused); return the ids of their launched pieces."""
        pieces: set[int] = set()
        for job_id in job_ids & self._store_jobs.keys():
            job = self._store_jobs[job_id]
            if job.queued:
                job.failed = True
                for keys, _ in job.queued:
                    self._inflight_store_keys.difference_update(keys)
                job.queued.clear()
            if not job.live:
                del self._store_jobs[job_id]
                self._promote_paced_erased(job)
                self._finished.append(
                    FinishedJob(job_id=job_id, op=AdmissionOp.STORE, success=False)
                )
            pieces |= job.live
        return pieces

    def _submit_store_batch(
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
        orig_logical = list(keys)
        # Device-block order: the store hands out host blocks in insert order,
        # so a run of consecutive device blocks lands on consecutive host
        # blocks and moves as one copy (see `_dma_order`).
        if keys:
            device_block_ids, keys = map(
                list, zip(*sorted(zip(device_block_ids, keys), key=lambda p: p[0]))
            )
        # A live or queued remote load owns these sub-hashes; admitting a store
        # for them would collide in `_hash_to_admission`.
        held_keys = {
            key
            for key in keys
            if any(
                self._is_remote_sub_hash_busy(sub_hash)
                for sub_hash in self._sub_hashes(key)
            )
        }
        if held_keys:
            self._inflight_store_keys.difference_update(held_keys)
            self._trace(held_keys, "skipped_live_load")
            kept = [
                (key, block_id)
                for key, block_id in zip(keys, device_block_ids)
                if key not in held_keys
            ]
            keys = [key for key, _ in kept]
            device_block_ids = [block_id for _, block_id in kept]
            orig_logical = [key for key in orig_logical if key not in held_keys]
            if not keys:
                self._finished.append(
                    FinishedJob(job_id=job_id, op=AdmissionOp.STORE, success=True)
                )
                return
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
        if self._exclusive_mode == "lazy_evict":
            self._lazy_evict_before_insert(keys)
        if self._slru is not None:
            self._slru_rescue_before_insert(keys)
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
            logical_keys=orig_logical,
            retries_left=_SAVE_RETRIES,
        )
        self._admissions[job_id] = admission
        for sub_hash in to_save:
            self._hash_to_admission[sub_hash] = admission
        slru = self._slru
        if slru is not None:
            saved_set = set(to_save)
            with self._eviction_lock:
                for key in keys:
                    if any(h in saved_set for h in self._sub_hashes(key)):
                        slru.record_insert(key)

    def submit_load_job(
        self,
        job_id: int,
        keys: list[OffloadKey],
        device_block_ids: list[int],
        req_id: str,
        pinned: bool = True,
        host_block_ids: Sequence[int] | None = None,
        remote_slices: Mapping[OffloadKey, Mapping[bytes, object]] | None = None,
    ) -> None:
        """Launch a load job; entries were pinned in prepare_load.

        `host_block_ids` (from the spec `prepare_load` returned) orders the
        local transfer for `_dma_order`. `remote_slices` (from the same spec)
        identifies the peer/storage sub-hashes for this job alone so a queued
        remote load cannot collide with a concurrent local load of the same
        sub-hash."""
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
        remote_map: dict[bytes, object] | None = None
        if remote_slices is not None:
            remote_map = {}
            for key in keys:
                sub_map = remote_slices.get(key)
                if sub_map:
                    remote_map.update(sub_map)
        # Partition by where prepare_load found each sub-hash: one that came
        # with a peer or storage slice is read from there, everything else is
        # pinned in the local host pool. The slice is the only record of a peer
        # block — read_remote writes nothing to the local directory, so no live
        # probe could rediscover it. Only the BYTES are non-local: every
        # destination is one of this instance's HBM blocks. The destination
        # lists are disjoint subsequences of `device_ids`, each preserving its
        # batch's hash-to-block pairing, because load() and read_remote() both
        # require block_hashes[i] to line up with device_block_ids[i].
        peer_batches: defaultdict[object, _ReadBatch] = defaultdict(_ReadBatch)
        storage_batch = _ReadBatch()
        local_hashes: list[bytes] = []
        dst_device_ids_for_local: list[int] = []
        local_host_ids: list[int] = []
        for i, (sub_hash, dev_id) in enumerate(zip(sub_hashes, device_ids)):
            if self._step_prepared_remote is not None:
                self._step_prepared_remote.discard(sub_hash)
            block: Any = (
                remote_map.get(sub_hash)
                if remote_map is not None
                else self._pending_remote_slices.pop(sub_hash, None)
            )
            if block is None:
                local_hashes.append(sub_hash)
                dst_device_ids_for_local.append(dev_id)
                local_host_ids.append(host_block_ids[i] if host_block_ids else -1)
            elif block.status == self._block_status.REMOTE:
                peer_batches[block.raiden_id].add(sub_hash, block, dev_id)
            else:  # SHARED_STORAGE
                storage_batch.add(sub_hash, block, dev_id)
        # One read_remote call takes a single peer's slices; storage slices
        # may join any call, so they go with the first peer's, or alone when
        # no peer is involved.
        remote_batches = list(peer_batches.values())
        if storage_batch.hashes:
            if remote_batches:
                remote_batches[0].extend(storage_batch)
            else:
                remote_batches.append(storage_batch)
        remote_hashes = [h for batch in remote_batches for h in batch.hashes]

        def _fail_launch(
            what: str, failed_hashes: list[bytes], in_flight: list[bytes]
        ) -> None:
            # failed_hashes: the refused batch and every batch not yet launched.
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
                # Earlier launches succeeded: the job must stay non-terminal
                # until their transfers resolve, then the finalizer runs the
                # failure cleanup exactly once. Like a launched job, it holds
                # every sub-hash the finalizer will release, launched or not,
                # so no other job admits one in the meantime.
                self._admissions[job_id] = admission
                for sub_hash in sub_hashes:
                    self._hash_to_admission[sub_hash] = admission
                return
            # Nothing in flight: immediately terminal. The finalizer keeps
            # HOST entries intact, deletes freshly installed REMOTE entries
            # (landing blocks freed, the registry keeps the peer mapping),
            # and marks the failed keys unloadable for this request,
            # matching a polled failure.
            self._finalize(admission)

        if host_block_ids and local_hashes:
            local_hashes, dst_device_ids_for_local, local_host_ids = _dma_order(
                local_hashes, dst_device_ids_for_local, local_host_ids
            )
        if self._max_inflight_loads > 0 or (
            remote_batches and self._max_inflight_remote_load_chunks > 0
        ):
            # Local, remote, and mixed loads share the host->HBM transfer path
            # (`_launch_queued_loads`), so all of them are paced against
            # `_max_inflight_loads`.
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
            run_starts: list[bool] = []
            if (
                local_hashes
                and self._max_inflight_loads > 0
                and self._max_inflight_load_runs > 0
            ):
                self._load_stats.add_submitted(dst_device_ids_for_local, local_host_ids)
                run_starts = _run_starts(dst_device_ids_for_local, local_host_ids)
            self._queued_loads.append(
                _QueuedLoad(
                    admission,
                    local_hashes,
                    dst_device_ids_for_local,
                    run_starts,
                    deque(remote_batches),
                )
            )
            self._launch_queued_loads()
            return
        if local_hashes and not self._store.load(
            local_hashes, dst_device_ids_for_local
        ):
            _fail_launch("load()", local_hashes, [])
            return
        in_flight = list(local_hashes)
        for batch in remote_batches:
            if not self._store.read_remote(
                batch.hashes, batch.slices, batch.device_ids
            ):
                self._l3_count("read_remote_launch_failed", 1)
                launched = set(in_flight)
                _fail_launch(
                    "read_remote()",
                    [h for h in remote_hashes if h not in launched],
                    in_flight,
                )
                return
            in_flight.extend(batch.hashes)
            self._l3_count("read_remote_calls", 1)
            self._l3_count("read_remote_sub", len(batch.hashes))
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

    def abandon_load(
        self,
        keys: list[OffloadKey],
        remote_slices: Mapping[OffloadKey, Mapping[bytes, object]] | None = None,
    ) -> None:
        """Give back what `prepare_load` took for keys that will never load.

        Staged loads launch in parts (`raiden_staging`); when one part fails,
        the parts not yet launched are dropped. Their local sub-hashes still
        hold the lookup pins and their peer or storage sub-hashes hold no local
        pin: release only the local ones.
        """
        local: list[bytes] = []
        if remote_slices is not None:
            for key in keys:
                sub_map = remote_slices.get(key)
                for sub_hash in self._sub_hashes(key):
                    if self._step_prepared_remote is not None:
                        self._step_prepared_remote.discard(sub_hash)
                    if sub_map and sub_hash in sub_map:
                        self._pending_remote_slices.pop(sub_hash, None)
                    else:
                        local.append(sub_hash)
        else:
            for sub_hash in self._expand_keys(list(keys)):
                if self._step_prepared_remote is not None:
                    self._step_prepared_remote.discard(sub_hash)
                if self._pending_remote_slices.pop(sub_hash, None) is None:
                    local.append(sub_hash)
        if local:
            self._store.release(local)

    def on_store_job_cancelled(self, keys: list[OffloadKey]) -> None:
        """A fence-pending (never admitted) store job was cancelled."""
        self._inflight_store_keys.difference_update(keys)
        self._trace(keys, "cancelled")
        if self._stats is not None:
            self._stats["store_jobs_cancelled"] += 1
            self._stats["store_keys_cancelled"] += len(keys)

    def is_job_launched(self, job_id: int) -> bool:
        """Whether a job has been admitted+launched and is not yet terminal."""
        return job_id in self._admissions or job_id in self._store_jobs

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
            if success and self._erased_keys:
                slru = self._slru
                if (
                    slru is not None
                    and self._exclusive_mode in ("evict", "lazy_evict")
                    and admission.saved_sub_hashes
                ):
                    # Under exclusive evict, a loaded key is removed from host
                    # DRAM (recorded in `_erased_keys`) so SLRU never promotes
                    # it on load. Once HBM spills that proven reused key back to
                    # DRAM and the store completes, promote it in place in
                    # reverse logical prefix order so prefix head #0 stays
                    # newest in `protected` without disturbing physical LRU.
                    # Paced stores defer promotion until all pieces fold so
                    # multi-piece jobs keep global prefix order across pieces.
                    saved_set = set(admission.saved_sub_hashes)
                    erased_keys = self._erased_keys
                    parent_id = self._piece_parent.get(admission.job_id)
                    parent_job = (
                        self._store_jobs.get(parent_id)
                        if parent_id is not None
                        else None
                    )
                    if parent_job is not None:
                        for key in admission.keys:
                            if key in erased_keys and any(
                                h in saved_set for h in self._sub_hashes(key)
                            ):
                                parent_job.erased_saved.add(key)
                    else:
                        promo_keys = admission.logical_keys or admission.keys
                        with self._eviction_lock:
                            for key in reversed(promo_keys):
                                if key in erased_keys and any(
                                    h in saved_set for h in self._sub_hashes(key)
                                ):
                                    slru.promote_if_present(key)
                for key in admission.keys:
                    self._erased_keys.pop(key, None)
            self._trace(admission.keys, "stored" if success else "store_failed")
            if success:
                self._stored_key_count += len(admission.keys)
                if (
                    self._tail_first_store_order
                    and admission.saved_sub_hashes
                    and admission.job_id not in self._piece_parent
                ):
                    order_keys = admission.logical_keys or admission.keys
                    if len(order_keys) > 1:
                        self._refresh_tail_first_keys(order_keys)
            else:
                slru = self._slru
                if slru is not None and admission.saved_sub_hashes:
                    saved_set = set(admission.saved_sub_hashes)
                    with self._eviction_lock:
                        for key in admission.keys:
                            if any(h in saved_set for h in self._sub_hashes(key)):
                                slru.on_evict(key)
            if self._stats is not None:
                self._stats["store_jobs_ok" if success else "store_jobs_failed"] += 1
            self._finished.append(
                FinishedJob(
                    job_id=admission.job_id, op=AdmissionOp.STORE, success=success
                )
            )
        else:
            if success and self._exclusive_mode != "off":
                self._queue_exclusive_loaded(admission)
            elif not success and admission.req_id is not None:
                self.drop_pending_exclusive(admission.req_id)
            if admission.failed:
                self._mark_unloadable(admission)
            slru = self._slru
            if success and slru is not None and self._exclusive_mode == "off":
                local_keys = [
                    key
                    for key in admission.keys
                    if all(
                        h not in admission.remote_sub_hashes
                        for h in self._sub_hashes(key)
                    )
                ]
                if local_keys:
                    with self._eviction_lock:
                        for key in reversed(local_keys):
                            slru.record_hit(key)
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

    def _mark_unloadable(self, admission: Admission) -> None:
        """Stop offering this load's failed keys to the request that owns it.

        Starts from the keys with a failed sub-hash (see `_record_unloadable`
        for what else is recorded). A poisoned-only admission is not marked;
        its source was fine, its destination was reclaimed.
        """
        failed = set(admission.failed_sub_hashes)
        failed_keys = {
            key
            for key in admission.keys
            if any(sub_hash in failed for sub_hash in self._sub_hashes(key))
        }
        if not failed_keys:
            return
        num_unloadable = self._record_unloadable(
            admission.req_id, admission.keys, failed_keys
        )
        if not num_unloadable:
            return
        logger.warning(
            "TPURaidenOffloadingConnector: load job %d failed; request %s is not "
            "offered %d of its %d keys again and recomputes them",
            admission.job_id,
            admission.req_id,
            num_unloadable,
            len(admission.keys),
        )

    def _record_unloadable(
        self,
        req_id: str | None,
        keys: list[OffloadKey],
        failed_keys: set[OffloadKey],
    ) -> int:
        """Record a failed load's keys as unloadable for `req_id`.

        `keys` is the load as the offloading scheduler built it: each KV cache
        group's chunks in order. A group with a failed key is recorded from
        that key to the end of the group. The keys before it stay loadable, so
        on the retry step the request reloads that prefix (the scheduler frees
        the blocks this load landed) and recomputes from the failure. The keys
        after it are recorded too: a sliding-window group's load can start one
        chunk before the window its lookup checked, and recording only that
        chunk would leave the checked window a hit, offering the same load
        again. Groups without a failed key, and other requests, keep hitting.

        Nothing is recorded once the request finished: no on_request_finished
        would come to clear it. Returns the number of keys recorded.
        """
        if req_id is None or req_id not in self._live_req_ids:
            return 0
        failed_groups: set[int] = set()
        unloadable: list[OffloadKey] = []
        for key in keys:
            group_idx = get_offload_group_idx(key)
            if key in failed_keys:
                failed_groups.add(group_idx)
            if group_idx in failed_groups:
                unloadable.append(key)
        if unloadable:
            self._unloadable.setdefault(req_id, set()).update(unloadable)
            if self._remote_ttl_cache:
                self._remote_ttl_invalidate(self._expand_keys(unloadable))
        return len(unloadable)

    def _clear_inflight_load_tracking(
        self, done: list[bytes], failed: list[bytes]
    ) -> None:
        if self._inflight_loads:
            self._inflight_loads.difference_update(done)
            self._inflight_loads.difference_update(failed)
        if self._inflight_run_starts:
            self._inflight_run_starts.difference_update(done)
            self._inflight_run_starts.difference_update(failed)
        if self._inflight_remote_loads:
            self._inflight_remote_loads.difference_update(done)
            self._inflight_remote_loads.difference_update(failed)
            if not self._inflight_remote_loads and self._remote_busy_since is not None:
                self._remote_busy_s += max(
                    0.0, time.monotonic() - self._remote_busy_since
                )
                self._remote_busy_since = None
                if self._l3_stats is None:
                    self._l3_stats = collections.Counter()
                self._l3_stats["read_remote_busy_ms"] = round(
                    self._remote_busy_s * 1000.0
                )
        if self._inflight_remote_chunks:
            remaining_chunks: list[set[bytes]] = []
            for chunk in self._inflight_remote_chunks:
                chunk.difference_update(done)
                chunk.difference_update(failed)
                if chunk:
                    remaining_chunks.append(chunk)
            self._inflight_remote_chunks = remaining_chunks

    def _poll_once(self) -> None:
        has_spills = bool(self._spill_inflight_hashes)
        if not self._admissions and not has_spills:
            return
        has_stores = has_spills or any(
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
        load_poll_done: set[bytes] = set()
        if has_stores:
            # Save polls carry two extra lists that annotate why a REMOTE save
            # failed; a hash in either is already in `failed`, and both are
            # empty for local saves.
            done, failed, _pending, existing, unregistered = (
                self._store.poll_save_status()
            )
            if has_spills and self._spill_inflight_hashes:
                spill_set = self._spill_inflight_hashes
                local_done = [h for h in done if h not in spill_set]
                local_failed = [h for h in failed if h not in spill_set]
                self._handle_spill_poll(done, failed, existing, unregistered)
                results.append((local_done, local_failed))
            else:
                results.append((done, failed))
        if has_loads:
            done, failed, _pending = self._store.poll_load_status()
            load_poll_done.update(done)
            self._clear_inflight_load_tracking(done, failed)
            results.append((done, failed))
        if has_remote:
            done, failed, _pending = self._store.poll_remote_read_status()
            # C++ Raiden's PollRemoteReadStatus() delegates to PollLoadStatus()
            # and drains the shared load tracker, so local paced loads landing
            # between the two calls surface here and must release their slots.
            self._clear_inflight_load_tracking(done, failed)
            results.append((done, failed))
        # Keyed by job_id: a mixed batch whose last hashes resolve in the
        # same poll (some done, some failed) must finalize exactly once.
        newly_terminal: dict[int, Admission] = {}
        for done, failed in results:
            for sub_hash in failed:
                admission = self._hash_to_admission.get(sub_hash)
                if admission is None:
                    continue
                if sub_hash in admission.remote_sub_hashes:
                    self._l3_count("read_remote_failed_sub", 1)
                    if self._remote_ttl_cache:
                        self._remote_ttl_invalidate((sub_hash,))
                admission.failed = True
                admission.failed_sub_hashes.append(sub_hash)
                admission.pending.discard(sub_hash)
                if not admission.pending:
                    newly_terminal[admission.job_id] = admission
            for sub_hash in done:
                admission = self._hash_to_admission.get(sub_hash)
                if admission is None:
                    continue
                if sub_hash in admission.remote_sub_hashes:
                    self._l3_count("read_remote_done_sub", 1)
                    self._l3_count(
                        "read_remote_done_via_load_poll"
                        if sub_hash in load_poll_done
                        else "read_remote_done_via_remote_poll",
                        1,
                    )
                else:
                    # A save or a local load that landed spends the pin the
                    # job was holding for that sub-hash.
                    admission.consumed_sub_hashes.add(sub_hash)
                admission.pending.discard(sub_hash)
                if not admission.pending:
                    newly_terminal[admission.job_id] = admission
        self._maybe_log_l3()
        for admission in newly_terminal.values():
            if self._maybe_retry_save(admission):
                continue
            self._finalize(admission)

    @staticmethod
    def _queued_remaining_hashes(item: _QueuedLoad) -> list[bytes]:
        remaining = [h for batch in item.remote_batches for h in batch.hashes]
        remaining.extend(item.hashes)
        return remaining

    def _launch_queued_loads(self) -> None:
        """Launch queued local and remote loads while fewer than
        `_max_inflight_loads` sub-blocks are in flight, splitting a load at
        the bound.

        A host->HBM copy shares the device's host-transfer path with the
        step's own input uploads, which wait behind everything issued before
        them, so one large load stalls every running request for its whole
        duration. Bounding what is in flight bounds that wait; a load larger
        than the bound lands over several scheduler steps.
        """
        runs_bound = self._max_inflight_load_runs > 0
        if self._max_inflight_remote_load_chunks > 0:
            self._launch_queued_loads_split(runs_bound)
            if runs_bound:
                self._load_stats.maybe_log()
            return
        while self._queued_loads:
            room = self._max_inflight_loads - len(self._inflight_loads)
            if room <= 0:
                self._load_stats.capped += runs_bound
                break
            head = self._queued_loads[0]
            if head.remote_batches:
                batch = head.remote_batches[0]
                take = min(room, len(batch.hashes))
                r_hashes = batch.hashes[:take]
                r_slices = batch.slices[:take]
                r_dev_ids = batch.device_ids[:take]
                batch.hashes = batch.hashes[take:]
                batch.slices = batch.slices[take:]
                batch.device_ids = batch.device_ids[take:]
                if not batch.hashes:
                    head.remote_batches.popleft()
                if not head.remote_batches and not head.hashes:
                    self._queued_loads.popleft()
                if self._store.read_remote(r_hashes, r_slices, r_dev_ids):
                    self._inflight_loads.update(r_hashes)
                    self._l3_count("read_remote_calls", 1)
                    self._l3_count("read_remote_sub", len(r_hashes))
                    continue
                self._l3_count("read_remote_launch_failed", 1)
                unlaunched = r_hashes + self._queued_remaining_hashes(head)
                logger.error(
                    "TPURaidenOffloadingConnector: load job %d: read_remote() "
                    "launch failed for %d sub-blocks",
                    head.admission.job_id,
                    len(unlaunched),
                )
                if self._queued_loads and self._queued_loads[0] is head:
                    self._queued_loads.popleft()
                self._fail_unlaunched_load(head.admission, unlaunched)
                continue
            if not head.hashes:
                self._queued_loads.popleft()
                continue
            take = min(room, len(head.hashes))
            starts: list[bool] = []
            if runs_bound and head.run_starts:
                # VLLM_TPU_OFFLOAD_MAX_INFLIGHT_LOAD_RUNS: also bound the copies.
                runs_room = self._max_inflight_load_runs - len(
                    self._inflight_run_starts
                )
                if runs_room <= 0:
                    self._load_stats.capped += 1
                    break
                take = _prefix_within_runs(head.run_starts, take, runs_room)
                # A piece's first pair begins a copy wherever the cut falls.
                starts = [True, *head.run_starts[1:take]]
                head.run_starts = head.run_starts[take:]
            hashes, device_ids = head.hashes[:take], head.device_ids[:take]
            head.hashes, head.device_ids = head.hashes[take:], head.device_ids[take:]
            if not head.hashes:
                self._queued_loads.popleft()
            if self._store.load(hashes, device_ids):
                self._inflight_loads.update(hashes)
                if starts:
                    self._inflight_run_starts.update(
                        h for h, start in zip(hashes, starts, strict=True) if start
                    )
                    self._load_stats.add(len(hashes), sum(starts))
                continue
            unlaunched = hashes + head.hashes
            logger.error(
                "TPURaidenOffloadingConnector: load job %d: load() launch failed "
                "for %d sub-blocks",
                head.admission.job_id,
                len(unlaunched),
            )
            if self._queued_loads and self._queued_loads[0] is head:
                self._queued_loads.popleft()
            self._fail_unlaunched_load(head.admission, unlaunched)
        if runs_bound:
            self._load_stats.maybe_log()

    def _launch_queued_loads_split(self, runs_bound: bool) -> None:
        """Launch remote and local loads against independent budgets.

        Remote reads run H2H across the network before H2D, so keeping a
        separate chunked remote budget lets consecutive remote chunks overlap
        H2H with H2D and prevents remote reads from stalling local host->HBM
        loads (and vice versa). Slots are always released by hash membership
        in `_clear_inflight_load_tracking`, never by which poll API surfaced
        the completion.
        """
        chunk_limit = self._remote_load_chunk_sub_blocks or self._max_inflight_loads

        # Pass 1: fill the separate remote chunk budget in FIFO order.
        while len(self._inflight_remote_chunks) < self._max_inflight_remote_load_chunks:
            item = next((q for q in self._queued_loads if q.remote_batches), None)
            if item is None:
                break
            batch = item.remote_batches[0]
            take = min(chunk_limit, len(batch.hashes))
            r_hashes = batch.hashes[:take]
            r_slices = batch.slices[:take]
            r_dev_ids = batch.device_ids[:take]
            batch.hashes = batch.hashes[take:]
            batch.slices = batch.slices[take:]
            batch.device_ids = batch.device_ids[take:]
            if not batch.hashes:
                item.remote_batches.popleft()
            if not item.remote_batches and not item.hashes:
                self._queued_loads.remove(item)
            if self._store.read_remote(r_hashes, r_slices, r_dev_ids):
                if not self._inflight_remote_loads:
                    self._remote_busy_since = time.monotonic()
                self._inflight_remote_chunks.append(set(r_hashes))
                self._inflight_remote_loads.update(r_hashes)
                self._l3_count("read_remote_calls", 1)
                self._l3_count("read_remote_sub", len(r_hashes))
                continue
            self._l3_count("read_remote_launch_failed", 1)
            unlaunched = r_hashes + self._queued_remaining_hashes(item)
            logger.error(
                "TPURaidenOffloadingConnector: load job %d: read_remote() "
                "launch failed for %d sub-blocks",
                item.admission.job_id,
                len(unlaunched),
            )
            if item in self._queued_loads:
                self._queued_loads.remove(item)
            self._fail_unlaunched_load(item.admission, unlaunched)

        # Pass 2: fill the local host->HBM budget independently in FIFO order.
        while self._queued_loads:
            item = next((q for q in self._queued_loads if q.hashes), None)
            if item is None:
                break
            if self._max_inflight_loads > 0:
                room = self._max_inflight_loads - len(self._inflight_loads)
                if room <= 0:
                    self._load_stats.capped += runs_bound
                    break
                take = min(room, len(item.hashes))
            else:
                take = len(item.hashes)
            starts: list[bool] = []
            if runs_bound and item.run_starts:
                runs_room = self._max_inflight_load_runs - len(
                    self._inflight_run_starts
                )
                if runs_room <= 0:
                    self._load_stats.capped += 1
                    break
                take = _prefix_within_runs(item.run_starts, take, runs_room)
                starts = [True, *item.run_starts[1:take]]
                item.run_starts = item.run_starts[take:]
            hashes, device_ids = item.hashes[:take], item.device_ids[:take]
            item.hashes, item.device_ids = item.hashes[take:], item.device_ids[take:]
            if not item.remote_batches and not item.hashes:
                self._queued_loads.remove(item)
            if self._store.load(hashes, device_ids):
                if self._max_inflight_loads > 0:
                    self._inflight_loads.update(hashes)
                if starts:
                    self._inflight_run_starts.update(
                        h for h, start in zip(hashes, starts, strict=True) if start
                    )
                    self._load_stats.add(len(hashes), sum(starts))
                continue
            unlaunched = hashes + self._queued_remaining_hashes(item)
            logger.error(
                "TPURaidenOffloadingConnector: load job %d: load() launch failed "
                "for %d sub-blocks",
                item.admission.job_id,
                len(unlaunched),
            )
            if item in self._queued_loads:
                self._queued_loads.remove(item)
            self._fail_unlaunched_load(item.admission, unlaunched)

    def _fail_unlaunched_load(self, admission: Admission, hashes: list[bytes]) -> None:
        admission.failed = True
        admission.failed_sub_hashes.extend(hashes)
        admission.pending.difference_update(hashes)
        if not admission.pending:
            self._finalize(admission)

    def _cancel_queued_loads(self, job_ids: set[int]) -> None:
        """Fail the unlaunched pieces of the loads among `job_ids`: their
        destination blocks are being reclaimed."""
        for item in [q for q in self._queued_loads if q.admission.job_id in job_ids]:
            self._queued_loads.remove(item)
            self._fail_unlaunched_load(
                item.admission, self._queued_remaining_hashes(item)
            )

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
        self._drain_remote_touch_inbox()
        self._poll_once()
        if self._spill_to_peer:
            self._maybe_spill_victims_to_peer()
        self._launch_queued_loads()
        self._launch_queued_stores()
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
        # Suppress retries for draining jobs: source blocks are being reclaimed,
        # so subsequent reads would transfer invalid/overwritten data.
        self._cancel_queued_loads(set(job_ids))
        waits = set(job_ids) | self._cancel_queued_store_pieces(set(job_ids))
        for job_id in waits:
            admission = self._admissions.get(job_id)
            if admission is not None:
                admission.retries_left = 0
        deadline = time.perf_counter() + _DRAIN_TIMEOUT_S
        drained: list[FinishedJob] = []
        while True:
            self._poll_once()
            self._launch_queued_loads()
            self._launch_queued_stores()
            drained.extend(f for f in self._finished if f.job_id in job_ids)
            self._finished = [f for f in self._finished if f.job_id not in job_ids]
            live = [
                job_id
                for job_id in waits
                if job_id in self._admissions and not self._admissions[job_id].poisoned
            ]
            if not live:
                return drained
            if time.perf_counter() >= deadline:
                for job_id in live:
                    self._admissions[job_id].poisoned = True
                self._cancel_queued_loads(set(live))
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
    offloaded_group_ids: tuple[int, ...] | None = None,
    skip_draft_kv: bool = False,
    staged_rows: bool = False,
    hash_block_size: int | None = None,
) -> bytes:
    """Derive a deterministic compatibility namespace prefixed to every store and
    registry key.

    Ensures cache keys never collide across incompatible engine deployments by
    hashing all configuration parameters that alter binary KV cache layout:
    - Model identity: model name, revision, quantization.
    - KV cache geometry: KV data type, kernel block size, per-block tensor shape,
      device block size, cache group/tensor counts, and which groups are
      offloaded when that is not all of them.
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
    if offloaded_group_ids is not None and offloaded_group_ids != tuple(
        range(num_kv_cache_groups)
    ):
        # vLLM offloads only the prefix-cacheable groups; an engine that skips
        # a group never stores its keys, so a peer expecting them would miss
        # on every block.
        material_fields += ("tpu-raiden-offload-ns3-groups", offloaded_group_ids)
    if skip_draft_kv:
        # Host blocks without the drafter's arrays are a different layout.
        material_fields += ("tpu-raiden-offload-ns4-skip-draft-kv",)
    if staged_rows:
        # Staged multi-shape offload (`raiden_staging`): a host block is one
        # row of every page back to back, not one slot per array.
        material_fields += ("tpu-raiden-offload-ns7-staged-bytes",)
        if envs.TPU_RAIDEN_STAGING_DMA:
            # DMA-packed rows hold the pages' physical bytes in another order.
            material_fields += ("tpu-raiden-offload-ns6-staged-dma",)
            if envs.TPU_RAIDEN_STAGING_WIDE_PAGE_DMA:
                material_fields += ("tpu-raiden-offload-ns6-wide-dma",)
            if envs.TPU_RAIDEN_STAGING_CONTIGUOUS_LEFTOVER_DMA:
                material_fields += ("tpu-raiden-offload-ns6-contig-leftover-dma",)
    if hash_block_size is not None:
        # Fine-grained DCP request hashing chains per `hash_block_size` tokens
        # rather than per logical block, producing distinct chunk hashes.
        material_fields += ("tpu-raiden-offload-ns8-hash-unit", hash_block_size)
    material = repr(material_fields)
    return hashlib.sha256(material.encode()).digest()[:16]


def is_multi_shapes_geometry(per_block_shape: object) -> bool:
    """True when `resolve_kernel_geometry` resolved a multi-shape KV layout.

    A multi-shape layout answers with the *set* of its per-block shapes
    rather than one shape.
    """
    return isinstance(per_block_shape, (set, frozenset))


def multi_shapes_leaf_block_shape(leaf: KVCacheSpec) -> tuple[int, ...] | None:
    """Per-block shape one leaf spec adds to a multi-shape KV layout.

    - MLA cache: ``(num_states, num_kv_heads, head_size)``, one row per token.
    - Any other full-attention cache (a speculative drafter's K/V layers):
      ``(block_size, 2, num_kv_heads, head_size)``. The TPU attention backends
      allocate K and V fused in one array whose leading dimension is the
      block, so the leaf is still one array registered as whole pages; its
      padded page size is `leaf.page_size_bytes`.
    - Sliding-window MLA caches (DSv4) add no shape: they ride on the MLA
      anchor block.

    Raises AssertionError for a leaf the per-array path cannot register.
    """
    from vllm.v1.kv_cache_interface import MLAAttentionSpec, SlidingWindowMLASpec

    if isinstance(leaf, SlidingWindowMLASpec):
        return None
    if isinstance(leaf, MLAAttentionSpec):
        return (leaf.num_states, leaf.num_kv_heads, leaf.head_size)
    assert isinstance(leaf, FullAttentionSpec), (
        "TPURaidenOffloadingConnector: a multi-shape KV layout supports "
        "MLA-family and full-attention layers only; got "
        f"{type(leaf).__name__} (a sliding-window layer needs "
        "--disable-hybrid-kv-cache-manager to share the full-attention group)"
    )
    assert leaf.head_size_v == leaf.head_size, (
        "TPURaidenOffloadingConnector: a full-attention leaf in a multi-shape "
        f"KV layout needs equal K/V widths; got head_size={leaf.head_size}, "
        f"head_size_v={leaf.head_size_v}"
    )
    return (leaf.block_size, 2, leaf.num_kv_heads, leaf.head_size)


def _resolve_multi_shapes_kv_geometry(
    kv_cache_config: KVCacheConfig,
) -> tuple[int, set[tuple[int, ...]], set[object], int]:
    leaves = [
        leaf
        for group in kv_cache_config.kv_cache_groups
        for leaf in iter_leaf_kv_cache_specs(group.kv_cache_spec)
    ]
    # One entry per full-attention cache (MLA or K/V); validates every leaf.
    per_block_shapes: set[tuple[int, ...]] = set()
    kv_dtypes: set[object] = set()
    for leaf in leaves:
        shape = multi_shapes_leaf_block_shape(leaf)
        if shape is not None:
            per_block_shapes.add(shape)
            kv_dtypes.add(leaf.dtype)

    # Full-attention leaves (MLA ones included) anchor the block size; the
    # scheduler sees one of them per group, the workers all of them.
    anchors = [leaf for leaf in leaves if isinstance(leaf, FullAttentionSpec)]
    assert anchors, (
        "TPURaidenOffloadingConnector: a multi-shape KV layout has no "
        "full-attention layer"
    )
    anchor_block_sizes = sorted({leaf.block_size for leaf in anchors})
    assert len(anchor_block_sizes) == 1, (
        "TPURaidenOffloadingConnector: full-attention layers of a multi-shape "
        f"KV layout disagree on block size: {anchor_block_sizes}"
    )
    block_size = anchor_block_sizes[0]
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


def is_host_pinning_failure(exc: BaseException) -> bool:
    """Whether a Raiden KVCacheManager construction failed to pin (DMA-map)
    its host pool, as opposed to a controller hiccup worth retrying.

    Raiden reports it as a RuntimeError naming the host allocator or the
    DmaMap call; there is no exception type for it.
    """
    message = str(exc)
    return isinstance(exc, RuntimeError) and (
        "Host allocator failed" in message or "DmaMap failed" in message
    )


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
        # Kernel blocks this rank pins, or (cpu_bytes_to_use "auto") a
        # callable returning them once the scheduler has published the size
        # (None before).
        host_blocks_to_allocate: int | Callable[[], int | None],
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
        host_blocks_to_allocate: int | Callable[[], int | None],
        controller_address: str,
        rank: int,
    ) -> None:
        # Hold strong references to ensure PyTorch tensors remain allocated
        # while Raiden C++ retains raw pointers to their underlying storage.
        self._device_tensors = [[t] for t in device_tensors]
        self._host_blocks_resolver = None
        if callable(host_blocks_to_allocate):
            self._host_blocks_resolver = host_blocks_to_allocate
            self._host_blocks_to_allocate = 0
        else:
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
            with socket.create_connection((host, int(port)), timeout=1.0) as sock:
                # Guard against TCP simultaneous-open loopback self-connect:
                # if the target port lies inside the kernel's ephemeral range
                # and no server is listening yet, the kernel can assign the
                # destination port as the probe socket's own source port and
                # connect the socket to itself.
                return sock.getsockname() != sock.getpeername()
        except OSError:
            return False

    # cpu_bytes_to_use "auto": how long a worker waits, once the controller
    # answers, for the scheduler's size before giving up (the scheduler
    # publishes it before the controller binds, so this only trips when the
    # two disagree on the file, e.g. different hosts).
    _POOL_SIZE_WAIT_S = 60.0
    # Class defaults cover instances built without __init__ (tests).
    _host_blocks_resolver: Callable[[], int | None] | None = None
    _pool_wait_started: float | None = None

    def _resolve_host_blocks(self) -> bool | None:
        """True when the host block count is known; False to wait; None to
        give up (logged)."""
        if self._host_blocks_resolver is None:
            return True
        try:
            blocks = self._host_blocks_resolver()
        except Exception:
            logger.exception(
                "TPURaidenOffloadingConnector: rank %d: cannot read the host "
                'pool size for cpu_bytes_to_use "auto"; not registering',
                self._rank,
            )
            return None
        if blocks is None:
            now = time.monotonic()
            if self._pool_wait_started is None:
                self._pool_wait_started = now
            elif now - self._pool_wait_started > self._POOL_SIZE_WAIT_S:
                logger.error(
                    "TPURaidenOffloadingConnector: rank %d: the offload "
                    "controller answers but no host pool size was published "
                    'for cpu_bytes_to_use "auto" within %.0f s; not '
                    "registering (the scheduler's barrier fails startup)",
                    self._rank,
                    self._POOL_SIZE_WAIT_S,
                )
                return None
            return False
        self._host_blocks_to_allocate = blocks
        self._host_blocks_resolver = None
        logger.info(
            "TPURaidenOffloadingConnector: rank %d: host pool auto: %d kernel "
            "blocks from the scheduler",
            self._rank,
            blocks,
        )
        return True

    def _register_loop(self) -> None:
        """Background registration: wait for the controller server to come up
        (it is created scheduler-side after this worker), then register.

        Retries with backoff until it succeeds or shutdown() stops it, except
        after a host pinning failure (`is_host_pinning_failure`), which a
        retry turns into a segfault. The verdict lives scheduler-side:
        KVCacheStore construction blocks until every rank has registered and
        fails engine startup on timeout, so this loop never escalates.
        """
        delay = 0.5
        next_note = time.monotonic() + 30.0
        self._pool_wait_started = None
        while not self._stop_registration.is_set():
            if self._controller_reachable():
                resolved = self._resolve_host_blocks()
                if resolved is None:
                    return
                if not resolved:
                    self._stop_registration.wait(0.5)
                    continue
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
                except Exception as exc:
                    if is_host_pinning_failure(exc):
                        # Raiden could not pin the host pool. Constructing
                        # another KVCacheManager in this process after that
                        # segfaults the worker (and can fault the TPU), which
                        # hides this error, so stop here; the scheduler's
                        # construction barrier then fails engine startup.
                        logger.error(
                            "TPURaidenOffloadingConnector: rank %d cannot pin "
                            "its host KV pool (%d host kernel blocks): %s. "
                            "Raiden pins and DMA-maps its host buffers; the "
                            "recipes where it works run the server container "
                            "privileged with IPC_LOCK. Check the container's "
                            "securityContext. Not retrying.",
                            self._rank,
                            self._host_blocks_to_allocate,
                            exc,
                        )
                        return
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
    def engine_rank(self) -> int:
        """This rank's index among its engine's workers, in [0, world_size).

        vLLM lays an engine's ranks out PP x PCP x TP, so that is the group
        coordinates in the same order. The store registers the worker under
        it (node_id) and pairs P2P transfers on it -- this replica's worker k
        reads from the peer's worker k -- so it must name the same KV shard
        on every replica. The world rank does not: under data parallelism
        with expert parallelism the torch.distributed world spans every
        replica, making it `dp_rank * world_size + k`.
        """
        return (
            self.pp_rank * (self.pcp_size * self.tp_size)
            + self.pcp_rank * self.tp_size
            + self.tp_rank
        )

    @property
    def storage_rank(self) -> int:
        """Which of a block's shard files this rank writes: its engine rank."""
        return self.engine_rank

    @property
    def storage_size(self) -> int:
        """How many shard files a block has."""
        return self.pp_size * self.pcp_size * self.tp_size


def worker_storage_rank_coords() -> StorageRankCoords:
    """This worker's storage coordinates, read from its TP, PCP, and PP groups.

    Not from the world rank, which under data parallelism counts every
    replica's ranks; see `StorageRankCoords.engine_rank`.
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


def _engine_nnodes(parallel_config: Any) -> int:
    """Nodes one engine's workers span."""
    return max(int(parallel_config.nnodes_within_dp), 1)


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

        # cpu_bytes_to_use: bytes, or "auto" (sized from the host memory
        # left after warm-up, in get_manager; see host_pool_size).
        self.pool_size_config = host_pool_size.parse_pool_size_config(self.extra_config)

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
        # config.groups holds only the offloaded groups (vLLM leaves out groups
        # that are not prefix-cacheable), so pair them by group id.
        for group_config in config.groups:
            group = kv_cache_config.kv_cache_groups[group_config.group_id]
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
        # skip_draft_kv: keep the speculative drafter's K/V out of the host
        # store. Its layers are sliding-window, so after a host hit only its
        # last window is missing and the cost is draft acceptance on that
        # request; the target output is unaffected. Workers skip registering
        # those arrays (TPURaidenOffloadingConnector.register_kv_caches), so
        # the host bytes per block shrink by the same amount on every rank.
        #
        # draft_kv_swa_cap: lossless counterpart — target KV still fills the
        # main host store without draft layers, while a small dedicated host
        # sidecar retains draft KV for each request's active sliding-window
        # tail plus optional root prefix blocks.
        from vllm_torchtpu.offload.draft_swa import (
            compute_draft_sidecar_capacity,
            parse_draft_kv_swa_cap,
            parse_draft_kv_swa_root_blocks,
            parse_draft_kv_swa_sidecar_blocks,
            resolve_draft_swa_window,
        )

        self.skip_draft_kv = _parse_storage_flag(
            self.extra_config.get("skip_draft_kv"),
            default=False,
            what="kv_connector_extra_config.skip_draft_kv",
        )
        self.draft_kv_swa_cap = parse_draft_kv_swa_cap(self.extra_config)
        self.draft_kv_swa_root_blocks = parse_draft_kv_swa_root_blocks(
            self.extra_config
        )
        self._explicit_draft_sidecar_blocks = parse_draft_kv_swa_sidecar_blocks(
            self.extra_config
        )
        self.draft_sliding_window: int | None = None
        self.draft_bytes_per_block_all_ranks: int = 0
        self.draft_sidecar_capacity_blocks: int | None = None
        if self.skip_draft_kv and self.draft_kv_swa_cap:
            raise ValueError(
                "TPURaidenOffloadingConnector: skip_draft_kv and "
                "draft_kv_swa_cap are mutually exclusive"
            )
        if self.skip_draft_kv or self.draft_kv_swa_cap:
            flag_name = "draft_kv_swa_cap" if self.draft_kv_swa_cap else "skip_draft_kv"
            if vllm_config.speculative_config is None:
                raise ValueError(
                    f"TPURaidenOffloadingConnector: {flag_name} needs a "
                    "speculative drafter (--speculative-config)"
                )
            draft_bytes = all_ranks_draft_kv_bytes_per_block()
            if not draft_bytes or all_ranks_kv_bytes_per_block() is None:
                raise ValueError(
                    f"TPURaidenOffloadingConnector: {flag_name} found no "
                    "drafter K/V layers in a multi-shape KV group (needs "
                    "sliding-window drafter layers promoted to full attention "
                    "by --disable-hybrid-kv-cache-manager next to MLA caches)"
                )
            if self.draft_kv_swa_cap:
                if self.device_block_size_factor != 1:
                    raise ValueError(
                        "TPURaidenOffloadingConnector: draft_kv_swa_cap "
                        "requires device_block_size_factor == 1, got "
                        f"{self.device_block_size_factor}"
                    )
                if len(config.groups) != 1:
                    raise ValueError(
                        "TPURaidenOffloadingConnector: draft_kv_swa_cap "
                        "requires a single unified offloaded KV cache group, "
                        f"got {len(config.groups)}"
                    )
                draft_window = resolve_draft_swa_window(vllm_config, kv_cache_config)
                if draft_window is None:
                    raise ValueError(
                        "TPURaidenOffloadingConnector: draft_kv_swa_cap "
                        "requires all-sliding-window drafter layers with a "
                        "positive sliding_window"
                    )
                self.draft_sliding_window = draft_window
                self.draft_bytes_per_block_all_ranks = draft_bytes
                if self._explicit_draft_sidecar_blocks == 0:
                    # Publish 0 immediately (including under cpu_bytes_to_use="auto")
                    # so workers skip draft sidecar RAM/HBM buffer allocation during
                    # register_kv_caches() (fixed HBM staging reserve is retained
                    # for compile-key parity).
                    self.draft_sidecar_capacity_blocks = 0
            bytes_per_block_all_ranks -= draft_bytes
        assert bytes_per_block_all_ranks > 0
        # What one worker moves per sub-block of a load.
        self._sub_block_bytes = bytes_per_block_all_ranks // (
            self.world_size * self.device_block_size_factor
        )
        self.bytes_per_block_all_ranks = bytes_per_block_all_ranks
        self.logical_block_tokens = (
            config.groups[0].tokens_per_block if config.groups else device_block_size
        )
        # None until get_manager sizes an "auto" pool (scheduler); a worker
        # of an "auto" pool reads the scheduler's size when it registers.
        self.offload_logical_blocks_capacity: int | None = None
        self.kernel_physical_blocks_capacity: int | None = None
        pool_config = self.pool_size_config
        if pool_config.auto:
            nnodes = _engine_nnodes(vllm_config.parallel_config)
            if nnodes > 1:
                raise ValueError(
                    'TPURaidenOffloadingConnector: cpu_bytes_to_use "auto" '
                    "needs a single-host engine (the scheduler hands the size "
                    f"to its workers on the host); this engine spans {nnodes} "
                    "nodes. Give the size in bytes."
                )
        else:
            assert pool_config.fixed_bytes is not None
            if self.draft_kv_swa_cap:
                assert self.draft_sliding_window is not None
                target_blocks, sidecar_blocks = compute_draft_sidecar_capacity(
                    total_host_bytes=pool_config.fixed_bytes,
                    target_bytes_per_block=bytes_per_block_all_ranks,
                    draft_bytes_per_block=self.draft_bytes_per_block_all_ranks,
                    sliding_window=self.draft_sliding_window,
                    logical_block_tokens=self.logical_block_tokens,
                    explicit_blocks=self._explicit_draft_sidecar_blocks,
                )
                self._set_capacity(target_blocks)
                self.draft_sidecar_capacity_blocks = sidecar_blocks
            else:
                self._set_capacity(pool_config.fixed_bytes // bytes_per_block_all_ranks)
            if pool_config.fit_check is None:
                # The workers pin the whole host pool when they register,
                # which is after warmup -- when compile caches and worker
                # heaps are at their peak. A pool that does not fit gets the
                # container OOM-killed with no trace, so check it here (the
                # scheduler builds its spec right before waiting for those
                # registrations) and fail with the numbers instead. Per
                # engine: under DP another engine's pool may already be
                # pinned and counted in use, so counting it again could
                # refuse a pool that fits. host_pool_fit_check replaces this
                # cgroup-v2-only check with one that has fallbacks, run in
                # get_manager.
                assert self.offload_logical_blocks_capacity is not None
                total_pool_bytes = (
                    self.offload_logical_blocks_capacity * bytes_per_block_all_ranks
                    + (self.draft_sidecar_capacity_blocks or 0)
                    * self.draft_bytes_per_block_all_ranks
                )
                check_host_pool_fits_cgroup(total_pool_bytes)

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
        self.allow_remote_reads = _parse_storage_flag(
            self.extra_config.get("allow_remote_reads"),
            default=True,
            what="kv_connector_extra_config.allow_remote_reads",
        )
        self.dedup_remote_stores = _parse_storage_flag(
            self.extra_config.get("dedup_remote_stores"),
            default=False,
            what="kv_connector_extra_config.dedup_remote_stores",
        )
        self.tail_first_store_order = _parse_storage_flag(
            self.extra_config.get("tail_first_store_order"),
            default=False,
            what="kv_connector_extra_config.tail_first_store_order",
        )
        self.spill_to_peer = _parse_storage_flag(
            self.extra_config.get("spill_to_peer"),
            default=False,
            what="kv_connector_extra_config.spill_to_peer",
        )
        if self.spill_to_peer and not self.global_registry_address:
            raise ValueError(
                "TPURaidenOffloadingConnector: spill_to_peer requires "
                "global_registry_address to be configured"
            )
        self.spill_high_watermark = float(
            self.extra_config.get("spill_high_watermark", 0.90)
        )
        self.spill_batch_size = int(self.extra_config.get("spill_batch_size", 16))
        self.spill_max_inflight = int(self.extra_config.get("spill_max_inflight", 128))
        self.spill_demoted_only = _parse_storage_flag(
            self.extra_config.get("spill_demoted_only"),
            default=True,
            what="kv_connector_extra_config.spill_demoted_only",
        )
        self.spill_max_keys_per_s = float(
            self.extra_config.get("spill_max_keys_per_s", 0.0)
        )
        self.remote_lookup_ttl_ms = float(
            self.extra_config.get("remote_lookup_ttl_ms", 0.0)
        )

        # Block-major HBM staging for multi-shape KV (`raiden_staging`): each
        # block moves as one DMA of a staging row instead of one per array.
        self.staging_blocks = parse_staging_blocks(self.extra_config)
        self.load_stats_interval_s = parse_load_stats_interval(self.extra_config)
        # Staged only: rows reserved for loads, and eager load refill.
        self.load_rows = parse_load_rows(self.extra_config)
        validate_load_rows(self.load_rows, self.staging_blocks)
        self.eager_load_refill = parse_eager_load_refill(self.extra_config)
        if self.eager_load_refill and not self.staging_blocks:
            raise ValueError(f"eager_load_refill needs {STAGING_BLOCKS_KEY} > 0")
        if self.staging_blocks:
            if not is_multi_shapes_geometry(per_block_shape):
                raise ValueError(
                    f"TPURaidenOffloadingConnector: {STAGING_BLOCKS_KEY} is for "
                    "multi-shape KV caches; this layout registers one array "
                    "per block already (see VLLM_TPU_BLOCK_MAJOR_KV)"
                )
            assert self.block_major_contract is None
            assert self.device_block_size_factor == 1, self.device_block_size_factor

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
            offloaded_group_ids=tuple(group.group_id for group in config.groups),
            skip_draft_kv=self.skip_draft_kv or self.draft_kv_swa_cap,
            staged_rows=self.staging_blocks > 0,
            hash_block_size=(
                config.cache.tokens_per_hash
                if len(config.groups) == 1
                and config.cache.tokens_per_hash != self.logical_block_tokens
                else None
            ),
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
        self.dp_rank_local = int(dp_rank_local)
        self.dp_rank = vllm_config.parallel_config.data_parallel_index
        base_controller_port = int(
            self.extra_config.get("raiden_controller_port", _DEFAULT_CONTROLLER_PORT)
        )
        self.raiden_controller_port = dp_rank_local + base_controller_port
        if isinstance(self.raiden_controller_port, int):
            ephemeral_low, ephemeral_high = _get_ephemeral_port_range()
            if ephemeral_low <= self.raiden_controller_port <= ephemeral_high:
                logger.warning(
                    "TPURaidenOffloadingConnector: raiden_controller_port %d "
                    "(base=%d + dp_rank_local=%d) falls inside the host "
                    "ephemeral port range %d..%d (%s); a client socket on this "
                    "host may claim the port before KVCacheStore binds it. Set "
                    "'raiden_controller_port' in kv_connector_extra_config "
                    "outside ip_local_port_range (for example, < %d such as %d).",
                    self.raiden_controller_port,
                    base_controller_port,
                    dp_rank_local,
                    ephemeral_low,
                    ephemeral_high,
                    _IP_LOCAL_PORT_RANGE_PATH,
                    ephemeral_low,
                    _DEFAULT_CONTROLLER_PORT,
                )
        self.raiden_job_name = str(
            self.extra_config.get("raiden_job_name", f"vllm-offload-{config.engine_id}")
        )
        # Suffix by global DP rank to ensure distinct RaidenId and registry
        # entries across multi-node data parallel replicas.
        if self.dp_rank:
            self.raiden_job_name = f"{self.raiden_job_name}-dp{self.dp_rank}"

        self._manager: RaidenOffloadingManager | None = None
        self._worker: RaidenStoreOffloadingWorker | None = None

    def _set_capacity(self, offload_logical_blocks: int) -> None:
        self.offload_logical_blocks_capacity = int(offload_logical_blocks)
        assert self.offload_logical_blocks_capacity > 0, (
            "TPURaidenOffloadingConnector: cpu_bytes_to_use too small for even one "
            f"offloaded block ({self.bytes_per_block_all_ranks} bytes)"
        )
        self.kernel_physical_blocks_capacity = (
            self.offload_logical_blocks_capacity * self.device_block_size_factor
        )

    def _pool_file(self) -> str:
        return host_pool_size.pool_file_path(
            self.raiden_job_name, int(self.raiden_controller_port)
        )

    def _engines_on_host(self) -> int:
        return max(int(self.vllm_config.parallel_config.data_parallel_size_local), 1)

    def _size_host_pool(self) -> None:
        """Scheduler side, after warm-up and right before the controller
        binds its port: size an "auto" pool and publish it to the workers,
        or run host_pool_fit_check on a fixed one."""
        pool_config = self.pool_size_config
        if not pool_config.auto and pool_config.fit_check not in ("warn", "error"):
            # Default (and "off"): the size and checks of __init__ only.
            return
        memory = host_pool_size.read_host_memory(
            cgroup_dir=_CGROUP_DIR, limit_override=pool_config.limit_bytes
        )
        gib = float(host_pool_size.GIB)
        if not pool_config.auto:
            assert pool_config.fit_check is not None
            assert self.offload_logical_blocks_capacity is not None
            pool_bytes = (
                self.offload_logical_blocks_capacity * self.bytes_per_block_all_ranks
                + (self.draft_sidecar_capacity_blocks or 0)
                * self.draft_bytes_per_block_all_ranks
            )
            logger.info(
                "TPURaidenOffloadingConnector: host pool fit check (%s): "
                "%.1f GiB to pin; %s; headroom %.1f GiB",
                pool_config.fit_check,
                pool_bytes / gib,
                memory.describe() if memory else "host memory unreadable",
                pool_config.headroom_bytes / gib,
            )
            reason = host_pool_size.check_pool_fits(
                pool_bytes,
                memory,
                headroom_bytes=pool_config.headroom_bytes,
                mode=pool_config.fit_check,
            )
            if reason:
                logger.warning(reason)
            return
        if memory is None:
            raise ValueError(
                'TPURaidenOffloadingConnector: cpu_bytes_to_use "auto" found '
                "no readable host memory figures (no cgroup limit and no "
                "/proc/meminfo); give the size in bytes"
            )
        engines = self._engines_on_host()
        size = host_pool_size.auto_pool_bytes(
            memory,
            headroom_bytes=pool_config.headroom_bytes,
            max_bytes=pool_config.max_bytes,
            engines_on_host=engines,
        )
        if self.draft_kv_swa_cap:
            from vllm_torchtpu.offload.draft_swa import compute_draft_sidecar_capacity

            assert self.draft_sliding_window is not None
            blocks, sidecar_blocks = compute_draft_sidecar_capacity(
                total_host_bytes=size.pool_bytes,
                target_bytes_per_block=self.bytes_per_block_all_ranks,
                draft_bytes_per_block=self.draft_bytes_per_block_all_ranks,
                sliding_window=self.draft_sliding_window,
                logical_block_tokens=self.logical_block_tokens,
                explicit_blocks=self._explicit_draft_sidecar_blocks,
            )
            self.draft_sidecar_capacity_blocks = sidecar_blocks
        else:
            blocks = size.pool_bytes // self.bytes_per_block_all_ranks
            if blocks <= 0:
                raise ValueError(
                    'TPURaidenOffloadingConnector: cpu_bytes_to_use "auto" leaves '
                    f"no room for one block ({self.bytes_per_block_all_ranks} B): "
                    f"{memory.describe()}, headroom "
                    f"{pool_config.headroom_bytes / gib:.1f} GiB"
                )
        self._set_capacity(blocks)
        pool_bytes = (
            blocks * self.bytes_per_block_all_ranks
            + (self.draft_sidecar_capacity_blocks or 0)
            * self.draft_bytes_per_block_all_ranks
        )
        draft_desc = (
            f" + {self.draft_sidecar_capacity_blocks} draft sidecar blocks "
            f"x {self.draft_bytes_per_block_all_ranks} B"
            if self.draft_sidecar_capacity_blocks
            else ""
        )
        logger.info(
            "TPURaidenOffloadingConnector: host pool auto: %.1f GiB = %d blocks "
            "x %d B%s (%.2f GiB per worker x %d workers); from (%s - headroom "
            "%.1f GiB) / %d engine(s) on host%s",
            pool_bytes / gib,
            blocks,
            self.bytes_per_block_all_ranks,
            draft_desc,
            pool_bytes / self.world_size / gib,
            self.world_size,
            memory.describe(),
            pool_config.headroom_bytes / gib,
            engines,
            (
                f", capped at {host_pool_size.MAX_BYTES_KEY}="
                f"{pool_config.max_bytes / gib:.1f} GiB"
                if size.capped and pool_config.max_bytes
                else ""
            ),
        )
        # Written before KVCacheStore binds the controller port: a worker
        # reads it once the port answers, so it always finds this size.
        host_pool_size.write_pool_file(
            self._pool_file(),
            {
                "offload_blocks": self.offload_logical_blocks_capacity,
                "kernel_blocks": self.kernel_physical_blocks_capacity,
                "bytes_per_block_all_ranks": self.bytes_per_block_all_ranks,
                "world_size": self.world_size,
            },
        )

    def _read_host_blocks(self) -> int | None:
        """Worker side of an "auto" pool: the scheduler's kernel-block
        capacity, or None until it is published."""
        payload = host_pool_size.read_pool_file(
            self._pool_file(),
            not_before=host_pool_size.PROCESS_T0,
            world_size=self.world_size,
        )
        if payload is None:
            return None
        return int(payload["kernel_blocks"])

    def get_manager(self) -> OffloadingManager:
        if self._manager is None:
            self._size_host_pool()
            assert self.kernel_physical_blocks_capacity is not None
            assert self.offload_logical_blocks_capacity is not None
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
            from vllm_torchtpu.offload.slru import (
                normalize_evict_policy,
                validate_probation_frac,
            )

            evict_policy = normalize_evict_policy(
                envs.VLLM_TPU_OFFLOAD_TIER_EVICT_POLICY
            )
            slru_frac = (
                validate_probation_frac(envs.VLLM_TPU_OFFLOAD_TIER_SLRU_PROBATION_FRAC)
                if evict_policy == "slru"
                else None
            )
            base_touch_port = envs.VLLM_TPU_OFFLOAD_REMOTE_TOUCH_PORT
            remote_touch_peers = parse_peer_list(
                envs.VLLM_TPU_OFFLOAD_REMOTE_TOUCH_PEERS
            )
            dp_size = int(self.vllm_config.parallel_config.data_parallel_size)
            # vLLM resets data_parallel_size to 1 in every dense DP engine; only
            # the rank fields still show that the engine has siblings.
            multi_dp = dp_size > 1 or self.dp_rank > 0 or self.dp_rank_local > 0
            if base_touch_port > 0 and multi_dp and not remote_touch_peers:
                raise ValueError(
                    "TPURaidenOffloadingConnector: "
                    "VLLM_TPU_OFFLOAD_REMOTE_TOUCH_PORT auto-discovery "
                    f"supports DP=1 only (got data_parallel_size={dp_size}); "
                    "configure explicit VLLM_TPU_OFFLOAD_REMOTE_TOUCH_PEERS."
                )
            remote_touch_port = (
                base_touch_port + self.dp_rank_local if base_touch_port > 0 else 0
            )
            remote_touch_role = infer_touch_role(
                *parse_store_chunk_index_range(self.extra_config)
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
                allow_remote_reads=self.allow_remote_reads,
                dedup_remote_stores=self.dedup_remote_stores,
                key_namespace=self.key_namespace,
                secondary_backend_configs=secondary_backend_configs,
                dp_rank=self.dp_rank,
                max_inflight_load_sub_blocks=self._sub_blocks(
                    envs.VLLM_TPU_OFFLOAD_MAX_INFLIGHT_LOAD_MIB
                ),
                max_inflight_store_sub_blocks=self._sub_blocks(
                    envs.VLLM_TPU_OFFLOAD_MAX_INFLIGHT_STORE_MIB
                ),
                max_inflight_load_runs=envs.VLLM_TPU_OFFLOAD_MAX_INFLIGHT_LOAD_RUNS,
                max_inflight_remote_load_chunks=(
                    envs.VLLM_TPU_OFFLOAD_MAX_INFLIGHT_REMOTE_LOAD_CHUNKS
                ),
                remote_load_chunk_sub_blocks=(
                    envs.VLLM_TPU_OFFLOAD_REMOTE_LOAD_CHUNK_BLOCKS
                    * self.device_block_size_factor
                ),
                slru_probation_frac=slru_frac,
                tail_first_store_order=self.tail_first_store_order,
                spill_to_peer=self.spill_to_peer,
                spill_high_watermark=self.spill_high_watermark,
                spill_batch_size=self.spill_batch_size,
                spill_max_inflight=self.spill_max_inflight,
                spill_demoted_only=self.spill_demoted_only,
                spill_max_keys_per_s=self.spill_max_keys_per_s,
                remote_lookup_ttl_ms=self.remote_lookup_ttl_ms,
                remote_touch_port=remote_touch_port,
                remote_touch_peers=remote_touch_peers,
                remote_touch_role=remote_touch_role,
            )
        return self._manager

    def _sub_blocks(self, mib: int) -> int:
        """`mib` MiB of one worker's offloaded KV in sub-blocks (0 stays 0)."""
        if mib <= 0:
            return 0
        return max(1, (mib << 20) // max(self._sub_block_bytes, 1))

    def get_worker(self, kv_caches: CanonicalKVCaches) -> OffloadingWorker:
        if self._worker is None:
            # The worker's index within its engine, not its world rank: see
            # StorageRankCoords.engine_rank.
            coords = worker_storage_rank_coords()
            # The store expects node ids in [0, world_size) and, with a
            # storage tier, looks for a block's files under the shard count
            # from the config; a worker that disagreed would register out of
            # range or write where the store never looks.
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
            rank = coords.engine_rank
            # Direct workers to dial the controller on store_server_ip when configured
            # (bind-and-advertise), falling back to loopback (127.0.0.1) for local runs.
            controller_address = _host_port(
                self.store_server_ip or "127.0.0.1", self.raiden_controller_port
            )
            backend_configs: list[object] = []
            if self.storage_config is not None:
                from tpu_sync.api.torch.kv_cache_manager import _torch_impl

                backend_configs.append(
                    build_worker_storage_backend_config(
                        _torch_impl(), self.storage_config, coords
                    )
                )
                logger.info(
                    "TPURaidenOffloadingConnector: worker %d of %d writes its "
                    "storage shard (TP rank %d, PCP rank %d, PP rank %d) under %s",
                    rank,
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
                host_blocks_to_allocate=(
                    self.kernel_physical_blocks_capacity
                    if self.kernel_physical_blocks_capacity is not None
                    else self._read_host_blocks
                ),
                controller_address=controller_address,
                rank=rank,
                block_major_contract=self.block_major_contract,
                backend_configs=backend_configs,
            )
        return self._worker
