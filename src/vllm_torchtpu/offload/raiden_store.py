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

import contextlib
import enum
import hashlib
import itertools
import math
import os
import socket
import threading
import time
from collections import Counter, OrderedDict, defaultdict, deque
from collections.abc import Iterable, Iterator, Mapping, Sequence, Set
from dataclasses import dataclass, field, fields
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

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
    get_offload_group_idx,
)
from vllm.v1.kv_offload.config import OffloadingConfig
from vllm.v1.metrics.cache_hit_source import CacheHitSource

from vllm_torchtpu import envs
from vllm_torchtpu.block_major_pool import unified_block_major_enabled
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.offload.block_major_layout import (
    BlockMajorContract,
    resolve_block_major_contract,
)
from vllm_torchtpu.offload.metrics import SubBlockSourceCounts
from vllm_torchtpu.offload.raiden_staging import (
    STAGING_BLOCKS_KEY,
    parse_extra_config_int,
    parse_staging_blocks,
)

if TYPE_CHECKING:
    import torch

    from vllm_torchtpu.offload.tier_classes import (
        TierClass,
        TieredOffloadingManager,
        TierPlan,
    )

logger = init_logger(__name__)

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


@dataclass(frozen=True)
class HostStoreTuning:
    """Host-store tuning of the Raiden offload connector: optional
    `kv_connector_extra_config` keys of the same names, all off by default.

    - host_order_dma: `prepare_load` reports each sub-hash's host block, the
      scheduler hands a load's fresh device blocks to its keys in host-block
      order, the local load runs in host-block order (`_dma_order`) and stores
      run in device-block order, so runs consecutive on both sides move as
      one copy per KV array. The fresh blocks are aligned only when one KV
      cache group is offloaded; with more (attention plus Mamba, say) they
      keep allocation order (logged once) and only the copy order applies.
    - contiguous_alloc_scan_factor: the scheduler's block pool hands out fresh
      blocks as the longest runs of consecutive ids among the oldest
      min(factor x n, max(n, write-back window)) free blocks
      (`contiguous_alloc`); <= 1 leaves the pool alone.
    - max_inflight_load_mib: MiB of one worker's KV that local offload loads
      may have in flight at once (0: no bound); a larger load lands over
      several scheduler steps (`_launch_queued_loads`).
    - max_inflight_store_mib: MiB of one worker's KV that offload saves may
      have in flight at once (0: no bound); a store job runs as pieces
      (`_launch_queued_stores`).
    - max_inflight_load_runs: Raiden copies (runs of host- and
      HBM-consecutive sub-blocks) local loads may have in flight at once
      (0: no bound); applies only with max_inflight_load_mib on.
    - lru_refresh: host-LRU refresh of chains a request finds resident. The
      store skips a resident key without touching it, and a key served from
      HBM is never looked up on the host, so the head of a long-lived prefix
      ages out of the host LRU first and strands the rest of the chain behind
      a miss. 1 refreshes the resident keys a store skips (head released
      last, `touch`); 2 also refreshes a finished request's
      resident leading chain, as vLLM's CPU offload manager touches at finish.
    - touch_on_finish: the same refresh as lru_refresh 2, timed by the store
      policy: at the request's finish (write-through) or at its write-back
      flush.
    - flush_real_reuse: flush (cancel a fence-pending / drain a launched)
      offload store only for blocks the block pool really hands out fresh
      this step. vLLM's offload scheduler counts a new request's prefix-hit
      blocks as allocated too, so a prefix hit on a chain whose store is
      still parked would cancel that whole store.
    - staged_rescue (with staging_blocks): a flush of a staged store job
      cancels only the parts that lose data. A queued part none of whose
      blocks the pool hands out fresh this step stays queued; a queued part
      with such a block takes free rows and packs before the forward (only
      without free rows is it cancelled); a packed part is kept.
    - staged_rescue_split (with staged_rescue): rescue a flushed queued part
      block by block; only its reallocated blocks pack before the forward,
      the rest stays queued, and without enough free rows only the blocks
      that do not fit are cancelled.
    """

    host_order_dma: bool = False
    contiguous_alloc_scan_factor: int = 1
    max_inflight_load_mib: int = 0
    max_inflight_store_mib: int = 0
    max_inflight_load_runs: int = 0
    lru_refresh: int = 0
    touch_on_finish: bool = False
    flush_real_reuse: bool = False
    staged_rescue: bool = False
    staged_rescue_split: bool = False

    @classmethod
    def from_extra_config(cls, extra_config: Mapping[str, Any]) -> HostStoreTuning:
        values: dict[str, Any] = {}
        for f in fields(cls):
            what = f"kv_connector_extra_config.{f.name}"
            raw = extra_config.get(f.name)
            default = f.default
            if isinstance(default, bool):
                values[f.name] = _parse_storage_flag(raw, default=default, what=what)
            else:
                assert isinstance(default, int), f
                values[f.name] = parse_extra_config_int(raw, default=default, what=what)
        return cls(**values)

    def __post_init__(self) -> None:
        """An explicit value that cannot take effect raises, naming its key."""
        where = "TPURaidenOffloadingConnector: kv_connector_extra_config"
        for f in fields(self):
            value = getattr(self, f.name)
            if not isinstance(value, bool) and value < 0:
                raise ValueError(f"{where}.{f.name} must be >= 0, got {value}")
        if self.lru_refresh not in (0, 1, 2):
            raise ValueError(
                f"{where}.lru_refresh must be 0, 1 or 2, got {self.lru_refresh}"
            )
        if self.staged_rescue_split and not self.staged_rescue:
            raise ValueError(f"{where}.staged_rescue_split needs staged_rescue")
        if self.max_inflight_load_runs and not self.max_inflight_load_mib:
            raise ValueError(
                f"{where}.max_inflight_load_runs needs max_inflight_load_mib "
                "(it bounds only paced loads)"
            )


_IP_LOCAL_PORT_RANGE_PATH = "/proc/sys/net/ipv4/ip_local_port_range"
_DEFAULT_EPHEMERAL_PORT_RANGE = (32768, 60999)

# VLLM_TPU_OFFLOAD_TIER_DEMOTE_SUPERSEDED, per class store: keys demoted (and
# their sub-hashes), store inserts that checked for room, demoted keys evicted
# to make room, queue entries no longer held, and demoted keys an evict kept
# (pinned) and requeued.
DEMOTE_COUNTERS = (
    "demote_keys",
    "demoted_sub_hashes",
    "room_calls",
    "evicted",
    "stale",
    "requeued",
)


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


def refuse_ephemeral_ports(ports: Sequence[int]) -> None:
    """Fail startup when a controller port lies in the ephemeral range, where a
    listener bound to port 0 can hold it and take its workers' registrations."""
    lo, hi = _get_ephemeral_port_range()
    inside = [port for port in ports if lo <= port <= hi]
    if inside:
        raise ValueError(
            f"TPURaidenOffloadingConnector: controller ports {inside} fall in the "
            f"ephemeral range {lo}-{hi}, where a listener bound to port 0 can hold "
            "one and take its workers' registrations; set raiden_controller_port "
            f"below {lo}"
        )


# Host bytes behind one offloaded block, summed over every worker rank, as
# recorded from the per-worker KV cache configs before the offloading spec is
# built (see ``_patch_vllm_offload_all_ranks_kv_bytes``). None until recorded.
_all_ranks_kv_bytes_per_block: int | None = None

# The per-worker KV cache configs that sum went over, in worker order; the
# host tier's size classes read each worker's group-to-region plan from them.
_worker_kv_cache_configs: tuple[Any, ...] | None = None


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


def parse_skip_draft_kv(extra_config: Mapping[str, Any]) -> bool:
    """`kv_connector_extra_config["skip_draft_kv"]`, default false."""
    return _parse_storage_flag(
        extra_config.get("skip_draft_kv"),
        default=False,
        what="kv_connector_extra_config.skip_draft_kv",
    )


def record_all_ranks_kv_bytes_per_block(kv_cache_configs: Sequence[Any]) -> int:
    """Sum the per-worker bytes per block over all workers and remember it.

    Every process that builds the offloading spec (the engine core and each
    worker) sees the same list, so each computes the same host capacity.
    Under pipeline parallelism the stages hold different layers, and the sum
    over the per-worker configs is what one worker's figure times the world
    size cannot give.
    """
    global _all_ranks_kv_bytes_per_block, _worker_kv_cache_configs
    total = sum(_worker_kv_bytes_per_block(cfg) for cfg in kv_cache_configs)
    _all_ranks_kv_bytes_per_block = total
    _worker_kv_cache_configs = tuple(kv_cache_configs)
    return total


def all_ranks_kv_bytes_per_block() -> int | None:
    return _all_ranks_kv_bytes_per_block


def recorded_worker_kv_cache_configs() -> tuple[Any, ...] | None:
    return _worker_kv_cache_configs


# Per-layer KV cache specs of every worker, recorded from the per-worker KV
# cache configs with the bytes per block (see
# ``_patch_vllm_offload_all_ranks_kv_bytes``). The scheduler's own config keeps
# one spec per `UniformTypeKVCacheSpecs` group, so this is where it sees every
# layer. None until recorded.
_all_ranks_leaf_kv_cache_specs: tuple[Any, ...] | None = None


def record_all_ranks_leaf_kv_cache_specs(
    kv_cache_configs: Sequence[Any],
) -> tuple[Any, ...]:
    """Remember the per-layer specs behind every worker's KV cache groups.

    Called where `record_all_ranks_kv_bytes_per_block` is, from the same list,
    so the engine core and each worker record the same specs.
    """
    global _all_ranks_leaf_kv_cache_specs
    _all_ranks_leaf_kv_cache_specs = tuple(
        leaf
        for cfg in kv_cache_configs
        for group in cfg.kv_cache_groups
        for leaf in iter_leaf_kv_cache_specs(group.kv_cache_spec)
    )
    return _all_ranks_leaf_kv_cache_specs


def _require_all_ranks_leaf_kv_cache_specs() -> tuple[Any, ...]:
    """The recorded per-layer specs of all workers; RuntimeError if nothing
    was recorded. The engine core and every worker record before the
    offloading spec is built, and the scheduler's own config, which keeps
    one spec per group, cannot stand in for them."""
    leaves = _all_ranks_leaf_kv_cache_specs
    if leaves is None:
        raise RuntimeError(
            "TPURaidenOffloadingConnector: the per-layer KV cache specs of the "
            "workers were not recorded before the KV geometry was resolved, so "
            "the scheduler, whose KV cache config keeps one spec per group, "
            "cannot see every layer"
        )
    return leaves


def is_draft_kv_leaf(leaf: Any) -> bool:
    """A speculative drafter's sliding-window K/V leaf, which `skip_draft_kv`
    keeps off host: non-MLA attention whose spec has `is_draft` (the runner
    sets it on each drafter layer in `KVCacheManager.get_kv_cache_spec`) and
    a `sliding_window`. In the runner's per-layer specs that is a
    `SlidingWindowSpec`; with the hybrid manager off, the KV cache config
    holds it as a `FullAttentionSpec` that keeps both fields."""
    from vllm.v1.kv_cache_interface import (
        MLAAttentionSpec,
        SlidingWindowMLASpec,
        SlidingWindowSpec,
    )

    if isinstance(leaf, MLAAttentionSpec | SlidingWindowMLASpec):
        return False
    return (
        isinstance(leaf, FullAttentionSpec | SlidingWindowSpec)
        and leaf.is_draft
        and leaf.sliding_window is not None
    )


def all_ranks_draft_kv_bytes_per_block() -> int:
    """The drafter's share of `all_ranks_kv_bytes_per_block`: the page bytes
    of every `is_draft_kv_leaf` leaf in the specs recorded by
    `record_all_ranks_leaf_kv_cache_specs` (RuntimeError if none were)."""
    return sum(
        leaf.page_size_bytes
        for leaf in _require_all_ranks_leaf_kv_cache_specs()
        if is_draft_kv_leaf(leaf)
    )


def iter_named_kv_leaves(
    layer_names: Iterable[str], kv_cache_spec: Any
) -> Iterator[tuple[str, Any]]:
    """Yield `(layer_name, leaf spec)` behind `kv_cache_spec`, the spec of
    `layer_names`: a `UniformTypeKVCacheSpecs` names its own per-layer
    leaves, any other spec is the leaf of every name."""
    from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs

    if isinstance(kv_cache_spec, UniformTypeKVCacheSpecs):
        yield from kv_cache_spec.kv_cache_specs.items()
    else:
        for name in layer_names:
            yield name, kv_cache_spec


def iter_kv_cache_config_leaves(
    kv_cache_config: KVCacheConfig,
) -> Iterator[tuple[str, Any]]:
    """Yield `(layer_name, leaf spec)` over every group of `kv_cache_config`."""
    for group in kv_cache_config.kv_cache_groups:
        yield from iter_named_kv_leaves(group.layer_names, group.kv_cache_spec)


def iter_leaf_kv_cache_specs(kv_cache_spec):
    """Yield the per-layer specs behind a KV cache group spec."""
    from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs

    if isinstance(kv_cache_spec, UniformTypeKVCacheSpecs):
        for leaf in kv_cache_spec.kv_cache_specs.values():
            yield from iter_leaf_kv_cache_specs(leaf)
    else:
        yield kv_cache_spec


def _attention_geometry_key(spec: Any) -> tuple[Any, ...]:
    """The fields two attention specs must share to tile one common row:
    `(block_size, num_kv_heads, head_size, dtype, page_size_bytes)`.

    `resolve_attention_geometry` requires every attention group to agree on
    them; `has_multi_shapes_kv_caches` takes the per-array path when the
    MLA-family layers do not.
    """
    return (
        spec.block_size,
        spec.num_kv_heads,
        spec.head_size,
        spec.dtype,
        spec.page_size_bytes,
    )


def has_multi_shapes_kv_caches() -> bool:
    """Whether the KV cache holds MLA-family arrays of different shapes.

    Such a cache (MLA latents next to indexer keys, compressed or
    sliding-window MLA states) is registered array by array instead of tiling
    one common row; see `resolve_kernel_geometry`. Decided from the per-layer
    specs of all workers as recorded by `record_all_ranks_leaf_kv_cache_specs`,
    so the scheduler, whose KV cache config keeps one spec per group, and the
    workers decide alike. Two MLA-family layers differ when their
    `_attention_geometry_key` differs.

    Only MLA-family layers count. A layout with one MLA geometry and a
    drafter's full-attention K/V layers (DeepSeek-V3 with an EAGLE drafter)
    is not multi-shape: it goes down the single-shape path of
    `resolve_kernel_geometry`, which rejects it, as on main. The per-array
    path takes full-attention leaves only next to MLA-family layers of two
    or more geometries (MiniMax M3 with its DSpark drafter).

    Raises RuntimeError when nothing was recorded.
    """
    from vllm.v1.kv_cache_interface import MLAAttentionSpec, SlidingWindowMLASpec

    leaves = _require_all_ranks_leaf_kv_cache_specs()
    geometries = {
        _attention_geometry_key(leaf)
        for leaf in leaves
        if isinstance(leaf, (MLAAttentionSpec, SlidingWindowMLASpec))
    }
    return len(geometries) > 1


def resolve_model_owned_pool_geometry(
    vllm_config: VllmConfig, kv_cache_config: KVCacheConfig
) -> tuple[int, tuple[int, ...], object, int] | None:
    """Geometry a model-owned unified pool declares for itself, or None.

    Some models own a unified pool whose groups share one page size but not
    one attention geometry. Each (group, block) key still names exactly
    one page, so the model describes the pool's carrier rows and every
    group's page moves as opaque bytes.
    """
    from vllm_torchtpu.offload.model_hooks import get_offload_hooks

    hooks = get_offload_hooks(vllm_config)
    if hooks is not None:
        return hooks.offload_pool_geometry(vllm_config, kv_cache_config)
    return None


class RaidenLoadStoreSpec(LoadStoreSpec):
    """Offload-side specification describing the ordered keys for a job.

    Device block IDs are bound later at submit time from the matching
    `GPULoadStoreSpec` (as they are not yet known during prepare).

    `pinned` is set to False if `prepare_load` lost the race against eviction
    before acquiring pins. The load job then fails cleanly at submit time,
    allowing vLLM to recompute the blocks.

    `key_sources` has, for each key of a pinned load, the tier that the load
    reads each of its sub-blocks from.

    `host_block_ids` (loads, with `HostStoreTuning.host_order_dma`): the host
    block of each sub-hash of `keys` (expanded, in order), -1 for one not in
    the local host pool; None if unknown.
    """

    def __init__(
        self,
        keys: list[OffloadKey],
        pinned: bool = True,
        key_sources: Mapping[OffloadKey, SubBlockSourceCounts] | None = None,
        host_block_ids: list[int] | None = None,
    ):
        self.keys = keys
        self.pinned = pinned
        self.key_sources = key_sources or {}
        self.host_block_ids = host_block_ids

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
    live: set[int] = field(default_factory=set)
    failed: bool = False


@dataclass
class _QueuedLoad:
    """The not yet launched part of an admitted local load. `run_starts[i]`:
    pair i begins a new copy (not consecutive with pair i-1 on both host and
    device, `_run_starts`); empty when the copy bound is off."""

    admission: Admission
    hashes: list[bytes]
    device_ids: list[int]
    run_starts: list[bool] = field(default_factory=list)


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
    """`max_inflight_load_runs`: launched local-load pieces,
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


class RaidenOffloadingManager(OffloadingManager):
    """Scheduler-side OffloadingManager backed by raiden's KVCacheStore.

    The store owns the directory, LRU, pins, and transfers; this class maps
    vLLM's manager contract onto it and owns the failure-aware job finalizer
    (`poll_finished_jobs`).
    """

    # `HostStoreTuning.host_order_dma`. Class-level so instances built without
    # __init__ (tests) work.
    _host_order_dma: bool = False
    # `HostStoreTuning.lru_refresh` >= 1: `prepare_store` refreshes the
    # resident keys it skips.
    _lru_refresh_on_store: bool = False

    # Request id -> the only keys `prepare_store` offers for that request,
    # while `only_store_keys` is active (write-back per block).
    _store_keys_by_req: Mapping[str, Set[OffloadKey]] = MappingProxyType({})

    @contextlib.contextmanager
    def only_store_keys(
        self, keys_by_req: Mapping[str, Set[OffloadKey]]
    ) -> Iterator[None]:
        """Within the block, `prepare_store` for a request in `keys_by_req`
        stores only the keys listed for it."""
        self._store_keys_by_req = keys_by_req
        try:
            yield
        finally:
            self._store_keys_by_req = MappingProxyType({})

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
        dp_rank: int = 0,
        # `HostStoreTuning.host_order_dma`: report host blocks from
        # `prepare_load`, load in host-block and store in device-block order.
        host_order_dma: bool = False,
        # `HostStoreTuning.lru_refresh` >= 1 (see `touch`).
        lru_refresh_on_store: bool = False,
        # Most local load sub-blocks in flight at once (0: no bound); see
        # `_launch_queued_loads`.
        max_inflight_load_sub_blocks: int = 0,
        # Most local load copies (runs of host- and HBM-consecutive
        # sub-blocks) in flight at once, with the sub-block bound on (0: no
        # bound); see `_launch_queued_loads`.
        max_inflight_load_runs: int = 0,
        # Most save sub-blocks in flight at once (0: no bound); see
        # `_launch_queued_stores`.
        max_inflight_store_sub_blocks: int = 0,
        # Device rows per scheduler block in the registered views: block b's
        # data is device row b * device_row_stride. 1 for whole-page rows; a
        # host-tier class that registers finer rows (the compressed keys'
        # leading bytes) sets the rows a page holds.
        device_row_stride: int = 1,
        # Rows before block 0 in the registered views: block b is device row
        # b * device_row_stride + device_row_offset (a merged compressed-key
        # mirror class: the key region after the carrier's scheduler pages).
        device_row_offset: int = 0,
        # Keep the store time of every key the store holds (host-tier class
        # telemetry: occupancy, stores, evictions, the oldest entry).
        track_held: bool = False,
        # Optional scan-resistant eviction policy layered over stock KVCacheStore
        # LRU ("" / "lru": off; "slru" / "slru_all": two-segment SLRU via
        # offload/slru.py).
        slru_probation_frac: float | None = None,
        slru_promote_hits: int = 1,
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
        if device_row_stride != 1 and device_block_size_factor != 1:
            raise ValueError(
                "TPURaidenOffloadingConnector: finer device rows need one kernel "
                f"block per scheduler block, got factor {device_block_size_factor}"
            )
        self._capacity_keys = offload_logical_blocks_capacity
        self._device_block_size_factor = device_block_size_factor
        self._device_row_stride = device_row_stride
        if device_row_offset and device_block_size_factor != 1:
            raise ValueError(
                "TPURaidenOffloadingConnector: a device row offset needs one kernel "
                f"block per scheduler block, got factor {device_block_size_factor}"
            )
        self._device_row_offset = device_row_offset
        self._key_namespace = key_namespace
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
                raiden_id=store_types.RaidenId(
                    raiden_job_name, "0", "kv_cache", dp_rank
                ),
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
        self._host_order_dma = host_order_dma
        self._lru_refresh_on_store = lru_refresh_on_store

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

        # Load pacing: launched-but-unresolved local load sub-hashes, and the
        # local loads still waiting for room.
        self._max_inflight_loads = max_inflight_load_sub_blocks
        self._inflight_loads: set[bytes] = set()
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

        # Held keys by the wall-clock time a store first landed them,
        # oldest first; updated by successful stores and by the eviction
        # callback, both under _eviction_lock. None when not tracked.
        self._held: dict[OffloadKey, float] | None = {} if track_held else None
        self._held_stored = 0
        self._held_evicted = 0

        # Exclusive restore (VLLM_TPU_OFFLOAD_TIER_EXCLUSIVE; off unless
        # set_exclusive_restore): the local sub-hashes of a landed load are
        # evicted from the host pool, deferred to the parent job's verdict
        # under tier classes. Sub-hashes being evicted right now are tracked so
        # the eviction callback counts them as discards rather than LRU
        # evictions.
        self._excl = False
        self._excl_defer = False
        self._excl_deferred: dict[int, list[bytes]] = {}
        self._excl_evicting: frozenset[bytes] = frozenset()
        self._excl_counts = dict.fromkeys(("calls", "asked", "evicted", "abandoned"), 0)
        self._held_discarded = 0

        # Superseded-state demotion (VLLM_TPU_OFFLOAD_TIER_DEMOTE_SUPERSEDED;
        # off unless set_demote): keys queued for eviction ahead of every live
        # entry, oldest first.
        self._demoted: OrderedDict[OffloadKey, None] | None = None
        self._demote_counts = dict.fromkeys(DEMOTE_COUNTERS, 0)

        # Scan-resistant SLRU controller (default OFF: None). All reads/writes
        # run under self._eviction_lock; NEVER hold the lock across calls into
        # self._store so a synchronous eviction callback cannot deadlock.
        self._slru = None
        if slru_probation_frac is not None:
            from vllm_torchtpu.offload.slru import SlruTracker

            self._slru = SlruTracker(
                offload_logical_blocks_capacity,
                slru_probation_frac,
                promote_hits=slru_promote_hits,
            )
            if not self._supports_eviction_callback:
                logger.warning(
                    "TPURaidenOffloadingConnector: SLRU enabled without "
                    "set_eviction_callback(); shadow eviction tracking will prune "
                    "stale entries lazily on rescue misses."
                )
            logger.info(
                "TPURaidenOffloadingConnector: SLRU eviction enabled for %s "
                "(capacity=%d, protected_cap=%d, probation_frac=%.2f, promote_hits=%d)",
                raiden_job_name,
                offload_logical_blocks_capacity,
                self._slru.protected_cap,
                slru_probation_frac,
                slru_promote_hits,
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
        # The only place a scheduler block ID becomes a device row: callers
        # keep and report the scheduler's IDs.
        f = self._device_block_size_factor
        stride = self._device_row_stride
        offset = getattr(self, "_device_row_offset", 0)
        return [
            (b * f + i) * stride + offset for b in device_block_ids for i in range(f)
        ]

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

    # -- OffloadingManager contract --------------------------------------

    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        self._live_req_ids.add(req_context.req_id)
        return RequestOffloadingContext()

    def on_request_finished(self, req_context: ReqContext) -> None:
        self._live_req_ids.discard(req_context.req_id)
        self._unloadable.pop(req_context.req_id, None)

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        if key in self._unloadable.get(req_context.req_id, ()):
            return LookupResult.MISS
        if key in self._inflight_store_keys:
            return LookupResult.HIT_PENDING
        sub_hashes = self._sub_hashes(key)
        # A probe across all sub-hashes, not a claim: the store pins every
        # local hit it reports, and those pins go straight back below.
        # `prepare_load` takes them again when the scheduler commits to a load.
        # With the global registry enabled, local misses query remote peer slices.
        # If the registry is unreachable or times out, the error is swallowed and
        # lookup safely falls back to local-only caching without failing requests.
        allow_remote = self._enable_global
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
                all_local = False
                remote_slices[sub_hash] = block
                continue
            return LookupResult.MISS
        if not all_local:
            self._remote_slices.update(remote_slices)
        return LookupResult.HIT

    def host_resident_prefix(self, keys: list[OffloadKey]) -> int:
        """Counts the leading keys whose every sub-block is in the host pool.

        Reads the directory through ``_probe``: no pin is taken and the LRU
        order stays as it is. The store's lookup halts at the first miss, and
        an entry that is not on the host (a save in flight, a peer's block, a
        storage-tier block) also ends the run.
        """
        if not keys:
            return 0
        host = (self._block_status.HOST, self._block_status.HOST_AND_HBM)
        resident = 0
        for _, block in self._probe(self._expand_keys(list(keys))):
            if block.status not in host:
                break
            resident += 1
        return resident // self._device_block_size_factor

    def touch(
        self,
        keys: Sequence[OffloadKey],
        req_context: ReqContext | None = None,
    ) -> int:
        """Move the host-resident leading run of `keys` to the LRU's MRU end.

        A lookup pins what it finds and releasing drops the entry back at the
        Most Recently Used position, so probe-then-release is the touch: it
        refreshes LRU order and leaves the entry evictable again, holding
        nothing. One pinned lookup over the chain's sub-hashes (it stops at
        the first one that is not resident, which is also where a prefix
        lookup would stop), then one release in reverse, so the chain head is
        released last and is the last of the chain to be evicted: without it
        the head, stored first and then served from HBM where the host is
        never asked, ages out first and strands the rest of the chain behind
        a miss. Entries a store or load holds keep their pins (the lookup's
        pin is handed straight back).

        Only host-pool entries were pinned. A SHARED_STORAGE (or REMOTE)
        entry holds no pin, and it must not be released: the storage tier
        answers for the hashes past the first host-pool miss without the host
        pool having been asked about them, so the pool may still hold the
        same hash, pinned by an in-flight job, and a release would drop that
        job's pin. Returns the entries refreshed.
        """
        if not keys:
            return 0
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
            slru = self.__dict__.get("_slru")
            if slru is not None:
                n_keys = len(held) // self._device_block_size_factor
                with self._eviction_lock:
                    if req_context is not None:
                        for key in keys[:n_keys]:
                            slru.record_hit(key)
                    else:
                        for key in reversed(keys[:n_keys]):
                            slru.record_lru_refresh(key)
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
        local_hashes: list[bytes] = []
        host_block_of: dict[bytes, int] = {}
        idx = 0
        while idx < len(sub_hashes):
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
            idx = resolved_to
        self._pending_remote_slices.update(remote_slices)
        return RaidenLoadStoreSpec(
            keys,
            key_sources=self._key_sources(keys, sub_hashes, remote_slices),
            host_block_ids=(
                [host_block_of.get(sub_hash, -1) for sub_hash in sub_hashes]
                if self._host_order_dma
                else None
            ),
        )

    def _key_sources(
        self,
        keys: list[OffloadKey],
        sub_hashes: list[bytes],
        remote_slices: Mapping[bytes, Any],
    ) -> dict[OffloadKey, SubBlockSourceCounts]:
        """The tier that `submit_load_job` reads each sub-block of each key from.

        `remote_slices` has Raiden's location record of each sub-block that is not
        read from the host pool: a peer's block (`REMOTE`) or a storage block.
        """
        factor = self._device_block_size_factor
        if not remote_slices:
            # The common load, all in the host pool: one tuple for every key.
            all_host: SubBlockSourceCounts = ((CacheHitSource.HOST, factor),)
            return dict.fromkeys(keys, all_host)
        key_sources: dict[OffloadKey, SubBlockSourceCounts] = {}
        for key_idx, key in enumerate(keys):
            sources = []
            for sub_hash in sub_hashes[key_idx * factor : (key_idx + 1) * factor]:
                block = remote_slices.get(sub_hash)
                if block is None:
                    sources.append(CacheHitSource.HOST)
                elif block.status == self._block_status.REMOTE:
                    sources.append(CacheHitSource.P2P)
                else:  # SHARED_STORAGE
                    sources.append(CacheHitSource.DISK)
            key_sources[key] = tuple(
                (source, len(list(run))) for source, run in itertools.groupby(sources)
            )
        return key_sources

    def unwind_prepared_load(self, spec: RaidenLoadStoreSpec) -> None:
        """Gives back what a successful ``prepare_load`` took for ``spec``.

        For a caller that prepared the load and will not submit it: one
        release per local sub-hash, the pins that prepare took, and the peer
        or storage slices it set aside. A pin another request holds on the
        same entry is a count of its own and stays.
        """
        assert spec.pinned
        local: list[bytes] = []
        for sub_hash in self._expand_keys(spec.keys):
            if self._pending_remote_slices.pop(sub_hash, None) is None:
                local.append(sub_hash)
        if local:
            self._store.release(local)
            slru = self.__dict__.get("_slru")
            if slru is not None:
                local_set = set(local)
                with self._eviction_lock:
                    for key in spec.keys:
                        if all(h in local_set for h in self._sub_hashes(key)):
                            slru.record_lru_refresh(key)

    def slru_stats(self):
        """Point-in-time ``SlruStats``, or ``None`` when SLRU is disabled."""
        slru = self.__dict__.get("_slru")
        if slru is None:
            return None
        with self._eviction_lock:
            return slru.stats()

    def held_stats(self) -> tuple[int, int, int, float | None]:
        """Keys held, keys stored and evicted since startup, and the store time
        (``time.time()``) of the oldest held key. Needs ``track_held``."""
        assert self._held is not None
        with self._eviction_lock:
            oldest = next(iter(self._held.values()), None)
            return len(self._held), self._held_stored, self._held_evicted, oldest

    def demote_keys(self, keys: Iterable[OffloadKey]) -> int:
        """Demote any protected SLRU keys back to probation (no-op if SLRU off)."""
        slru = self.__dict__.get("_slru")
        if slru is None:
            return 0
        demoted = 0
        with self._eviction_lock:
            for key in keys:
                if slru.demote(key):
                    demoted += 1
        return demoted

    def _slru_rescue_before_insert(self, keys: list[OffloadKey]) -> None:
        """Refresh protected entries sitting near the LRU tail right before
        ``insert()`` so one-shot probation entries are evicted instead.

        Uses pin-balanced ``lookup`` + ``release`` (Δpin == 0, never holding
        ``_eviction_lock`` across C++ ``KVCacheStore`` calls).
        """
        slru = self.__dict__.get("_slru")
        if slru is None or not keys:
            return
        exclude: set[OffloadKey] = set(keys) | self._inflight_store_keys
        for admission in self._admissions.values():
            exclude.update(admission.keys)
        with self._eviction_lock:
            new_count = sum(1 for key in keys if not slru.contains(key))
            if new_count <= 0:
                return
            to_rescue = slru.rescue_candidates(
                new_count,
                exclude=exclude,
                max_rescues=max(64, new_count * 16),
            )
        if not to_rescue:
            return
        skip = (self._block_status.REMOTE, self._block_status.SHARED_STORAGE)
        factor = self._device_block_size_factor
        sub_hashes = self._expand_keys(to_rescue)
        key_ok = [True] * len(to_rescue)
        pos = 0
        total = len(sub_hashes)
        while pos < total:
            matched = self._store.lookup(sub_hashes[pos:])
            local_hashes: list[bytes] = []
            try:
                for sub_hash, block in matched:
                    if block.status in skip:
                        break
                    local_hashes.append(sub_hash)
            finally:
                if local_hashes:
                    self._store.release(local_hashes)
            pos += len(local_hashes)
            if pos < total:
                key_ok[pos // factor] = False
                pos += 1
        with self._eviction_lock:
            for key, ok in zip(to_rescue, key_ok):
                if ok:
                    slru.mark_rescued(key)
                else:
                    slru.mark_missing(key)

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
        only = self._store_keys_by_req.get(req_context.req_id)
        if only is not None:
            keys = [key for key in keys if key in only]
        if self.__dict__.get("_victim_mode", False):
            # VLLM_TPU_OFFLOAD_TIER_POLICY=victim: nothing is stored on compute.
            # The caller's bookkeeping advances as for an all-resident batch;
            # blocks reach the host only through prepare_victim_store, when
            # HBM evicts them (offload/victim.py).
            return PrepareStoreOutput(
                keys_to_store=[], store_spec=RaidenLoadStoreSpec([]), evicted_keys=[]
            )
        resident_keys: list[OffloadKey] = []
        keys_to_store = self._keys_needing_store(
            keys,
            record_resident=resident_keys if self._lru_refresh_on_store else None,
        )
        if self._lru_refresh_on_store and resident_keys:
            # The store skips these, and nothing else refreshes them while HBM
            # serves the chain; this flush is the last look before HBM evicts it.
            self.touch(resident_keys)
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

    def set_victim_mode(self, on: bool) -> None:
        """Victim policy: prepare_store stores nothing; see prepare_victim_store."""
        self.__dict__["_victim_mode"] = bool(on)

    # -- exclusive restore (VLLM_TPU_OFFLOAD_TIER_EXCLUSIVE) ---------------

    def set_exclusive_restore(self, on: bool, defer: bool = False) -> None:
        """Evict a landed load's local host entries (``defer``: on the parent
        job's verdict via ``excl_resolve``). Refuses a store without ``evict``."""
        if on and not hasattr(self._store, "evict"):
            raise ValueError(
                "TPURaidenOffloadingConnector: VLLM_TPU_OFFLOAD_TIER_EXCLUSIVE "
                "needs a Raiden build whose KVCacheStore has evict(); this one "
                "does not"
            )
        self._excl = bool(on)
        self._excl_defer = bool(on and defer)

    def excl_resolve(self, job_id: int, success: bool) -> None:
        """The parent load of a deferred child ended: evict on success; on
        failure keep the host entries (the scheduler recomputes the job)."""
        local = self._excl_deferred.pop(job_id, None)
        if local is None:
            return
        if success:
            self._excl_evict(local)
        else:
            self._excl_counts["abandoned"] += len(local)

    def _excl_evict(self, sub_hashes: list[bytes]) -> None:
        if not sub_hashes:
            return
        # Not under _eviction_lock: the store fires the eviction callback,
        # which takes it, before evict returns.
        self._excl_evicting = frozenset(sub_hashes)
        try:
            evicted = int(self._store.evict(list(sub_hashes)))
        finally:
            self._excl_evicting = frozenset()
        counts = self._excl_counts
        counts["calls"] += 1
        counts["asked"] += len(sub_hashes)
        counts["evicted"] += evicted

    def excl_stats(self) -> dict[str, int]:
        """Exclusive-restore counters, plus held keys discarded."""
        return dict(self._excl_counts, discarded=self._held_discarded)

    # -- superseded-state demotion (VLLM_TPU_OFFLOAD_TIER_DEMOTE_SUPERSEDED) --

    def set_demote(self, on: bool) -> None:
        """Keys queued by ``demote`` keep answering lookups; before a store's
        insert this class evicts them, oldest first, until the store fits, so
        no live entry leaves while a demoted one is held. The queue lives here
        over ``KVCacheStore.evict``. Refuses a store without evict and an
        untracked store (the room estimate reads the held keys)."""
        if not on:
            return
        if not hasattr(self._store, "evict"):
            raise ValueError(
                "TPURaidenOffloadingConnector: "
                "VLLM_TPU_OFFLOAD_TIER_DEMOTE_SUPERSEDED needs a Raiden build "
                "whose KVCacheStore has evict(); this one does not"
            )
        if self._held is None:
            raise ValueError(
                "TPURaidenOffloadingConnector: "
                "VLLM_TPU_OFFLOAD_TIER_DEMOTE_SUPERSEDED needs a store that "
                "tracks its held keys (VLLM_TPU_OFFLOAD_TIER_CLASSES=1)"
            )
        self._demoted = OrderedDict()

    def holds(self, key: OffloadKey) -> bool:
        """Whether this store holds the key (its held keys; a probe when
        untracked)."""
        if self._held is not None:
            with self._eviction_lock:
                return key in self._held
        sub_hashes = self._sub_hashes(key)
        matches = self._probe(sub_hashes)
        host = (self._block_status.HOST, self._block_status.HOST_AND_HBM)
        return len(matches) == len(sub_hashes) and all(
            block.status in host for _, block in matches
        )

    def demote(self, keys: Sequence[OffloadKey]) -> int:
        """Queues the held keys (not already queued, not in flight) for
        eviction ahead of every live entry. Returns how many were queued."""
        queue = self._demoted
        if queue is None:
            return 0
        added = 0
        for key in keys:
            if key in queue or key in self._inflight_store_keys or not self.holds(key):
                continue
            queue[key] = None
            added += 1
        while len(queue) > self._capacity_keys:
            queue.popitem(last=False)
        counts = self._demote_counts
        counts["demote_keys"] += added
        counts["demoted_sub_hashes"] += added * self._device_block_size_factor
        return added

    def _demote_before_insert(self, keys: list[OffloadKey]) -> int:
        """Before a store of ``keys``: they leave the queue (stored afresh),
        and the oldest demoted keys are evicted until the estimated free host
        blocks fit them. Returns the keys evicted."""
        queue = self._demoted
        assert queue is not None
        for key in keys:
            queue.pop(key, None)
        if not queue:
            return 0
        held = self._held
        assert held is not None
        factor = self._device_block_size_factor
        with self._eviction_lock:
            num_held = len(held)
            partial = sum(
                factor - len(lost) for lost in self._evicted_sub_hashes.values()
            )
        others = len(self._inflight_store_keys - set(keys))
        free = self._capacity_keys * factor - (num_held + others) * factor - partial
        deficit = -(-(len(keys) * factor - free) // factor)
        counts = self._demote_counts
        counts["room_calls"] += 1
        evicted = 0
        while deficit > 0 and queue:
            batch = []
            while queue and len(batch) < deficit:
                key, _ = queue.popitem(last=False)
                if self.holds(key):
                    batch.append(key)
                else:
                    counts["stale"] += 1
            if not batch:
                break
            # Not under _eviction_lock: the store fires the eviction callback,
            # which takes it, before evict returns.
            self._store.evict(self._expand_keys(batch))
            gone = [key for key in batch if not self.holds(key)]
            kept = [key for key in batch if key not in gone]
            # A pinned key (a load in flight) stays demoted.
            for key in kept:
                queue[key] = None
            counts["requeued"] += len(kept)
            evicted += len(gone)
            deficit -= len(gone)
            if not gone:
                break
        counts["evicted"] += evicted
        return evicted

    def demote_stats(self) -> dict[str, int]:
        if self._demoted is None:
            return {}
        return dict(self._demote_counts, queued=len(self._demoted))

    def _keys_needing_store(
        self, keys, *, record_resident: list[OffloadKey] | None = None
    ) -> list[OffloadKey]:
        """Keys not in flight and not wholly resident (host or a peer).

        Probes with ``pin_found=False`` so plain LRU order is left untouched;
        when SLRU is enabled, local host-resident re-hits are refreshed via
        ``lookup`` + ``release`` and recorded in the SLRU tracker.
        """
        keys_to_store: list[OffloadKey] = []
        resident_statuses = (
            self._block_status.HOST,
            self._block_status.HOST_AND_HBM,
            self._block_status.REMOTE,
        )
        host_statuses = (
            self._block_status.HOST,
            self._block_status.HOST_AND_HBM,
        )
        slru = self.__dict__.get("_slru")
        rehit_keys: list[OffloadKey] = []
        skip_release = (self._block_status.REMOTE, self._block_status.SHARED_STORAGE)
        for key in keys:
            if key in self._inflight_store_keys:
                continue
            sub_hashes = self._sub_hashes(key)
            matches = self._probe(sub_hashes)
            if len(matches) == len(sub_hashes) and all(
                block.status in resident_statuses for _, block in matches
            ):
                is_local = all(block.status in host_statuses for _, block in matches)
                if is_local and record_resident is not None:
                    record_resident.append(key)
                if is_local and slru is not None:
                    if record_resident is not None:
                        rehit_keys.append(key)
                    else:
                        held = [
                            h
                            for h, blk in self._store.lookup(sub_hashes)
                            if blk.status not in skip_release
                        ]
                        if held:
                            self._store.release(held)
                            if len(held) == len(sub_hashes):
                                rehit_keys.append(key)
                continue
            keys_to_store.append(key)
        if slru is not None and rehit_keys:
            with self._eviction_lock:
                for key in rehit_keys:
                    slru.record_hit(key)
        return keys_to_store

    def prepare_victim_store(self, keys) -> list[OffloadKey]:
        """Admission for blocks HBM is evicting (victim policy): the keys to
        store now, marked in flight. At most the tier's capacity per call."""
        keys_to_store = self._keys_needing_store(keys)[: self._capacity_keys]
        self._inflight_store_keys.update(keys_to_store)
        return keys_to_store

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
        and by an exclusive-restore evict (counted as a discard)."""
        discarding = self.__dict__.get("_excl_evicting", frozenset())
        with self._eviction_lock:
            for sub_hash in evicted_hashes:
                parsed = self._sub_hash_to_offload_key(sub_hash)
                if parsed is None:
                    continue
                key, sub_idx = parsed
                if self._held is not None and self._held.pop(key, None) is not None:
                    if sub_hash in discarding:
                        self._held_discarded += 1
                    else:
                        self._held_evicted += 1
                slru = self.__dict__.get("_slru")
                if slru is not None:
                    slru.on_evict(key)
                sub_indices = self._evicted_sub_hashes.setdefault(key, set())
                if not sub_indices:
                    # Report eviction on the first sub-block loss: the logical
                    # block is no longer intact or retrievable from host cache.
                    self._evicted_keys_queue.append(key)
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
        return bool(self._admissions) or bool(self._store_jobs)

    def shutdown(self) -> None:
        # Unregister first: the callback runs on a Raiden-owned thread and
        # must not fire into a half-torn-down manager while jobs drain.
        if self._supports_eviction_callback:
            self._store.set_eviction_callback(None)
        if self._admissions or self._store_jobs:
            self.drain_jobs(set(self._admissions) | set(self._store_jobs))

    # -- job submission bridge (called by the connector scheduler) --------

    def submit_store_job(
        self,
        job_id: int,
        keys: list[OffloadKey],
        device_block_ids: list[int],
        *,
        paced: bool = True,
    ) -> None:
        """Admit and launch a store job, as pieces when saves are paced.

        `paced=False` launches it whole: a store that must finish before this
        step's forward (write-back late store, drained by this step's flush)
        cannot leave pieces queued, since the flush cancels queued pieces."""
        if (
            not paced
            or self.__dict__.get("_victim_mode", False)
            or self._max_inflight_stores <= 0
            or not keys
        ):
            self._submit_store_batch(job_id, keys, device_block_ids)
            return
        keys_per_piece = max(
            self._max_inflight_stores // self._device_block_size_factor, 1
        )
        # Device-block order, so each piece keeps runs of consecutive blocks.
        device_block_ids, keys = map(
            list, zip(*sorted(zip(device_block_ids, keys), key=lambda p: p[0]))
        )
        self._store_jobs[job_id] = _PacedStore(
            deque(
                (keys[i : i + keys_per_piece], device_block_ids[i : i + keys_per_piece])
                for i in range(0, len(keys), keys_per_piece)
            )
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
        if self._host_order_dma and keys:
            # Device-block order: the store hands out host blocks in insert
            # order, so a run of consecutive device blocks lands on
            # consecutive host blocks and moves as one copy (`_dma_order`).
            device_block_ids, keys = map(
                list, zip(*sorted(zip(device_block_ids, keys), key=lambda p: p[0]))
            )
        # A live load (a peer or storage-tier read) owns these sub-hashes in
        # `_hash_to_admission`; admitting them would steal its completions.
        held_keys = {
            key
            for key in keys
            if any(
                sub_hash in self._hash_to_admission
                for sub_hash in self._sub_hashes(key)
            )
        }
        if held_keys:
            self._inflight_store_keys.difference_update(held_keys)
            kept = [
                (key, block_id)
                for key, block_id in zip(keys, device_block_ids)
                if key not in held_keys
            ]
            keys = [key for key, _ in kept]
            device_block_ids = [block_id for _, block_id in kept]
            if not keys:
                self._finished.append(
                    FinishedJob(job_id=job_id, op=AdmissionOp.STORE, success=True)
                )
                return
        with self._eviction_lock:
            for key in keys:
                self._evicted_sub_hashes.pop(key, None)
        if self._demoted is not None:
            self._demote_before_insert(keys)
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
        if self.__dict__.get("_slru") is not None:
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
            retries_left=_SAVE_RETRIES,
        )
        self._admissions[job_id] = admission
        for sub_hash in to_save:
            self._hash_to_admission[sub_hash] = admission
        slru = self.__dict__.get("_slru")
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
    ) -> None:
        """Launch a load job; entries were pinned in prepare_load.

        `host_block_ids` (from the spec `prepare_load` returned, with
        `host_order_dma`) orders the local transfer for `_dma_order`."""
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
            block: Any = self._pending_remote_slices.pop(sub_hash, None)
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
        if not remote_batches and self._max_inflight_loads > 0:
            # Local only: paced (`_launch_queued_loads`).
            admission = Admission(
                job_id=job_id,
                op=AdmissionOp.LOAD,
                keys=keys,
                sub_hashes=sub_hashes,
                pending=set(sub_hashes),
                req_id=req_id,
                dst_device_block_ids=list(device_block_ids),
            )
            self._admissions[job_id] = admission
            for sub_hash in sub_hashes:
                self._hash_to_admission[sub_hash] = admission
            run_starts: list[bool] = []
            if self._max_inflight_load_runs > 0:
                self._load_stats.add_submitted(dst_device_ids_for_local, local_host_ids)
                run_starts = _run_starts(dst_device_ids_for_local, local_host_ids)
            self._queued_loads.append(
                _QueuedLoad(
                    admission, local_hashes, dst_device_ids_for_local, run_starts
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
                launched = set(in_flight)
                _fail_launch(
                    "read_remote()",
                    [h for h in remote_hashes if h not in launched],
                    in_flight,
                )
                return
            in_flight.extend(batch.hashes)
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

    def abandon_load(self, keys: list[OffloadKey]) -> None:
        """Give back what `prepare_load` took for keys that will never load.

        Staged loads launch in parts (`raiden_staging`); when one part fails,
        the parts not yet launched are dropped. Their local sub-hashes still
        hold the lookup pins and their peer or storage sub-hashes still have
        stashed slices: release the one, forget the other.
        """
        local: list[bytes] = []
        for sub_hash in self._expand_keys(list(keys)):
            if self._pending_remote_slices.pop(sub_hash, None) is None:
                local.append(sub_hash)
        if local:
            self._store.release(local)

    def on_store_job_cancelled(self, keys: list[OffloadKey]) -> None:
        """A fence-pending (never admitted) store job was cancelled."""
        self._inflight_store_keys.difference_update(keys)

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
            slru = self.__dict__.get("_slru")
            if success and (self._held is not None or slru is not None):
                now = time.time()
                with self._eviction_lock:
                    for key in admission.keys:
                        if self._held is not None and key not in self._held:
                            self._held[key] = now
                            self._held_stored += 1
                        if slru is not None:
                            slru.record_insert(key)
            self._finished.append(
                FinishedJob(
                    job_id=admission.job_id, op=AdmissionOp.STORE, success=success
                )
            )
        else:
            if admission.failed:
                self._mark_unloadable(admission)
            slru = self.__dict__.get("_slru")
            if success and slru is not None:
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
                        for key in local_keys:
                            slru.record_hit(key)
            if success and self.__dict__.get("_excl", False):
                # The bytes are in HBM now: the host copy only duplicates them.
                # Peer and storage reads left no local entry to evict.
                local = [
                    h
                    for h in admission.sub_hashes
                    if h not in admission.remote_sub_hashes
                ]
                if self._excl_defer:
                    self._excl_deferred[admission.job_id] = local
                else:
                    self._excl_evict(local)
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
        return len(unloadable)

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
            self._inflight_loads.difference_update(done)
            self._inflight_loads.difference_update(failed)
            if self._inflight_run_starts:
                self._inflight_run_starts.difference_update(done)
                self._inflight_run_starts.difference_update(failed)
            results.append((done, failed))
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

    def _launch_queued_loads(self) -> None:
        """Launch queued local loads while fewer than `_max_inflight_loads`
        sub-blocks are in flight, splitting a load at the bound.

        A host->HBM copy shares the device's host-transfer path with the
        step's own input uploads, which wait behind everything issued before
        them, so one large load stalls every running request for its whole
        duration. Bounding what is in flight bounds that wait; a load larger
        than the bound lands over several scheduler steps.
        """
        runs_bound = self._max_inflight_load_runs > 0
        while self._queued_loads:
            room = self._max_inflight_loads - len(self._inflight_loads)
            if room <= 0:
                self._load_stats.capped += runs_bound
                break
            head = self._queued_loads[0]
            take = min(room, len(head.hashes))
            starts: list[bool] = []
            if runs_bound and head.run_starts:
                # `max_inflight_load_runs`: also bound the copies.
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
            if head.hashes:
                self._queued_loads.popleft()
            self._fail_unlaunched_load(head.admission, unlaunched)
        if runs_bound:
            self._load_stats.maybe_log()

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
            self._fail_unlaunched_load(item.admission, item.hashes)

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
        self._launch_queued_loads()
        self._launch_queued_stores()
        finished = self._finished
        self._finished = []
        return finished

    def drain_jobs(
        self, job_ids: set[int], deadline: float | None = None
    ) -> list[FinishedJob]:
        """Drain in-flight DMA transfers to safely reclaim HBM blocks before reuse.

        Synchronously waits until the specified launched jobs complete (bounded
        by timeout) so active transfers finish before subsequent forward passes
        overwrite the source memory, preventing torn reads and cache corruption.

        On timeout, in-flight admissions are marked as poisoned rather than
        blocking indefinitely. Because Raiden lacks an abort API, poisoned jobs
        remain live until hardware completion, but the finalizer treats them as
        terminal failures to prevent committing corrupted/torn bytes from reused
        blocks. Poisoned jobs are considered drained on subsequent calls.

        ``deadline`` (a ``time.perf_counter()`` value) replaces the timeout,
        so several managers can drain against one bound.
        """
        # Suppress retries for draining jobs: source blocks are being reclaimed,
        # so subsequent reads would transfer invalid/overwritten data.
        self._cancel_queued_loads(set(job_ids))
        waits = set(job_ids) | self._cancel_queued_store_pieces(set(job_ids))
        for job_id in waits:
            admission = self._admissions.get(job_id)
            if admission is not None:
                admission.retries_left = 0
        if deadline is None:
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
    kv_leaf_counts: tuple[tuple[tuple[int, ...], int], ...] = (),
    drafter_model: tuple[str | None, str | None] | None = None,
    skip_draft_kv: bool = False,
    staged_rows: bool = False,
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
    - Multi-shape layouts: the number of full-attention (K/V) layers of each
      geometry (`multi_shapes_kv_leaf_counts`), when there are any.
    - Speculative decoding: the drafter model and revision, whose K/V layers
      are stored with the target's.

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
    if kv_leaf_counts:
        # The shape set keeps one entry per distinct array; drafters of other
        # depths hold other bytes per block.
        material_fields += ("tpu-raiden-offload-ns4-kv-leaves", kv_leaf_counts)
    if drafter_model is not None:
        # Two drafters of one geometry store different K/V.
        material_fields += ("tpu-raiden-offload-ns5-drafter", drafter_model)
    if skip_draft_kv:
        # Host blocks without the drafter's arrays are a different layout.
        material_fields += ("tpu-raiden-offload-ns4-skip-draft-kv",)
    if staged_rows:
        # Staged multi-shape offload (`raiden_staging`): a host block is one
        # row of every page back to back, not one slot per array.
        material_fields += ("tpu-raiden-offload-ns5-staged-rows",)
    material = repr(material_fields)
    return hashlib.sha256(material.encode()).digest()[:16]


def is_multi_shapes_geometry(per_block_shape: object) -> bool:
    """True when `resolve_kernel_geometry` resolved a multi-shape KV layout.

    A multi-shape layout answers with the *set* of its per-block shapes
    rather than one shape.
    """
    return isinstance(per_block_shape, (set, frozenset))


def _attention_backend_page(
    vllm_config: VllmConfig,
    spec: AttentionSpec,
    *,
    selector_head_size: int,
    use_mla: bool,
    has_sliding_window: bool,
    kernel_block_size: int | None = None,
) -> tuple[int, tuple[int, ...]]:
    """`(kernel_block_size, page_shape)` of an attention cache of `spec`, as
    the runner lays it out.

    The backend is the one that lays out the plain `Attention` caches in the
    runner (`TpuPlatform._find_dense_attention_backend`). The engine core
    instantiates no model, so there it is selected as such a layer selects
    it, from `selector_head_size`, `use_mla` and `has_sliding_window`.
    `kernel_block_size` defaults to the block size the backend shares with
    `spec.block_size`; `page_shape` is one kernel block of the backend's
    `get_kv_cache_shape`, padding and KV cache layout included.
    """
    from vllm.config import set_current_vllm_config
    from vllm.v1.worker.utils import select_common_block_size

    from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

    attn_backend = TpuPlatform._find_dense_attention_backend(vllm_config)
    # Every call below resolves the KV cache layout, which falls through to
    # the KV connector and so needs a current config.
    with set_current_vllm_config(vllm_config):
        if attn_backend is None:
            from vllm.v1.attention.selector import get_attn_backend

            attn_backend = get_attn_backend(
                head_size=selector_head_size,
                dtype=cast("torch.dtype", vllm_config.model_config.dtype),
                kv_cache_dtype=vllm_config.cache_config.cache_dtype,
                use_mla=use_mla,
                has_sliding_window=has_sliding_window,
            )
        assert attn_backend is not None, (
            "TPURaidenOffloadingConnector: requires a non-SSM attention backend"
        )
        assert not attn_backend.is_ssm(), (
            "TPURaidenOffloadingConnector: resolved attention backend is SSM: "
            f"{attn_backend.get_name()}"
        )
        block_size = (
            select_common_block_size(spec.block_size, [attn_backend])
            if kernel_block_size is None
            else kernel_block_size
        )
        full_5d_shape = attn_backend.get_kv_cache_shape(
            num_blocks=1,
            block_size=block_size,
            num_kv_heads=spec.num_kv_heads,
            head_size=spec.head_size,
            cache_dtype_str=spec.dtype,
        )
    return block_size, tuple(full_5d_shape[1:])


def multi_shapes_leaf_block_shape(
    vllm_config: VllmConfig, leaf: KVCacheSpec
) -> tuple[int, ...] | None:
    """Per-block geometry one leaf spec adds to a multi-shape KV layout.

    - MLA cache: ``(num_states, num_kv_heads, head_size)``, one row per token.
    - Any other full-attention cache (a speculative drafter's K/V layers):
      the attention backend's page shape (`_attention_backend_page`)
      followed by `leaf.page_size_bytes`. The TPU attention backends allocate
      K and V fused in one array whose leading dimension is the block, so the
      leaf is one array registered as whole pages. The backend shape carries
      the head and lane padding and the KV cache layout; `page_size_bytes`
      carries any `page_size_padded`, which can exceed the backend page (the
      runner pads every attention spec to the largest page).
    - Sliding-window MLA caches (DSv4) add no shape: they ride on the MLA
      anchor block.

    Raises NotImplementedError for a leaf the per-array path cannot register.
    """
    from vllm.v1.kv_cache_interface import MLAAttentionSpec, SlidingWindowMLASpec

    if isinstance(leaf, SlidingWindowMLASpec):
        return None
    if isinstance(leaf, MLAAttentionSpec):
        return (leaf.num_states, leaf.num_kv_heads, leaf.head_size)
    if not isinstance(leaf, FullAttentionSpec):
        raise NotImplementedError(
            "TPURaidenOffloadingConnector: a multi-shape KV layout supports "
            "MLA-family and full-attention layers only; got "
            f"{type(leaf).__name__} (a sliding-window layer needs "
            "--disable-hybrid-kv-cache-manager to share the full-attention group)"
        )
    if leaf.head_size_v != leaf.head_size:
        raise NotImplementedError(
            "TPURaidenOffloadingConnector: a full-attention leaf in a multi-shape "
            f"KV layout needs equal K/V widths; got head_size={leaf.head_size}, "
            f"head_size_v={leaf.head_size_v}"
        )
    _, page_shape = _attention_backend_page(
        vllm_config,
        leaf,
        selector_head_size=leaf.head_size,
        use_mla=False,
        has_sliding_window=leaf.sliding_window is not None,
        kernel_block_size=leaf.block_size,
    )
    return (*page_shape, leaf.page_size_bytes)


def _resolve_multi_shapes_kv_geometry(
    vllm_config: VllmConfig, kv_cache_config: KVCacheConfig
) -> tuple[int, set[tuple[int, ...]], set[object], int]:
    """Geometry of a multi-shape KV layout:
    `(block_size, per_block_shapes, kv_dtypes, block_size)`, one
    `multi_shapes_leaf_block_shape` entry per distinct array.

    MLA-family leaves are read from `kv_cache_config`. Every other leaf is
    read from the per-layer specs of all workers
    (`record_all_ranks_leaf_kv_cache_specs`): the scheduler's config keeps
    one spec per `UniformTypeKVCacheSpecs` group, where a drafter's K/V
    layers hide behind the target's MLA leaf, and only the scheduler's
    geometry keys the offload namespace. The scheduler still sees one MLA
    leaf per group (#3688).

    `resolve_kernel_geometry` calls it only when `has_multi_shapes_kv_caches`
    holds, so full-attention leaves come here only next to MLA-family
    layers of two or more geometries.
    """
    from vllm.v1.kv_cache_interface import MLAAttentionSpec, SlidingWindowMLASpec

    mla_family = (MLAAttentionSpec, SlidingWindowMLASpec)
    leaves = [
        leaf
        for group in kv_cache_config.kv_cache_groups
        for leaf in iter_leaf_kv_cache_specs(group.kv_cache_spec)
        if isinstance(leaf, mla_family)
    ]
    leaves.extend(
        dict.fromkeys(
            leaf
            for leaf in _require_all_ranks_leaf_kv_cache_specs()
            if not isinstance(leaf, mla_family)
        )
    )
    # One entry per full-attention cache (MLA or K/V); validates every leaf.
    per_block_shapes: set[tuple[int, ...]] = set()
    kv_dtypes: set[object] = set()
    for leaf in leaves:
        shape = multi_shapes_leaf_block_shape(vllm_config, leaf)
        if shape is not None:
            per_block_shapes.add(shape)
            kv_dtypes.add(leaf.dtype)

    # Full-attention leaves (MLA ones included) anchor the block size.
    anchors = [leaf for leaf in leaves if isinstance(leaf, FullAttentionSpec)]
    if not anchors:
        raise ValueError(
            "TPURaidenOffloadingConnector: a multi-shape KV layout has no "
            "full-attention layer"
        )
    anchor_block_sizes = sorted({leaf.block_size for leaf in anchors})
    if len(anchor_block_sizes) != 1:
        raise ValueError(
            "TPURaidenOffloadingConnector: full-attention layers of a multi-shape "
            f"KV layout disagree on block size: {anchor_block_sizes}"
        )
    block_size = anchor_block_sizes[0]
    return block_size, per_block_shapes, kv_dtypes, block_size


def multi_shapes_kv_leaf_counts(
    vllm_config: VllmConfig,
) -> tuple[tuple[tuple[int, ...], int], ...]:
    """How many full-attention (K/V) layers of all workers have each
    `multi_shapes_leaf_block_shape` geometry, sorted by geometry.

    The shape set of a multi-shape layout keeps one entry per distinct
    array, so two drafters of the same K/V geometry and different depths
    give the same set, while a block holds different bytes. The counts key
    the offload namespace too. Read from the recorded per-layer specs, so
    the scheduler and the workers count alike.
    """
    from vllm.v1.kv_cache_interface import MLAAttentionSpec, SlidingWindowMLASpec

    leaves = Counter(
        leaf
        for leaf in _require_all_ranks_leaf_kv_cache_specs()
        if not isinstance(leaf, (MLAAttentionSpec, SlidingWindowMLASpec))
    )
    counts: Counter[tuple[int, ...]] = Counter()
    for leaf, count in leaves.items():
        shape = multi_shapes_leaf_block_shape(vllm_config, leaf)
        if shape is not None:
            counts[shape] += count
    return tuple(sorted(counts.items()))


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

    from vllm_torchtpu.kv_cache_materializer import compresses_rows

    groups = kv_cache_config.kv_cache_groups
    assert groups, "TPURaidenOffloadingConnector: no KV cache groups"
    # The geometry below is derived from the full `block_size`, while a
    # row-compressing spec's page stores block_size // tokens_per_state rows.
    if any(compresses_rows(g.kv_cache_spec) for g in groups):
        raise NotImplementedError(
            "TPURaidenOffloadingConnector does not support attention specs whose "
            "page stores block_size // tokens_per_state rows"
        )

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
            _attention_geometry_key(s) == _attention_geometry_key(spec0)
            for s in attn_specs
        ), "TPURaidenOffloadingConnector: attention groups disagree on geometry"
        # Ensure all groups share the unified pool's padded page size.
        assert all(
            g.kv_cache_spec.page_size_bytes == spec0.page_size_bytes for g in groups
        ), (
            "TPURaidenOffloadingConnector: unified pool groups must share one "
            "padded page size"
        )

    # Shape spec0 with the backend that lays out the plain `Attention` caches,
    # as the runner does (the first backend when there are none).
    model_config = vllm_config.model_config
    kernel_block_size, per_block_shape = _attention_backend_page(
        vllm_config,
        spec0,
        selector_head_size=model_config.get_head_size(),
        use_mla=model_config.use_mla,
        has_sliding_window=False,
    )
    return spec0, kernel_block_size, per_block_shape


def resolve_kernel_geometry(
    vllm_config: VllmConfig, kv_cache_config: KVCacheConfig
) -> tuple[int, tuple[int, ...] | set[tuple[int, ...]], object, int]:
    """Resolve physical TPU kernel geometry:
    (kernel_block_size, per_block_shape, kv_dtype, device_block_size).

    Shared between the scheduler (capacity sizing, sub-hash factor) and worker ranks
    (device view reconstruction) to guarantee exact geometry parity.
    """
    model_geometry = resolve_model_owned_pool_geometry(vllm_config, kv_cache_config)
    if model_geometry is not None:
        return model_geometry
    if has_multi_shapes_kv_caches():
        return _resolve_multi_shapes_kv_geometry(vllm_config, kv_cache_config)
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


def _iter_named_kv_leaves(
    kv_cache_config: KVCacheConfig,
) -> Iterator[tuple[str, FullAttentionSpec]]:
    """Yield `(layer_name, spec)` for each full-attention, non-MLA (K/V)
    layer of `kv_cache_config`."""
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    for name, leaf in iter_kv_cache_config_leaves(kv_cache_config):
        if isinstance(leaf, FullAttentionSpec) and not isinstance(
            leaf, MLAAttentionSpec
        ):
            yield name, leaf


def draft_kv_layer_names(kv_cache_config: KVCacheConfig) -> set[str]:
    """The K/V layers of `kv_cache_config` that `skip_draft_kv` leaves out
    of the host store: the drafter's sliding-window layers
    (`is_draft_kv_leaf`)."""
    return {
        name
        for name, leaf in _iter_named_kv_leaves(kv_cache_config)
        if is_draft_kv_leaf(leaf)
    }


def check_kv_leaves_registered(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
    layer_page_bytes: Mapping[str, int],
) -> None:
    """Assert, for a multi-shape KV cache, that each full-attention (K/V)
    layer of this worker is hashed and that its own array's page holds its
    hashed backend page.

    `layer_page_bytes` maps each layer name to the page bytes of the array
    the runner allocated for it. The runner allocates a K/V layer with the
    backend page of `TpuPlatform._find_dense_attention_backend`, so a hashed
    page from any other backend does not match the layer's array, even when
    another layer's array has its bytes. Single-shape layouts and layouts
    without K/V layers are not checked.
    """
    kv_leaves = list(_iter_named_kv_leaves(kv_cache_config))
    if not kv_leaves or not has_multi_shapes_kv_caches():
        return
    per_block_shapes = resolve_kernel_geometry(vllm_config, kv_cache_config)[1]
    assert isinstance(per_block_shapes, set)
    for name, leaf in kv_leaves:
        shape = multi_shapes_leaf_block_shape(vllm_config, leaf)
        assert shape is not None and shape in per_block_shapes, (
            f"TPURaidenOffloadingConnector: K/V layer {name!r} geometry {shape} "
            f"is not in the hashed shapes {sorted(per_block_shapes)}"
        )
        page_bytes = math.prod(shape[:-1]) * leaf.dtype.itemsize
        assert layer_page_bytes.get(name) == page_bytes, (
            f"TPURaidenOffloadingConnector: K/V layer {name!r} has a "
            f"{layer_page_bytes.get(name)}-byte array page, not the "
            f"{page_bytes}-byte page hashed for it ({shape})"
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
        host_blocks_to_allocate: int,
        controller_address: str,
        rank: int,
        block_major_contract: BlockMajorContract | None = None,
        # This rank's storage-tier config, from
        # `build_worker_storage_backend_config`. Empty registers no storage
        # backend, which is right only when the store has no storage tier:
        # with one, every save needs every worker to write its shard.
        backend_configs: Sequence[object] = (),
        # Register each region as rows of this many bytes instead of whole
        # pages (a host-tier class that keeps a page's leading bytes only).
        row_bytes: int | None = None,
        # Names the registration thread and log lines (a host-tier class).
        label: str = "",
    ):
        import numpy as np
        import torch

        # Set before either branch below starts the registration thread.
        self._backend_configs = list(backend_configs)
        self._label = label
        self._row_bytes = row_bytes

        (kernel_block_size, per_block_shape, kv_dtype, device_block_size) = (
            resolve_kernel_geometry(vllm_config, kv_cache_config)
        )
        assert device_block_size % kernel_block_size == 0
        device_block_size_factor = device_block_size // kernel_block_size

        if row_bytes is not None:
            # Each region as a view of finer rows over its whole storage, at
            # offset 0: row r is bytes [r * row_bytes, (r + 1) * row_bytes).
            assert block_major_contract is None and device_block_size_factor == 1
            assert isinstance(kv_dtype, torch.dtype)
            itemsize = torch.empty(0, dtype=kv_dtype).element_size()
            assert row_bytes % itemsize == 0, (row_bytes, itemsize)
            row_tensors: list[torch.Tensor] = []
            for kv_cache_tensor in kv_caches.tensors:
                int8_view = kv_cache_tensor.tensor
                page = kv_cache_tensor.page_size_bytes
                assert page % row_bytes == 0, (page, row_bytes)
                storage_bytes = int8_view.numel() * int8_view.element_size()
                assert storage_bytes == int8_view.shape[0] * page, (
                    storage_bytes,
                    int8_view.shape[0],
                    page,
                )
                row_tensors.append(
                    torch.empty(0, dtype=kv_dtype, device=int8_view.device)
                    .set_(
                        int8_view.untyped_storage(),
                        0,
                        (storage_bytes // itemsize,),
                        (1,),
                    )
                    .view(storage_bytes // row_bytes, row_bytes // itemsize)
                )
            self._init_registration(
                row_tensors, host_blocks_to_allocate, controller_address, rank
            )
            return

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
                .set_(
                    int8_view.untyped_storage(),
                    0,
                    (storage_bytes // torch.empty(0, dtype=kv_dtype).element_size(),),
                    (1,),
                )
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
            name=f"raiden-offload-register-rank{rank}"
            + (f"-{self._label}" if self._label else ""),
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
                        "controller at %s (%d host kernel blocks%s%s)",
                        self._rank,
                        self._controller_address,
                        self._host_blocks_to_allocate,
                        ", storage tier on" if self._backend_configs else "",
                        f", tier class {self._label}" if self._label else "",
                    )
                    return
                except Exception as exc:
                    if (
                        self._row_bytes is not None
                        and "leading (block) dimension" in str(exc)
                    ):
                        # The installed Raiden refuses a view of finer rows
                        # than the base buffer's. Retrying cannot help; the
                        # class store's registration barrier fails startup.
                        logger.error(
                            "TPURaidenOffloadingConnector: rank %d: the installed "
                            "Raiden refuses the %s class's view of %d-byte rows "
                            "(%s). VLLM_TPU_OFFLOAD_TIER_KEY_ROWS needs a Raiden "
                            "build that accepts a leading dimension that is a "
                            "whole multiple of the base buffer's; startup fails "
                            "at the class store's registration barrier.",
                            self._rank,
                            self._label,
                            self._row_bytes,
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

    def submit_store(self, job_id, device_ptrs, dst_spec) -> bool:
        raise AssertionError(
            "TPURaidenOffloadingConnector: submit_store reached a worker; "
            "transfers are controller-driven and jobs must be stripped scheduler-side"
        )

    def submit_load(self, job_id, src_spec, device_ptrs, expedited=False) -> bool:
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
        self.skip_draft_kv = parse_skip_draft_kv(self.extra_config)
        if self.skip_draft_kv:
            if vllm_config.speculative_config is None:
                raise ValueError(
                    "TPURaidenOffloadingConnector: skip_draft_kv needs a "
                    "speculative drafter (--speculative-config)"
                )
            # The planned bytes per block cover one group's allocation, while
            # the drafter's pages are summed over every group; the two agree
            # only with a single group.
            if len(kv_cache_config.kv_cache_groups) != 1:
                raise ValueError(
                    "TPURaidenOffloadingConnector: skip_draft_kv needs a single "
                    "KV cache group (--disable-hybrid-kv-cache-manager), got "
                    f"{len(kv_cache_config.kv_cache_groups)}"
                )
            if all_ranks_kv_bytes_per_block() is None:
                raise ValueError(
                    "TPURaidenOffloadingConnector: skip_draft_kv needs the "
                    "per-worker KV bytes per block recorded before the spec "
                    "is built"
                )
            draft_bytes = all_ranks_draft_kv_bytes_per_block()
            if not draft_bytes:
                raise ValueError(
                    "TPURaidenOffloadingConnector: skip_draft_kv found no "
                    "sliding-window drafter K/V layers (KVCacheSpec.is_draft) "
                    "in the recorded KV cache specs"
                )
            bytes_per_block_all_ranks -= draft_bytes
        assert bytes_per_block_all_ranks > 0
        # What one worker moves per sub-block (`max_inflight_*_mib`).
        self._sub_block_bytes = bytes_per_block_all_ranks // (
            self.world_size * self.device_block_size_factor
        )
        self.bytes_per_block_all_ranks = bytes_per_block_all_ranks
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

        # Block-major HBM staging for multi-shape KV (`raiden_staging`): each
        # block moves as one DMA of a staging row instead of one per array.
        self.staging_blocks = parse_staging_blocks(self.extra_config)
        # Optional host-store tuning keys (`HostStoreTuning`), all off by default.
        self.host_store = HostStoreTuning.from_extra_config(self.extra_config)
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
        speculative_config = vllm_config.speculative_config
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
            kv_leaf_counts=(
                multi_shapes_kv_leaf_counts(vllm_config)
                if is_multi_shapes_geometry(per_block_shape)
                else ()
            ),
            drafter_model=(
                None
                if speculative_config is None
                else (speculative_config.model, speculative_config.revision)
            ),
            skip_draft_kv=self.skip_draft_kv,
            staged_rows=self.staging_blocks > 0,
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
        self.dp_rank = vllm_config.parallel_config.data_parallel_index
        self._dp_rank_local = dp_rank_local
        self._controller_port_base = int(
            self.extra_config.get("raiden_controller_port", _DEFAULT_CONTROLLER_PORT)
        )
        self.raiden_controller_port = dp_rank_local + self._controller_port_base
        if not envs.VLLM_TPU_OFFLOAD_TIER_CLASSES and isinstance(
            self.raiden_controller_port, int
        ):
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
                    self._controller_port_base,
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

        # Host tier in size classes (VLLM_TPU_OFFLOAD_TIER_CLASSES): None when off.
        self.tier_plan: TierPlan | None = None
        if envs.VLLM_TPU_OFFLOAD_TIER_CLASSES:
            self.tier_plan = self._build_tier_plan(
                config, vllm_config, int(cpu_bytes_to_use)
            )
        elif envs.VLLM_TPU_OFFLOAD_TIER_KEY_ROWS:
            raise ValueError(
                "TPURaidenOffloadingConnector: VLLM_TPU_OFFLOAD_TIER_KEY_ROWS is a "
                "mode of the host tier classes and needs "
                "VLLM_TPU_OFFLOAD_TIER_CLASSES=1"
            )

        self._manager: OffloadingManager | None = None
        self._worker: OffloadingWorker | None = None

    # -- host tier classes (offload/tier_classes.py) ---------------------------

    def _build_tier_plan(
        self, config: OffloadingConfig, vllm_config: VllmConfig, budget: int
    ) -> TierPlan:
        """The classes from every worker's own plan, refused outside the local
        DRAM tier and outside the served geometry. A shared-memory host pool
        is refused before this, with the flag or without."""
        from vllm_torchtpu.offload.model_hooks import get_offload_hooks
        from vllm_torchtpu.offload.tier_classes import (
            build_tier_plan,
            check_served_plan,
        )

        hooks = get_offload_hooks(vllm_config)
        refused = []
        if self.global_registry_address:
            refused.append("a global registry (global_registry_address)")
        if self.kv_pool_group:
            refused.append("a peer store group (kv_pool_group)")
        if self.storage_config is not None:
            refused.append("a storage tier (raiden_storage_path / RAIDEN_STORAGE_PATH)")
        if self.block_major_contract is not None:
            refused.append("the block-major pool (VLLM_TPU_BLOCK_MAJOR_KV)")
        if self.staging_blocks:
            refused.append("staged offload (staging_blocks)")
        if hooks is None:
            refused.append(
                f"model {vllm_config.model_config.architecture!r} "
                "(no registered offload hooks)"
            )
        if refused:
            raise ValueError(
                "TPURaidenOffloadingConnector: VLLM_TPU_OFFLOAD_TIER_CLASSES serves "
                "the local host DRAM tier only; refused with " + ", ".join(refused)
            )
        worker_configs = recorded_worker_kv_cache_configs()
        if worker_configs is None:
            raise ValueError(
                "TPURaidenOffloadingConnector: VLLM_TPU_OFFLOAD_TIER_CLASSES needs the "
                "per-worker KV cache configs, which were not recorded before the "
                "spec was built"
            )
        key_row_bytes = None
        merged_key_row_bytes = self._merged_key_row_bytes(vllm_config)
        if merged_key_row_bytes is None and envs.VLLM_TPU_OFFLOAD_TIER_KEY_ROWS:
            key_row_bytes = self._compressed_key_live_bytes(vllm_config)
        assert hooks is not None
        plan = build_tier_plan(
            worker_configs,
            [group.group_id for group in config.groups],
            hooks.tier_group_kind,
            budget,
            envs.VLLM_TPU_OFFLOAD_TIER_CLASS_RATIO,
            key_row_bytes=key_row_bytes,
            merged_key_row_bytes=merged_key_row_bytes,
        )
        check_served_plan(plan)
        refuse_ephemeral_ports(
            [
                self._controller_port_base
                + self._dp_rank_local * len(plan.classes)
                + c.index
                for c in plan.classes
            ]
        )
        logger.info(
            "TPURaidenOffloadingConnector: host tier classes, budget %d B, ratio "
            "%.2f (%d token-blocks, %d checkpoints): %s",
            budget,
            plan.ratio,
            plan.token_blocks,
            plan.checkpoints,
            plan.describe(),
        )
        return plan

    @staticmethod
    def _compressed_key_live_bytes(vllm_config: VllmConfig) -> int:
        from vllm_torchtpu.offload.model_hooks import get_offload_hooks

        hooks = get_offload_hooks(vllm_config)
        assert hooks is not None
        return hooks.compressed_key_live_bytes(vllm_config)

    @staticmethod
    def _merged_key_row_bytes(vllm_config: VllmConfig) -> int | None:
        """Bytes of one block's merged compressed keys (one key-region column), or
        None when this engine does not merge them."""
        from vllm_torchtpu.offload.model_hooks import get_offload_hooks

        hooks = get_offload_hooks(vllm_config)
        if hooks is None:
            return None
        return hooks.merged_key_row_bytes(vllm_config)

    def tier_controller_port(self, tier_class: TierClass) -> int:
        """Controller port of a class's store: one block of ports per local DP rank."""
        assert self.tier_plan is not None
        return (
            self._controller_port_base
            + self._dp_rank_local * len(self.tier_plan.classes)
            + tier_class.index
        )

    def build_tier_manager(
        self,
        stores: Sequence[Any] | None = None,
        store_types: Any = None,
    ) -> TieredOffloadingManager:
        """One manager per class (stores injected by tests), under one composite."""
        from vllm_torchtpu.offload.slru import (
            normalize_evict_policy,
            validate_probation_frac,
        )
        from vllm_torchtpu.offload.tier_classes import TieredOffloadingManager

        policy = normalize_evict_policy(envs.VLLM_TPU_OFFLOAD_TIER_EVICT_POLICY)
        probation_frac: float | None = None
        if policy in ("slru", "slru_all"):
            probation_frac = validate_probation_frac(
                envs.VLLM_TPU_OFFLOAD_TIER_SLRU_PROBATION_FRAC
            )

        plan = self.tier_plan
        assert plan is not None
        factor = self.device_block_size_factor
        managers = []
        for tier_class in plan.classes:
            capacity = plan.capacity(tier_class)
            use_slru = policy == "slru_all" or (
                policy == "slru" and not tier_class.per_checkpoint
            )
            managers.append(
                RaidenOffloadingManager(
                    kernel_physical_blocks_capacity=capacity * factor,
                    offload_logical_blocks_capacity=capacity,
                    device_block_size_factor=factor,
                    world_size=tier_class.num_workers,
                    raiden_controller_port=self.tier_controller_port(tier_class),
                    raiden_job_name=f"{self.raiden_job_name}-{tier_class.name}",
                    store_server_ip=self.store_server_ip,
                    key_namespace=self.key_namespace,
                    dp_rank=self.dp_rank,
                    device_row_stride=tier_class.rows_per_page,
                    device_row_offset=tier_class.row_offset,
                    track_held=True,
                    slru_probation_frac=probation_frac if use_slru else None,
                    slru_promote_hits=2 if tier_class.per_checkpoint else 1,
                    store=None if stores is None else stores[tier_class.index],
                    store_types=store_types,
                )
            )
        return TieredOffloadingManager(plan, managers)

    def _tier_worker(self, kv_caches: CanonicalKVCaches) -> OffloadingWorker:
        """A class worker for every class this worker has regions for."""
        from vllm.distributed import parallel_state
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
            get_offloading_group_ids,
        )

        from vllm_torchtpu.offload.tier_classes import (
            TieredStoreOffloadingWorker,
            class_kv_caches,
            worker_group_regions,
        )

        plan = self.tier_plan
        assert plan is not None
        rank = parallel_state.get_world_group().rank_in_group
        refs_by_gid = dict(
            zip(
                get_offloading_group_ids(self.kv_cache_config),
                kv_caches.group_data_refs,
                strict=True,
            )
        )
        workers: dict[str, RaidenStoreOffloadingWorker] = {}
        for tier_class in plan.classes:
            indices = sorted(
                {ref.tensor_idx for g in tier_class.groups for ref in refs_by_gid[g]}
            )
            own = tuple(
                sorted(
                    {
                        region
                        for g in tier_class.groups
                        for region in worker_group_regions(self.kv_cache_config, g)
                    }
                )
            )
            # register_kv_caches orders the tensors by region index.
            assert tuple(indices) == own, (tier_class.name, indices, own)
            if not own:
                continue
            assert own in tier_class.worker_regions, (
                f"host tier class {tier_class.name}: rank {rank} uses regions {own}, "
                f"which no recorded worker config plans ({tier_class.worker_regions})"
            )
            port = self.tier_controller_port(tier_class)
            class_caches = class_kv_caches(kv_caches, indices)
            row_bytes = (
                tier_class.row_bytes
                if tier_class.rows_per_page > 1 or tier_class.mirror
                else None
            )
            workers[tier_class.name] = RaidenStoreOffloadingWorker(
                class_caches,
                vllm_config=self.vllm_config,
                kv_cache_config=self.kv_cache_config,
                host_blocks_to_allocate=plan.capacity(tier_class)
                * self.device_block_size_factor,
                controller_address=f"{self.store_server_ip or '127.0.0.1'}:{port}",
                rank=rank,
                row_bytes=row_bytes,
                label=tier_class.name,
            )
        logger.info(
            "TPURaidenOffloadingConnector: rank %d registers host tier classes %s",
            rank,
            {name: len(w._device_tensors) for name, w in workers.items()},
        )
        return TieredStoreOffloadingWorker(workers)

    def get_manager(self) -> OffloadingManager:
        if self._manager is None and self.tier_plan is not None:
            self._manager = self.build_tier_manager()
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
            from vllm_torchtpu.offload.slru import (
                normalize_evict_policy,
                validate_probation_frac,
            )

            evict_policy = normalize_evict_policy(
                envs.VLLM_TPU_OFFLOAD_TIER_EVICT_POLICY
            )
            slru_frac = (
                validate_probation_frac(envs.VLLM_TPU_OFFLOAD_TIER_SLRU_PROBATION_FRAC)
                if evict_policy in ("slru", "slru_all")
                else None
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
                dp_rank=self.dp_rank,
                host_order_dma=self.host_store.host_order_dma,
                lru_refresh_on_store=self.host_store.lru_refresh >= 1,
                max_inflight_load_sub_blocks=self._sub_blocks(
                    self.host_store.max_inflight_load_mib
                ),
                max_inflight_store_sub_blocks=self._sub_blocks(
                    self.host_store.max_inflight_store_mib
                ),
                max_inflight_load_runs=self.host_store.max_inflight_load_runs,
                slru_probation_frac=slru_frac,
            )
        return self._manager

    def _sub_blocks(self, mib: int) -> int:
        """`mib` MiB of one worker's offloaded KV in sub-blocks (0 stays 0)."""
        if mib <= 0:
            return 0
        return max(1, (mib << 20) // max(self._sub_block_bytes, 1))

    def get_worker(self, kv_caches: CanonicalKVCaches) -> OffloadingWorker:
        if self._worker is None and self.tier_plan is not None:
            self._worker = self._tier_worker(kv_caches)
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
            controller_address = (
                f"{self.store_server_ip or '127.0.0.1'}:{self.raiden_controller_port}"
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
                host_blocks_to_allocate=self.kernel_physical_blocks_capacity,
                controller_address=controller_address,
                rank=rank,
                block_major_contract=self.block_major_contract,
                backend_configs=backend_configs,
            )
        return self._worker
