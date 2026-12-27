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

import atexit
import collections
import enum
import hashlib
import itertools
import math
import os
import shutil
import socket
import subprocess
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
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
    parse_gate_last_use,
    parse_load_rows,
    parse_load_stats_interval,
    parse_same_step_ack,
    parse_sched_finish,
    parse_side_channel,
    parse_staging_blocks,
    parse_store_reserve_rows,
    parse_urgent_borrow_load_rows,
    validate_urgent_borrow_load_rows,
    validate_load_rows,
    validate_store_reserve_rows,
)
from vllm_torchtpu.platforms.pp_validation import staging_sched_finish

if TYPE_CHECKING:
    import torch

logger = init_logger(__name__)

# Keys in `count_resident_prefix`'s first probe; each later probe doubles it.
_RESIDENT_PROBE_FIRST_BATCH = 4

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


_AUTO_GLOBAL_REGISTRY_PREFIX = "auto"
_DEFAULT_AUTO_REGISTRY_PORT = 48600
_AUTO_REGISTRY_PROCS: dict[int, subprocess.Popen[Any]] = {}


def _parse_auto_registry_port(addr: str) -> int | None:
    """Return TCP port when ``addr`` is ``"auto"`` or ``"auto:<port>"``, else None."""
    s = addr.strip()
    if s == _AUTO_GLOBAL_REGISTRY_PREFIX:
        return _DEFAULT_AUTO_REGISTRY_PORT
    if s.startswith(f"{_AUTO_GLOBAL_REGISTRY_PREFIX}:"):
        raw_port = s.split(":", 1)[1].strip()
        try:
            port = int(raw_port)
        except ValueError as exc:
            raise ValueError(
                f"Invalid auto global_registry_address {addr!r}: port must be an integer"
            ) from exc
        if not (1 <= port <= 65535):
            raise ValueError(
                f"Invalid auto global_registry_address {addr!r}: port {port} out of 1..65535"
            )
        return port
    return None


def _tcp_port_open(host: str, port: int, timeout_s: float = 0.2) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def _find_global_registry_binary() -> str:
    # Prefer the binary bundled with the installed tpu_sync wheel so an
    # upgraded wheel never pairs with a stale /usr/local/bin binary from the
    # base image. Fall back to PATH only if the wheel does not ship one.
    try:
        import tpu_sync  # type: ignore[import-not-found]

        pkg_dirs: list[str] = []
        pkg_file = getattr(tpu_sync, "__file__", None)
        if pkg_file:
            pkg_dirs.append(os.path.dirname(pkg_file))
        for p in getattr(tpu_sync, "__path__", ()) or ():
            if p and p not in pkg_dirs:
                pkg_dirs.append(str(p))
        for pkg_dir in pkg_dirs:
            for rel in (
                ("kv_cache_offload", "global_registry", "global_registry_server"),
                ("kv_cache", "global_registry", "global_registry_server"),
            ):
                candidate = os.path.join(pkg_dir, *rel)
                if os.path.isfile(candidate):
                    if not os.access(candidate, os.X_OK):
                        try:
                            os.chmod(candidate, os.stat(candidate).st_mode | 0o111)
                        except OSError:
                            pass
                    if os.access(candidate, os.X_OK):
                        return candidate
    except Exception:
        pass
    found = shutil.which("global_registry_server")
    if found:
        return found
    raise RuntimeError(
        "TPURaidenOffloadingConnector: cannot find global_registry_server "
        "inside tpu_sync/{kv_cache_offload,kv_cache}/global_registry/ or on PATH"
    )


def _terminate_auto_registries() -> None:
    for proc in list(_AUTO_REGISTRY_PROCS.values()):
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
    _AUTO_REGISTRY_PROCS.clear()


atexit.register(_terminate_auto_registries)


def _ensure_local_global_registry(
    addr: str,
    *,
    host: str = "127.0.0.1",
    ready_timeout_s: float = 10.0,
    binary: str | None = None,
) -> str:
    """Resolve ``"auto"`` / ``"auto:<port>"`` by ensuring a local
    ``global_registry_server`` listens on ``port`` and returning ``<host>:<port>``.

    Idempotent: if ``127.0.0.1:<port>`` is already accepting connections, reuses it
    without spawning a duplicate process.
    """
    port = _parse_auto_registry_port(addr)
    if port is None:
        return addr
    target_host = host.strip() or "127.0.0.1"
    if _tcp_port_open("127.0.0.1", port):
        resolved = _host_port(target_host, port)
        logger.info(
            "TPURaidenOffloadingConnector: reusing running local global_registry_server at %s",
            resolved,
        )
        return resolved

    reg_bin = binary or _find_global_registry_binary()
    log_dir = os.environ.get("CDK_OUTPUT_DIR") or "/tmp"
    log_path = os.path.join(log_dir, f"xpart_global_registry_{port}.log")
    try:
        log_fh = open(log_path, "ab")
    except OSError:
        log_path = f"/tmp/xpart_global_registry_{port}.log"
        log_fh = open(log_path, "ab")
    try:
        proc = subprocess.Popen(
            [reg_bin, f"--port={port}"],
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    finally:
        log_fh.close()
    _AUTO_REGISTRY_PROCS[port] = proc

    deadline = time.monotonic() + ready_timeout_s
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            _AUTO_REGISTRY_PROCS.pop(port, None)
            tail = ""
            try:
                with open(log_path, "rb") as rf:
                    tail = rf.read()[-1024:].decode("utf-8", errors="replace")
            except OSError:
                pass
            raise RuntimeError(
                f"TPURaidenOffloadingConnector: local global_registry_server ({reg_bin} --port={port}) "
                f"exited early with rc={rc}; log ({log_path}): {tail!r}"
            )
        if _tcp_port_open("127.0.0.1", port):
            resolved = _host_port(target_host, port)
            logger.info(
                "TPURaidenOffloadingConnector: started local global_registry_server "
                "(pid=%d, bin=%s, log=%s) at %s",
                proc.pid,
                reg_bin,
                log_path,
                resolved,
            )
            return resolved
        time.sleep(0.05)

    if proc.poll() is None:
        proc.terminate()
    _AUTO_REGISTRY_PROCS.pop(port, None)
    raise RuntimeError(
        f"TPURaidenOffloadingConnector: local global_registry_server ({reg_bin} --port={port}) "
        f"did not listen within {ready_timeout_s:.1f}s (log: {log_path})"
    )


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
_max_rank_kv_bytes_per_block: int | None = None
_max_rank_non_draft_kv_bytes_per_block: int | None = None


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
    global _max_rank_kv_bytes_per_block, _max_rank_non_draft_kv_bytes_per_block
    per_rank_all = [_worker_kv_bytes_per_block(cfg) for cfg in kv_cache_configs]
    per_rank_draft = [_worker_draft_kv_bytes_per_block(cfg) for cfg in kv_cache_configs]
    total = sum(per_rank_all)
    _all_ranks_kv_bytes_per_block = total
    _all_ranks_draft_kv_bytes_per_block = sum(per_rank_draft)
    _max_rank_kv_bytes_per_block = max(per_rank_all, default=0)
    _max_rank_non_draft_kv_bytes_per_block = max(
        (max(0, a - d) for a, d in zip(per_rank_all, per_rank_draft)),
        default=0,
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
        remote_keys: int = 0,
    ):
        self.keys = keys
        self.pinned = pinned
        # Loads only: the host block of each sub-hash of `keys` (expanded, in
        # order), -1 for one not in the local host pool; None if unknown.
        self.host_block_ids = host_block_ids
        # Loads only: how many of `keys` read at least one sub-hash from a
        # peer or the storage tier (read_remote) rather than this store.
        self.remote_keys = remote_keys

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
    # TPU_RAIDEN_LOSS_TRACE: key -> (last event, monotonic time); None when off.
    _key_events: dict | None = None
    _key_refreshed: dict | None = None
    _key_stored_at: dict | None = None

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

        # Exclusive restore (connector key `exclusive_restore`): once a staged
        # load's base job finished, evict the local host entries it read, so
        # the host tier holds no copy of a chunk HBM holds. Off by default.
        self._excl = False
        self._excl_deferred: dict[int, list[bytes]] = {}
        self._excl_counts = {"calls": 0, "asked": 0, "evicted": 0, "abandoned": 0}
        self._excl_kept_dlf = 0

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
            peer = sum(
                1
                for b in remote_slices.values()
                if b.status == self._block_status.REMOTE
            )
            self._l3_count("lookup_remote_keys", 1)
            self._l3_count("lookup_peer_sub", peer)
            self._l3_count("lookup_storage_sub", len(remote_slices) - peer)
        return LookupResult.HIT

    def _l3_count(self, name: str, n: int) -> None:
        """Accumulate peer/storage-tier (L3) read counters for periodic logging."""
        if not n:
            return
        if self._l3_stats is None:
            self._l3_stats = collections.Counter()
        self._l3_stats[name] += n

    def _maybe_log_l3(self, interval_s: float = 30.0) -> None:
        """Emit one cumulative line per interval once any L3 counter moved."""
        if not self._l3_stats:
            return
        now = time.monotonic()
        if self._l3_last_log is not None and now - self._l3_last_log < interval_s:
            return
        self._l3_last_log = now
        logger.info(
            "KV remote (peer/L3) reads: %s",
            " ".join(f"{k}={v}" for k, v in sorted(self._l3_stats.items())),
        )

    def count_resident_prefix(self, keys: Iterable[OffloadKey]) -> int:
        """Number of leading `keys` whose bytes are (or are being saved) on host.

        For admission ranking only (`ExternalPrefixProbe`): unpinned probes,
        so it leaves no pins, no LRU reorder and no per-request state. A save
        in flight counts as resident, as `lookup` would answer HIT_PENDING.
        Peer and storage-tier entries are not counted.

        `keys` is consumed in doubling batches up to the first miss, so a
        lazy iterable of a long cold prompt costs a few keys, not all of them.
        """
        it = iter(keys)
        host = (self._block_status.HOST, self._block_status.HOST_AND_HBM)
        hbm = self._block_status.HBM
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

    def _resident_matches(self, key: OffloadKey) -> list | None:
        """`key`'s probe matches when its whole sub-hash chain is
        host- or cluster-resident (HOST/HOST_AND_HBM/REMOTE), else None:
        what `prepare_store` skips."""
        resident_statuses = (
            self._block_status.HOST,
            self._block_status.HOST_AND_HBM,
            self._block_status.REMOTE,
        )
        sub_hashes = self._sub_hashes(key)
        matches = self._probe(sub_hashes)
        if len(matches) == len(sub_hashes) and all(
            block.status in resident_statuses for _, block in matches
        ):
            return matches
        return None

    def keys_to_store(self, keys: Sequence[OffloadKey]) -> set[OffloadKey]:
        """The `keys` `prepare_store` would save now. Unpinned probes, so it
        refreshes nothing, unlike `prepare_store`'s refresh of resident keys."""
        return {
            key
            for key in keys
            if key not in self._inflight_store_keys
            and self._resident_matches(key) is None
        }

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

    def _is_key_host_resident(
        self, sub_hashes: list[bytes], key_idx: int, factor: int
    ) -> bool:
        lo = key_idx * factor
        hi = lo + factor
        matched = self._probe(sub_hashes[lo:hi])
        if len(matched) < factor:
            return False
        host = (self._block_status.HOST, self._block_status.HOST_AND_HBM)
        return all(block.status in host for _, block in matched)

    def _pin_host_run(
        self, sub_hashes: list[bytes], start_sub_idx: int
    ) -> list[bytes]:
        host = (self._block_status.HOST, self._block_status.HOST_AND_HBM)
        held: list[bytes] = []
        stop = False
        for sub_hash, block in self._store.lookup(sub_hashes[start_sub_idx:]):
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
        return held

    def _find_first_host_key(
        self, sub_hashes: list[bytes], start_key_idx: int, n_keys: int, factor: int
    ) -> int | None:
        """Locate the first host-resident key in `[start_key_idx, n_keys)` using
        bounded unpinned (`pin_found=False`) probes (coarse stride + binary
        backtrack, <= ~21 tiny probes even on 100k+ token prompts)."""
        if start_key_idx >= n_keys:
            return None
        remaining = n_keys - start_key_idx
        stride = max(1, remaining // 16)
        prev_miss = start_key_idx - 1
        hit_idx: int | None = None
        probe_indices = list(range(start_key_idx, n_keys, stride))
        if probe_indices[-1] != n_keys - 1:
            probe_indices.append(n_keys - 1)
        for p in probe_indices:
            if self._is_key_host_resident(sub_hashes, p, factor):
                hit_idx = p
                break
            prev_miss = p
        if hit_idx is None:
            return None
        lo = prev_miss + 1
        hi = hit_idx
        while lo < hi:
            mid = (lo + hi) // 2
            if self._is_key_host_resident(sub_hashes, mid, factor):
                hi = mid
            else:
                lo = mid + 1
        return lo

    def refresh_resident(
        self,
        keys: Sequence[OffloadKey],
        skip_leading_absent: bool = False,
        host_start_idx: int = 0,
    ) -> int:
        """Move the host-resident leading run of `keys` to the LRU's MRU end.

        One pinned lookup over the chain's sub-hashes (it stops at the first
        one that is not resident, which is also where a prefix lookup would
        stop), then one release in reverse, so the chain head is released
        last and is the last of the chain to be evicted: without it the head,
        stored first and then served from HBM where the host is never asked,
        ages out first and strands the rest of the chain behind a miss.
        Entries a store or load holds keep their pins (the lookup's pin is
        handed straight back); storage-tier and peer entries hold no pin and
        are not released, as in `touch`.

        With `skip_leading_absent=True` (used under `exclusive_host_tier`),
        leading keys that live exclusively in HBM (`NOT_FOUND` in the host
        store) do not abort the refresh: after refreshing any prefix starting
        at index 0, we jump directly to `host_start_idx` (the request's HBM
        prefix boundary) or locate the first host-resident suffix run via
        bounded unpinned probes, then release suffix-first and head-last so
        earlier blocks always end up freshest in LRU. Returns entries refreshed.
        """
        if not keys:
            return 0
        key_list = list(keys)
        factor = max(self._device_block_size_factor, 1)
        sub_hashes = self._expand_keys(key_list)
        head_held = self._pin_host_run(sub_hashes, 0)
        tail_held: list[bytes] = []
        tail_start_key = 0
        if skip_leading_absent:
            n_keys = len(key_list)
            head_keys = len(head_held) // factor
            if head_keys < n_keys:
                hint = max(0, int(host_start_idx))
                if head_keys < hint < n_keys:
                    tail_held = self._pin_host_run(sub_hashes, hint * factor)
                    if tail_held:
                        tail_start_key = hint
                if not head_held and not tail_held:
                    found_key = self._find_first_host_key(
                        sub_hashes, 1, n_keys, factor
                    )
                    if found_key is not None:
                        tail_held = self._pin_host_run(sub_hashes, found_key * factor)
                        if tail_held:
                            tail_start_key = found_key
        # Release tail run first, then head run last so earlier blocks (chain
        # head / host-run head) land at the MRU end and are evicted last.
        if tail_held:
            self._store.release(tail_held[::-1])
        if head_held:
            self._store.release(head_held[::-1])
        total_refreshed = len(head_held) + len(tail_held)
        if total_refreshed and self._key_refreshed is not None:
            now = time.monotonic()
            if tail_held:
                tail_n = len(tail_held) // factor
                for key in key_list[tail_start_key : tail_start_key + tail_n]:
                    self._key_refreshed[key] = now
            if head_held:
                for key in key_list[: len(head_held) // factor]:
                    self._key_refreshed[key] = now
        stats = self._stats
        if stats is not None:
            stats["refreshed_entries"] += total_refreshed
        return total_refreshed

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
        factor = self._device_block_size_factor
        return RaidenLoadStoreSpec(
            keys,
            host_block_ids=[host_block_of.get(sub_hash, -1) for sub_hash in sub_hashes],
            remote_keys=sum(
                any(h in remote_slices for h in sub_hashes[i * factor : (i + 1) * factor])
                for i in range(len(keys))
            )
            if remote_slices
            else 0,
        )

    # Also poll the load status while any read_remote is in flight: tpu_sync
    # reports ~20-30% of read_remote() completions on poll_load_status()
    # instead of poll_remote_read_status() for both cross-partition and
    # Prefill L3 reads (confirmed on W6_C128 j-aa6b51a9, where skipping
    # poll_load_status once has_loads dropped to False deadlocked 6541/8192
    # staging rows permanently).
    _poll_loads_with_remote: bool = True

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

    def explain_missing(
        self, key: OffloadKey
    ) -> tuple[str, float, float, float]:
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
        keys_to_store: list[OffloadKey] = []
        resident_keys: list[OffloadKey] = []
        for key in keys:
            if key in self._inflight_store_keys:
                continue
            matches = self._resident_matches(key)
            if matches is not None:
                if all(
                    block.status != self._block_status.REMOTE for _, block in matches
                ):
                    resident_keys.append(key)
                continue
            keys_to_store.append(key)
        stats = self._stats
        if stats is not None:
            stats["store_keys_offered"] += len(keys)
            stats["store_keys_resident"] += len(resident_keys)
            stats["store_keys_new"] += len(keys_to_store)
        if self._lru_refresh_on_store and resident_keys:
            # The store skips these, and nothing else refreshes them while HBM
            # serves the chain; this flush is the last look before HBM evicts it.
            self.refresh_resident(resident_keys)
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
        """Callback invoked by Raiden C++ store upon host LRU cache eviction."""
        with self._eviction_lock:
            for sub_hash in evicted_hashes:
                parsed = self._sub_hash_to_offload_key(sub_hash)
                if parsed is None:
                    continue
                key, sub_idx = parsed
                self._trace((key,), "evicted")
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
        self, job_id: int, keys: list[OffloadKey], device_block_ids: list[int]
    ) -> None:
        """Admit and launch a store job, as pieces when saves are paced."""
        if self._max_inflight_stores <= 0 or not keys:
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
        # Device-block order: the store hands out host blocks in insert order,
        # so a run of consecutive device blocks lands on consecutive host
        # blocks and moves as one copy (see `_dma_order`).
        if keys:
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
            self._trace(held_keys, "skipped_live_load")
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

        `host_block_ids` (from the spec `prepare_load` returned) orders the
        local transfer for `_dma_order`."""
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
                self._load_stats.add_submitted(
                    dst_device_ids_for_local, local_host_ids
                )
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
            self._trace(admission.keys, "stored" if success else "store_failed")
            if self._stats is not None:
                self._stats["store_jobs_ok" if success else "store_jobs_failed"] += 1
            self._finished.append(
                FinishedJob(
                    job_id=admission.job_id, op=AdmissionOp.STORE, success=success
                )
            )
        else:
            if admission.failed:
                self._mark_unloadable(admission)
            elif success and self._excl:
                # The bytes reached the staging rows; the base job's verdict
                # (`excl_resolve`) decides whether the host copy goes. Peer and
                # storage reads left no local entry to evict.
                self._excl_deferred[admission.job_id] = [
                    h for h in admission.sub_hashes if h not in admission.remote_sub_hashes
                ]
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

    # -- exclusive restore --------------------------------------------------

    def set_exclusive_restore(self, on: bool) -> None:
        """Evict a landed load's local host entries once its base job resolves
        (`excl_resolve`). Refuses a store without `evict`."""
        if on and not hasattr(self._store, "evict"):
            raise ValueError(
                "TPURaidenOffloadingConnector: exclusive_restore needs a Raiden "
                "build whose KVCacheStore has evict(); this one does not"
            )
        self._excl = bool(on)

    def excl_resolve(self, job_id: int, success: bool) -> None:
        """A load part's base job ended: evict its host entries on success; on
        failure keep them, so the retry reloads the prefix."""
        local = self._excl_deferred.pop(job_id, None)
        if local is None:
            return
        if success:
            self._excl_evict(local)
        else:
            self._excl_counts["abandoned"] += len(local)

    def excl_keep(self, job_id: int) -> None:
        """Selective exclusive restore: a DLF-marked load succeeded; keep its
        host entries resident in DRAM instead of evicting them, eliminating
        immediate DRAM->HBM->evict->urgent-writeback ping-pong."""
        local = self._excl_deferred.pop(job_id, None)
        if local is None:
            return
        self._excl_kept_dlf += len(local)

    def excl_kept_dlf(self) -> int:
        """Host entries kept in DRAM for DLF-marked loads (selective restore)."""
        return self._excl_kept_dlf

    def _excl_evict(self, sub_hashes: list[bytes]) -> None:
        if not sub_hashes:
            return
        # Not under _eviction_lock: the store fires the eviction callback,
        # which takes it, before evict returns. A pinned entry (another
        # request's prepare_load) is skipped by the store: asked - evicted.
        evicted = int(self._store.evict(list(sub_hashes)))
        c = self._excl_counts
        c["calls"] += 1
        c["asked"] += len(sub_hashes)
        c["evicted"] += evicted

    def excl_stats(self) -> dict[str, int]:
        """Exclusive-restore counters and the loads awaiting their verdict."""
        return dict(self._excl_counts, pending=len(self._excl_deferred))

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
        results: list[tuple[str, list[bytes], list[bytes]]] = []
        if has_stores:
            # Save polls carry two extra lists that annotate why a REMOTE save
            # failed; a hash in either is already in `failed`, and both are
            # empty for the local saves this connector issues.
            done, failed, _pending, _existing, _unregistered = (
                self._store.poll_save_status()
            )
            results.append(("store", done, failed))
        if has_loads or (has_remote and self._poll_loads_with_remote):
            # A read_remote completion may be reported on the load poll
            # instead of the remote-read poll (about 20-30% of them, confirmed
            # on both cross-partition probe j-7eaba5f6 and Prefill L3 W6_C128
            # j-aa6b51a9): poll both whenever a remote read is out, so a pure
            # remote job cannot wait forever on the poll that never names it.
            # A hash is resolved by whichever poll reports it first.
            done, failed, _pending = self._store.poll_load_status()
            self._inflight_loads.difference_update(done)
            self._inflight_loads.difference_update(failed)
            if self._inflight_run_starts:
                self._inflight_run_starts.difference_update(done)
                self._inflight_run_starts.difference_update(failed)
            results.append(("load", done, failed))
        if has_remote:
            done, failed, _pending = self._store.poll_remote_read_status()
            results.append(("remote", done, failed))
        # Keyed by job_id: a mixed batch whose last hashes resolve in the
        # same poll (some done, some failed) must finalize exactly once.
        newly_terminal: dict[int, Admission] = {}
        for poll_src, done, failed in results:
            for sub_hash in failed:
                admission = self._hash_to_admission.get(sub_hash)
                if admission is None:
                    continue
                was_pending = sub_hash in admission.pending
                admission.failed = True
                admission.failed_sub_hashes.append(sub_hash)
                admission.pending.discard(sub_hash)
                if was_pending and sub_hash in admission.remote_sub_hashes:
                    self._l3_count("read_remote_failed_sub", 1)
                    if poll_src == "load":
                        self._l3_count("read_remote_via_load_poll_sub", 1)
                if not admission.pending:
                    newly_terminal[admission.job_id] = admission
            for sub_hash in done:
                admission = self._hash_to_admission.get(sub_hash)
                if admission is None:
                    continue
                was_pending = sub_hash in admission.pending
                if sub_hash not in admission.remote_sub_hashes:
                    # A save or a local load that landed spends the pin the
                    # job was holding for that sub-hash.
                    admission.consumed_sub_hashes.add(sub_hash)
                elif was_pending:
                    self._l3_count("read_remote_done_sub", 1)
                    if poll_src == "load":
                        self._l3_count("read_remote_via_load_poll_sub", 1)
                admission.pending.discard(sub_hash)
                if not admission.pending:
                    newly_terminal[admission.job_id] = admission
        self._maybe_log_l3()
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
    partitioned: int = 0,
    gathered_draft: bool = False,
    ranks_per_partition: int = 1,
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
    if partitioned:
        # Partitioned offload (one store per kv_rank_partitions owner): a
        # host block is one rank's whole page, not one of world_size shards.
        # No partition index: the pages are rank-independent.
        material_fields += ("tpu-raiden-offload-ns8-partitioned",)
        if gathered_draft:
            # Each row also holds every rank's share of the block's draft
            # pages (`gathered_draft`), a second array of the store.
            material_fields += ("tpu-raiden-offload-ns10-gathered-draft",)
        if ranks_per_partition > 1:
            # R ranks per partition: a host block is R nodes' head shares
            # (and R halves of the gathered draft row), not one rank's page.
            material_fields += (
                "tpu-raiden-offload-ns11-ranks-per-partition",
                ranks_per_partition,
            )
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
        # The store's node id for this worker (and its worker id
        # `shard_<node_id>`); None: `rank`. Partitioned offload: 0, the
        # only worker of its partition's store.
        node_id: int | None = None,
    ):
        import numpy as np
        import torch

        # Set before either branch below starts the registration thread.
        self._backend_configs = list(backend_configs)
        self._node_id = node_id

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
    _node_id: int | None = None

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
                        worker_id=f"shard_{self._registered_node_id()}",
                        node_id=self._registered_node_id(),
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

    def _registered_node_id(self) -> int:
        return self._rank if self._node_id is None else self._node_id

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


def _engine_nnodes(parallel_config: Any) -> int:
    """Nodes one engine's workers span (1 when it cannot be told)."""
    try:
        return max(int(parallel_config.nnodes_within_dp), 1)
    except Exception:
        return 1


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
        # Partitioned offload (additional_config kv_offload_partitioned with
        # kv_rank_partitions = N): one store per partition; 0 = one store.
        from vllm_torchtpu.offload.partitioned_manager import (
            cross_partition_enabled,
            gathered_draft_enabled,
            offload_partitions,
            ranks_per_partition,
        )

        self.partitions = offload_partitions(vllm_config)
        # Ranks per partition (`ranks_per_partition`): 1 = one rank per
        # owner; R > 1 = R ranks split each owner's KV by heads and share
        # its store (world R).
        self.ranks_per_partition = 1
        # Cross-partition REMOTE hits (kv_offload_cross_partition): every
        # partition store joins this engine's global registry, so an owner
        # that misses in its own store reads another partition's copy.
        self.cross_partition = cross_partition_enabled(vllm_config)
        # With a drafter, each store's rows also hold every rank's share of
        # its blocks' draft pages (`gathered_draft`): still one store per
        # partition, one worker each.
        self.gathered_draft = gathered_draft_enabled(vllm_config)
        if self.partitions:
            if parallel.pp_size > 1 or parallel.pcp_size > 1 or parallel.dcp_size > 1:
                raise ValueError(
                    "TPURaidenOffloadingConnector: partitioned offload needs "
                    f"PP = PCP = DCP = 1, got pp={parallel.pp_size}, "
                    f"pcp={parallel.pcp_size}, dcp={parallel.dcp_size}"
                )
            try:
                self.ranks_per_partition = ranks_per_partition(
                    self.world_size, self.partitions
                )
            except ValueError as e:
                raise ValueError(f"TPURaidenOffloadingConnector: {e}") from None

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
        self.pool_size_config = host_pool_size.parse_pool_size_config(
            self.extra_config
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
        self.skip_draft_kv = _parse_storage_flag(
            self.extra_config.get("skip_draft_kv"),
            default=False,
            what="kv_connector_extra_config.skip_draft_kv",
        )
        if self.skip_draft_kv and self.gathered_draft:
            raise ValueError(
                "TPURaidenOffloadingConnector: partitioned offload restores the "
                "draft KV (gathered draft rows); skip_draft_kv would leave stale "
                "draft rows after a host load"
            )
        if self.skip_draft_kv:
            if vllm_config.speculative_config is None:
                raise ValueError(
                    "TPURaidenOffloadingConnector: skip_draft_kv needs a "
                    "speculative drafter (--speculative-config)"
                )
            draft_bytes = all_ranks_draft_kv_bytes_per_block()
            if not draft_bytes or all_ranks_kv_bytes_per_block() is None:
                raise ValueError(
                    "TPURaidenOffloadingConnector: skip_draft_kv found no "
                    "drafter K/V layers in a multi-shape KV group (needs "
                    "sliding-window drafter layers promoted to full attention "
                    "by --disable-hybrid-kv-cache-manager next to MLA caches)"
                )
            bytes_per_block_all_ranks -= draft_bytes
        elif self.gathered_draft and self.partitions > 1:
            # Partitioned offload gathers every rank's draft share onto each
            # owner partition's host store, so across all `partitions` stores
            # the host pool pins `partitions` full copies of `draft_bytes` per
            # logical block instead of 1. Add the extra `(partitions - 1)`
            # copies so `cpu_bytes_to_use="auto"` and fit checks do not
            # under-size host RAM and OOM-kill workers during registration.
            draft_bytes = all_ranks_draft_kv_bytes_per_block()
            if draft_bytes:
                bytes_per_block_all_ranks += draft_bytes * (self.partitions - 1)
        if parse_staging_blocks(self.extra_config) > 0:
            uniform_pp_l3 = (
                int(getattr(parallel, "pp_size", 1) or 1) > 1
                and bool(str(self.extra_config.get("global_registry_address", "")).strip())
            )
            max_rank = (
                _max_rank_non_draft_kv_bytes_per_block
                if self.skip_draft_kv
                else _max_rank_kv_bytes_per_block
            )
            if uniform_pp_l3 and max_rank:
                from vllm_torchtpu.offload.raiden_staging import padded_row_bytes

                bytes_per_block_all_ranks = self.world_size * padded_row_bytes(max_rank)
                logger.info(
                    "TPURaidenOffloadingConnector: uniform PP%d+L3 host block sizing: "
                    "%d ranks x %d B = %d B/block (skip_draft_kv=%s)",
                    parallel.pp_size,
                    self.world_size,
                    padded_row_bytes(max_rank),
                    bytes_per_block_all_ranks,
                    self.skip_draft_kv,
                )
            else:
                # Staged offload pads each rank's target row up to 4 KiB alignment
                # (`padded_row_bytes`), adding up to 4 KiB per worker per block.
                bytes_per_block_all_ranks += self.world_size * 4096
        assert bytes_per_block_all_ranks > 0
        # What one worker moves per sub-block of a load.
        self._sub_block_bytes = bytes_per_block_all_ranks // (
            self.world_size * self.device_block_size_factor
        )
        self.bytes_per_block_all_ranks = bytes_per_block_all_ranks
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
                check_host_pool_fits_cgroup(
                    self.offload_logical_blocks_capacity * bytes_per_block_all_ranks
                )

        # Cross-instance KV sharing: configured via extra_config. Setting
        # global_registry_address enables remote lookups and RDMA fetches;
        # store_server_ip advertises the pod IP that peers dial for remote reads.
        self.global_registry_address = str(
            self.extra_config.get("global_registry_address", "")
        )
        if self.partitions and self.global_registry_address and not self.cross_partition:
            raise ValueError(
                "TPURaidenOffloadingConnector: partitioned offload is owner-only; "
                "global_registry_address (cross-partition REMOTE hits) needs "
                "additional_config kv_offload_cross_partition = true"
            )
        if self.cross_partition and not self.global_registry_address:
            raise ValueError(
                "TPURaidenOffloadingConnector: kv_offload_cross_partition needs "
                "global_registry_address (this engine's registry) in "
                "kv_connector_extra_config"
            )
        if self.partitions and self.block_major_contract is not None:
            raise ValueError(
                "TPURaidenOffloadingConnector: partitioned offload does not "
                "support the block-major KV layout"
            )
        self.store_server_ip = str(self.extra_config.get("store_server_ip", "")).strip()
        if (
            self.cross_partition
            and _parse_auto_registry_port(self.global_registry_address) is not None
            and not self.store_server_ip
        ):
            # Deterministic across EngineCore and all worker processes on the same pod;
            # never spawns the registry daemon here because workers also construct the spec.
            self.store_server_ip = (
                os.environ.get("TPU_RAIDEN_ADVERTISE_HOST", "").strip() or "127.0.0.1"
            )
        # KV pool group this store's KVTransferSpec is published under; the
        # store nodes absorbing this pool's evictions name the same group.
        # Empty falls back to the raiden job name, which the DP suffix below
        # makes per-replica -- set it explicitly whenever another party must
        # resolve this pool's spec.
        self.kv_pool_group = str(self.extra_config.get("kv_pool_group", ""))

        # Block-major HBM staging for multi-shape KV (`raiden_staging`): each
        # block moves as one DMA of a staging row instead of one per array.
        self.staging_blocks = parse_staging_blocks(self.extra_config)
        self.load_stats_interval_s = parse_load_stats_interval(self.extra_config)
        # Staged only: rows reserved for loads, and eager load refill.
        self.load_rows = parse_load_rows(self.extra_config)
        validate_load_rows(self.load_rows, self.staging_blocks)
        # Staged only: rows loads leave free for stores.
        self.store_reserve_rows = parse_store_reserve_rows(self.extra_config)
        validate_store_reserve_rows(self.store_reserve_rows, self.staging_blocks)
        # Staged only: load rows a data-losing store may borrow.
        self.urgent_borrow_load_rows = parse_urgent_borrow_load_rows(self.extra_config)
        validate_urgent_borrow_load_rows(self.urgent_borrow_load_rows, self.load_rows)
        self.eager_load_refill = parse_eager_load_refill(self.extra_config)
        if self.eager_load_refill and not self.staging_blocks:
            raise ValueError(f"eager_load_refill needs {STAGING_BLOCKS_KEY} > 0")
        # Staged + eager only: ack a landed load's unpack in the output of the
        # step whose forward it precedes (`_run_staging` in raiden_connector).
        self.same_step_ack = parse_same_step_ack(self.extra_config)
        if self.same_step_ack:
            if not self.eager_load_refill:
                raise ValueError(
                    "staging_same_step_ack needs eager_load_refill (the unpack "
                    "must run before the step's forward)"
                )
            sched_cfg = getattr(vllm_config, "scheduler_config", None)
            if getattr(sched_cfg, "async_scheduling", False):
                raise ValueError(
                    "staging_same_step_ack needs synchronous scheduling: a "
                    "step's output must only exist once its forward finished"
                )
        # Staged only: unpacks and their acks over a host shared-memory ring
        # (`staging_channel.StagingSideChannel`). Works with or without
        # eager_load_refill and staging_same_step_ack (which then applies
        # only to unpacks the ring had no room for).
        self.side_channel = parse_side_channel(self.extra_config)
        if self.side_channel and not self.staging_blocks:
            raise ValueError(f"staging_side_channel needs {STAGING_BLOCKS_KEY} > 0")
        # Side channel only: records carry the latest step that used their
        # destination blocks (`staging_channel`, early_gate).
        self.gate_last_use = parse_gate_last_use(self.extra_config)
        if self.gate_last_use and not self.side_channel:
            raise ValueError(
                "staging_gate_last_use needs staging_side_channel (the early "
                "gate rides the side channel's records)"
            )
        # Staged only: the scheduler reports finished host loads itself
        # (`TPURaidenOffloadingScheduler._sf_report`); the extra config key or
        # the model's plan knob of the same name.
        self.sched_finish = parse_sched_finish(self.extra_config) or bool(
            staging_sched_finish(vllm_config)
        )
        if self.sched_finish and not self.staging_blocks:
            raise ValueError(f"staging_sched_finish needs {STAGING_BLOCKS_KEY} > 0")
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
            skip_draft_kv=self.skip_draft_kv,
            staged_rows=self.staging_blocks > 0,
            partitioned=self.partitions,
            gathered_draft=self.gathered_draft,
            ranks_per_partition=self.ranks_per_partition,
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
        if self.partitions and self.storage_config is not None:
            raise ValueError(
                "TPURaidenOffloadingConnector: partitioned offload does not "
                "support the storage tier"
            )

        # Offset controller port by local data parallel (DP) rank so multiple
        # DP replicas colocated on the same host bind unique control ports.
        dp_rank = vllm_config.parallel_config.data_parallel_rank
        dp_rank_local = vllm_config.parallel_config.data_parallel_rank_local
        if dp_rank_local is None:
            dp_rank_local = dp_rank
        self.dp_rank = vllm_config.parallel_config.data_parallel_index
        base_controller_port = int(
            self.extra_config.get("raiden_controller_port", _DEFAULT_CONTROLLER_PORT)
        )
        self.raiden_controller_port = dp_rank_local + base_controller_port
        if self.partitions:
            # Partition p's store listens on raiden_controller_port + p.
            self.raiden_controller_port = (
                base_controller_port + dp_rank_local * self.partitions
            )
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

    def cross_partition_pool_group(self) -> str:
        """The pool group every partition store joins under cross-partition
        REMOTE. Defaults to the raiden job name, which is per engine (DP
        suffix)."""
        return self.kv_pool_group or f"{self.raiden_job_name}-xpart"

    def partition_port(self, partition: int) -> int:
        """Controller port of partition ``partition``'s store."""
        return int(self.raiden_controller_port) + partition

    def partition_job_name(self, partition: int) -> str:
        """Raiden job name of partition ``partition``'s store (distinct
        `RaidenId` per store)."""
        return f"{self.raiden_job_name}-p{partition}"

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
        try:
            return max(
                int(self.vllm_config.parallel_config.data_parallel_size_local), 1
            )
        except Exception:
            return 1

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
        blocks = size.pool_bytes // self.bytes_per_block_all_ranks
        if blocks <= 0:
            raise ValueError(
                'TPURaidenOffloadingConnector: cpu_bytes_to_use "auto" leaves '
                f"no room for one block ({self.bytes_per_block_all_ranks} B): "
                f"{memory.describe()}, headroom "
                f"{pool_config.headroom_bytes / gib:.1f} GiB"
            )
        self._set_capacity(blocks)
        pool_bytes = blocks * self.bytes_per_block_all_ranks
        logger.info(
            "TPURaidenOffloadingConnector: host pool auto: %.1f GiB = %d blocks "
            "x %d B (%.2f GiB per worker x %d workers); from (%s - headroom "
            "%.1f GiB) / %d engine(s) on host%s",
            pool_bytes / gib,
            blocks,
            self.bytes_per_block_all_ranks,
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
            if self.partitions:
                self._manager = self._partitioned_manager()
                return self._manager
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
                max_inflight_load_sub_blocks=self._sub_blocks(
                    envs.VLLM_TPU_OFFLOAD_MAX_INFLIGHT_LOAD_MIB
                ),
                max_inflight_store_sub_blocks=self._sub_blocks(
                    envs.VLLM_TPU_OFFLOAD_MAX_INFLIGHT_STORE_MIB
                ),
                max_inflight_load_runs=envs.VLLM_TPU_OFFLOAD_MAX_INFLIGHT_LOAD_RUNS,
            )
        return self._manager

    def _partitioned_manager(self) -> OffloadingManager:
        """One store per partition, each with one worker (rank p, node id 0)
        on its own port and job name. A key costs one rank's page, so with the
        capacity of the single store (pool bytes over the all-ranks bytes per
        block) each store pins 1/N of the pool, on its rank's host, as the
        single store's workers do; N times as many distinct keys fit. With a
        drafter the worker's rows also carry the gathered draft page
        (`gathered_draft`); the stores do not change.

        With R ranks per partition (`ranks_per_partition`) store p has world
        R: ranks R * p + h register as node h, each its own head share at the
        same row ids. Every worker still pins `capacity` rows of its own
        bytes, so the stores together pin the same pool."""
        from vllm_torchtpu.offload.partitioned_manager import (
            PartitionedRaidenManager,
        )

        assert self.kernel_physical_blocks_capacity is not None
        assert self.offload_logical_blocks_capacity is not None

        # Cross-partition REMOTE: each store joins the engine's registry in
        # one pool group. When global_registry_address is "auto" or "auto:<port>",
        # spawn/reuse a local loopback global_registry_server here on EngineCore.
        cross: dict[str, Any] = {}
        if self.cross_partition:
            if _parse_auto_registry_port(self.global_registry_address) is not None:
                self.global_registry_address = _ensure_local_global_registry(
                    self.global_registry_address,
                    host=self.store_server_ip or "127.0.0.1",
                )
            cross = dict(
                global_registry_address=self.global_registry_address,
                kv_pool_group=self.cross_partition_pool_group(),
            )

        def store_kwargs(port: int, job_name: str) -> dict[str, Any]:
            kwargs: dict[str, Any] = dict(
                kv_pool_group=self.kv_pool_group, key_namespace=self.key_namespace
            )
            kwargs.update(cross)
            return dict(
                kernel_physical_blocks_capacity=self.kernel_physical_blocks_capacity,
                offload_logical_blocks_capacity=self.offload_logical_blocks_capacity,
                device_block_size_factor=self.device_block_size_factor,
                world_size=self.ranks_per_partition,
                raiden_controller_port=port,
                raiden_job_name=job_name,
                store_server_ip=self.store_server_ip,
                **kwargs,
                dp_rank=self.dp_rank,
                max_inflight_load_sub_blocks=self._sub_blocks(
                    envs.VLLM_TPU_OFFLOAD_MAX_INFLIGHT_LOAD_MIB
                ),
                max_inflight_store_sub_blocks=self._sub_blocks(
                    envs.VLLM_TPU_OFFLOAD_MAX_INFLIGHT_STORE_MIB
                ),
                max_inflight_load_runs=envs.VLLM_TPU_OFFLOAD_MAX_INFLIGHT_LOAD_RUNS,
            )

        all_kwargs = [
            store_kwargs(self.partition_port(p), self.partition_job_name(p))
            for p in range(self.partitions)
        ]
        attrs = {"_poll_loads_with_remote": True}
        if envs.TPU_RAIDEN_STORE_SERVERS:
            # One KVCacheStore per OS process (native): each store runs in
            # its own store-server process behind an RPC proxy.
            from vllm_torchtpu.offload.store_server import (
                StoreServerConfig,
                start_store_servers,
            )

            managers: list[Any] = start_store_servers(
                [
                    StoreServerConfig(
                        name=kw["raiden_job_name"], kwargs=kw, attrs=dict(attrs)
                    )
                    for kw in all_kwargs
                ]
            )
        else:
            managers = []
            for kw in all_kwargs:
                manager = RaidenOffloadingManager(**kw)
                for attr, value in attrs.items():
                    setattr(manager, attr, value)
                managers.append(manager)
        logger.info(
            "TPURaidenOffloadingConnector: partitioned offload: %d stores "
            "(world %d each) on ports %d..%d, %d host blocks each%s%s",
            self.partitions,
            self.ranks_per_partition,
            self.partition_port(0),
            self.partition_port(self.partitions - 1),
            self.offload_logical_blocks_capacity,
            (
                ", one store-server process per store"
                if envs.TPU_RAIDEN_STORE_SERVERS
                else ", in-process"
            ),
            (
                "; rows carry the gathered draft page (every rank's share)"
                if self.gathered_draft
                else ""
            ),
        )
        if self.cross_partition:
            logger.info(
                "TPURaidenOffloadingConnector: partitioned offload: cross-partition "
                "REMOTE hits on (registry %s, pool group %s, store server %s): "
                "an owner's miss reads another partition's copy before P",
                self.global_registry_address,
                self.cross_partition_pool_group(),
                self.store_server_ip,
            )
        return PartitionedRaidenManager(
            managers, self.kv_cache_config.num_blocks // self.partitions
        )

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
            # Partitioned offload: rank r is node r % R of partition
            # r // R's store (R ranks per partition; R = 1: the only worker,
            # node 0, of store r).
            rpp = self.ranks_per_partition
            port = (
                self.partition_port(rank // rpp)
                if self.partitions
                else self.raiden_controller_port
            )
            # Direct workers to dial the controller on store_server_ip when configured
            # (bind-and-advertise), falling back to loopback (127.0.0.1) for local runs.
            controller_address = _host_port(self.store_server_ip or "127.0.0.1", port)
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
                **({"node_id": rank % rpp} if self.partitions else {}),
            )
        return self._worker
