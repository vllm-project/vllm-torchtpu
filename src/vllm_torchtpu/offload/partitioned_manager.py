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
"""Partition-aware Raiden KV offload for request-owned KV.

Default off. Under ``additional_config["kv_rank_partitions"] = N > 1`` each
rank holds whole requests (`core.partitioned_block_pool`): engine block ``b``
is page ``b % bpr`` of rank ``b // bpr`` (``bpr = num_blocks // N``). One
Raiden store per engine copies every key to every rank's host slot in
lockstep, which under request-owned KV moves the owner's page plus N - 1
unrelated ones. ``additional_config["kv_offload_partitioned"] = true`` runs
one store per partition instead:

- store ``p`` has one worker, rank ``p`` (node id 0), on controller port
  ``base + p``, and holds rank ``p``'s pages at their owner-local ids
  (with R = world / N ranks per partition, `ranks_per_partition`, store
  ``p`` has R workers, ranks ``R * p + h`` as node ``h``, each holding its
  own head share of the same owner-local blocks at the same row ids)
  ``0..bpr-1``: the target pools (a drafter's draft pools keep every
  engine block, stored owner-minor as a base ``[bpr, N, *page]`` in
  ``runner.kv_rank_draft_slabs``, owner ``p``'s local block ``j`` at
  ``base[j, p]``; see below), so every array of the store has ``bpr``
  blocks (staged: rows);
- `PartitionedRaidenManager` sends a request's lookups, loads, stores and
  touches to its owner's store and translates engine ids to owner-local ids;
  a job never spans partitions;
- the workers stay passive: a store DMAs only through its own worker, so the
  other ranks move nothing, and every rank still acks every fence and echoes
  every completion (the scheduler decides terminals), as before.

Hits are owner-only: a request finds only what its owner's store holds.
`kv_offload_tier_assign` (A2, default off) lets the owner choice count each
store's resident prefix (`PartitionedBlockPool.host_prefix_hit`).

With a drafter (`gathered_draft_enabled`), the draft pools are tensor
parallel over every engine block: rank ``q`` holds its head / token share of
owner ``p``'s draft blocks (``base[:, p]`` of each owner-minor base), so a save
of rank ``p``'s arrays alone would leave the other ranks' shares stale after a
load. A worker process can drive only one Raiden manager, so no rank joins a
second store; instead store ``p``'s rows also hold the full draft page of
owner ``p``'s blocks: the staged pack gathers every rank's share into rank
``p``'s rows with a TP all-to-all, and the unpack scatters them back
(`gathered_draft`). One key, one store, one job: the target and the draft
land together or the load fails (the request recomputes; a target-only load
cannot happen).

With ``kv_offload_cross_partition`` (B) every store also joins the engine's
global registry (one pool group): a key missing in the owner's store but held
by another partition's resolves REMOTE and is read with read_remote straight
into the owner's rows at its owner-local ids. The gathered draft slots depend
on the block's token positions only, so the owner's unpack restores every
rank's share from another owner's copy.
"""

from __future__ import annotations

import collections
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from vllm.v1.kv_offload.base import OffloadingManager, OffloadKey, ReqContext

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# additional_config keys.
PARTITIONED_KEY = "kv_offload_partitioned"
TIER_ASSIGN_KEY = "kv_offload_tier_assign"
CROSS_PARTITION_KEY = "kv_offload_cross_partition"
# Staged parts of partition p take ids from `_PART_ID_BASE + p * stride`, so
# part ids (the managers' job ids) never collide across partitions.
PART_ID_PARTITION_STRIDE = 1 << 40


def _truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "on", "yes")
    return bool(value)


def offload_partitions(vllm_config: Any) -> int:
    """N when ``kv_offload_partitioned`` is on (needs ``kv_rank_partitions =
    N > 1``), else 0 (the single-store offload, unchanged)."""
    extra = getattr(vllm_config, "additional_config", None)
    if not isinstance(extra, dict) or not _truthy(extra.get(PARTITIONED_KEY)):
        return 0
    parts = int(extra.get("kv_rank_partitions", 0) or 0)
    if parts <= 1:
        raise ValueError(
            f"additional_config[{PARTITIONED_KEY!r}] needs kv_rank_partitions "
            f"> 1 (request-owned KV), got {parts}"
        )
    return parts


def ranks_per_partition(world_size: int, partitions: int) -> int:
    """TP ranks (TensorCores) per owner partition: ``world_size //
    partitions``. 1 is one rank per partition (rank ``p`` owns partition
    ``p``); R > 1 makes ranks ``R * p .. R * p + R - 1`` partition ``p``'s
    ranks, which split its KV by heads at the same owner-local block ids
    and share its store (world R, rank ``r`` is node ``r % R``)."""
    world_size, partitions = int(world_size), int(partitions)
    if partitions <= 0 or world_size <= 0 or world_size % partitions:
        raise ValueError(
            "partitioned offload needs the world size to be a multiple of "
            f"kv_rank_partitions: world_size {world_size}, {partitions} partitions"
        )
    return world_size // partitions


def offload_ranks_per_partition(vllm_config: Any) -> int:
    """`ranks_per_partition` of this engine (1 when partitioned offload is
    off). The world is the engine's ``parallel_config.world_size`` (TP;
    partitioned offload needs PP = PCP = DCP = 1); a config without one (a
    test stub) counts as one rank per partition."""
    parts = offload_partitions(vllm_config)
    if not parts:
        return 1
    world = getattr(getattr(vllm_config, "parallel_config", None), "world_size", None)
    if not isinstance(world, int) or isinstance(world, bool):
        return 1
    return ranks_per_partition(world, parts)


def gathered_draft_enabled(vllm_config: Any) -> bool:
    """Whether partitioned offload also restores the drafter's KV: the knob
    is on and the engine has a drafter (whose attention pools keep every
    engine block on every rank under kv_rank_partitions). Each store's rows
    then also hold the full draft page of its blocks, gathered from every
    rank (`gathered_draft`). Both the engine core and the workers decide this
    from the same config; a worker that finds no draft pool while this is on
    (or one while it is off) refuses to start."""
    if not offload_partitions(vllm_config):
        return False
    return getattr(vllm_config, "speculative_config", None) is not None


def tier_assign_enabled(vllm_config: Any) -> bool:
    extra = getattr(vllm_config, "additional_config", None)
    return isinstance(extra, dict) and _truthy(extra.get(TIER_ASSIGN_KEY))


def cross_partition_enabled(vllm_config: Any) -> bool:
    """Whether ``kv_offload_cross_partition`` is on: every partition store
    joins the engine's global registry, so an owner that misses in its own
    store reads another partition's copy with read_remote (node 0 of both
    stores; the copy carries the gathered draft rows too) before asking P.
    Needs ``kv_offload_partitioned``.
    The tier-aware owner assign (A2) ranks owners by their own store's
    resident prefix, which cross-partition hits make moot: both on is
    refused."""
    extra = getattr(vllm_config, "additional_config", None)
    if not isinstance(extra, dict) or not _truthy(extra.get(CROSS_PARTITION_KEY)):
        return False
    if not offload_partitions(vllm_config):
        raise ValueError(
            f"additional_config[{CROSS_PARTITION_KEY!r}] needs "
            f"{PARTITIONED_KEY!r} = true"
        )
    if tier_assign_enabled(vllm_config):
        raise ValueError(
            f"additional_config[{CROSS_PARTITION_KEY!r}] and "
            f"[{TIER_ASSIGN_KEY!r}] are exclusive: with cross-partition hits "
            "every store serves every owner"
        )
    return True


class _MergedStats(collections.Counter):
    """The partition managers' `_stats` summed; `clear` clears them all."""

    def __init__(self, parts: Sequence[collections.Counter]):
        super().__init__()
        self._parts = list(parts)
        for c in self._parts:
            self.update(c)

    def clear(self) -> None:
        super().clear()
        for c in self._parts:
            c.clear()


class PartitionedRaidenManager(OffloadingManager):
    """One `RaidenOffloadingManager` per partition behind the manager
    contract the offload scheduler uses.

    Request-scoped calls go to the request's owner (the partitioned block
    pool's binding, remembered until the request finishes, since write-back
    finishes requests after the pool released them). Job calls carry engine
    block ids: they go to the partition holding the blocks, translated to
    owner-local ids (`to_local`)."""

    def __init__(self, managers: Sequence[Any], blocks_per_partition: int):
        if len(managers) < 2:
            raise ValueError("partitioned offload needs at least 2 managers")
        if blocks_per_partition <= 0:
            raise ValueError(f"blocks_per_partition must be > 0: {blocks_per_partition}")
        self.managers = list(managers)
        self.partitions = len(self.managers)
        self.blocks_per_partition = int(blocks_per_partition)
        self._owner_of: Callable[[str], int | None] | None = None
        self._preview: Callable[[Any], int] | None = None
        self._req_owner: dict[str, int] = {}
        self._job_partition: dict[int, int] = {}

    # -- owners and ids ----------------------------------------------------

    def bind_pool(self, pool: Any) -> None:
        """Read owners from ``pool`` (a `PartitionedBlockPool`)."""
        if pool.partitions != self.partitions:
            raise ValueError(
                f"partitioned offload has {self.partitions} stores but the block "
                f"pool {pool.partitions} partitions"
            )
        if pool.blocks_per_partition != self.blocks_per_partition:
            raise ValueError(
                f"partitioned offload registered {self.blocks_per_partition} "
                f"blocks per store but the pool has {pool.blocks_per_partition}"
            )
        self._owner_of = pool.owner.get
        self._preview = pool.preview

    def owner(self, req_id: str) -> int | None:
        """The request's partition: the pool's binding, else the last one
        seen (a held write-back request), else None."""
        p = self._owner_of(req_id) if self._owner_of is not None else None
        if p is None:
            return self._req_owner.get(req_id)
        self._req_owner[req_id] = p
        return p

    def for_request(self, req_id: str):
        """The owner's manager, or None before the request has an owner."""
        p = self.owner(req_id)
        return None if p is None else self.managers[p]

    def _owner_manager(self, req_context: ReqContext):
        p = self.owner(req_context.req_id)
        if p is None:
            raise RuntimeError(
                f"partitioned offload: request {req_context.req_id} has no owner "
                "partition (the block pool assigns one in get_computed_blocks, "
                "before the connector is asked)"
            )
        return self.managers[p]

    def peek_owner(self, request: Any) -> int | None:
        """The owner ``request`` has or would get now (no binding)."""
        p = self._owner_of(request.request_id) if self._owner_of is not None else None
        if p is None and self._preview is not None:
            p = self._preview(request)
        return p

    def to_local(self, block_ids: Sequence[int]) -> tuple[int, list[int]]:
        """(partition, owner-local ids) of a job's engine block ids; a job
        spanning partitions (or reaching past ``N * bpr``) is refused."""
        bpr = self.blocks_per_partition
        if not block_ids:
            raise ValueError("partitioned offload: a job with no blocks")
        p = int(block_ids[0]) // bpr
        local = []
        for b in block_ids:
            b = int(b)
            if b // bpr != p:
                raise ValueError(
                    f"partitioned offload: job blocks span partitions "
                    f"({block_ids[0]} on {p}, {b} on {b // bpr}; bpr {bpr})"
                )
            local.append(b - p * bpr)
        if not 0 <= p < self.partitions:
            raise ValueError(
                f"partitioned offload: block {block_ids[0]} past the last "
                f"partition ({self.partitions} x {bpr})"
            )
        return p, local

    def split_local(self, block_ids: Iterable[int]) -> list[set[int]]:
        """Engine ids -> owner-local ids per partition (ids past the last
        partition are dropped)."""
        bpr = self.blocks_per_partition
        out: list[set[int]] = [set() for _ in range(self.partitions)]
        for b in block_ids:
            p = int(b) // bpr
            if 0 <= p < self.partitions:
                out[p].add(int(b) - p * bpr)
        return out

    # -- OffloadingManager contract -----------------------------------------

    def lookup(self, key: OffloadKey, req_context: ReqContext):
        return self._owner_manager(req_context).lookup(key, req_context)

    def get_load_source(self, key: OffloadKey, req_context: ReqContext):
        return self._owner_manager(req_context).get_load_source(key, req_context)

    def prepare_load(self, keys, req_context: ReqContext):
        return self._owner_manager(req_context).prepare_load(keys, req_context)

    def touch(self, keys, req_context: ReqContext) -> None:
        m = self.for_request(req_context.req_id)
        if m is not None:
            m.touch(keys, req_context)

    def complete_load(self, keys, req_context: ReqContext) -> None:
        m = self.for_request(req_context.req_id)
        if m is not None:
            m.complete_load(keys, req_context)

    def prepare_store(self, keys, req_context: ReqContext):
        return self._owner_manager(req_context).prepare_store(keys, req_context)

    def complete_store(self, keys, req_context: ReqContext) -> None:
        m = self.for_request(req_context.req_id)
        if m is not None:
            m.complete_store(keys, req_context)

    def on_new_request(self, req_context: ReqContext):
        out = None
        for m in self.managers:
            out = m.on_new_request(req_context)
        return out

    def on_request_finished(self, req_context: ReqContext) -> None:
        for m in self.managers:
            m.on_request_finished(req_context)
        self._req_owner.pop(req_context.req_id, None)

    def take_events(self):
        self.begin_remote("take_events")
        out = []
        for m in self.managers:
            out.extend(m.take_events())
        return out

    def on_schedule_end(self, context) -> None:
        for m in self.managers:
            m.on_schedule_end(context)

    def has_pending_work(self) -> bool:
        return any(m.has_pending_work() for m in self.managers)

    def reset_cache(self) -> None:
        for m in self.managers:
            m.reset_cache()

    def get_stats(self):
        return None

    def shutdown(self) -> None:
        for m in self.managers:
            m.shutdown()

    # -- Raiden job bridge (engine block ids in, owner-local ids out) --------

    def submit_store_job(
        self, job_id: int, keys: list[OffloadKey], device_block_ids: list[int]
    ) -> None:
        p, local = self.to_local(device_block_ids)
        self._job_partition[job_id] = p
        self.managers[p].submit_store_job(job_id, keys, local)

    def submit_load_job(
        self,
        job_id: int,
        keys: list[OffloadKey],
        device_block_ids: list[int],
        req_id: str,
        *,
        pinned: bool = True,
        host_block_ids: list[int] | None = None,
    ) -> None:
        p, local = self.to_local(device_block_ids)
        owner = self.owner(req_id)
        if owner is not None and owner != p:
            raise ValueError(
                f"partitioned offload: load of {req_id} (owner {owner}) into "
                f"partition {p}'s blocks"
            )
        self._job_partition[job_id] = p
        self.managers[p].submit_load_job(
            job_id, keys, local, req_id, pinned=pinned, host_block_ids=host_block_ids
        )

    def is_job_launched(self, job_id: int) -> bool:
        p = self._job_partition.get(job_id)
        return p is not None and self.managers[p].is_job_launched(job_id)

    def on_store_job_cancelled(self, keys: list[OffloadKey]) -> None:
        """A parked store (never submitted) is cancelled: each manager
        forgets the keys its `prepare_store` admitted."""
        keys = list(keys)
        for m in self.managers:
            mine = [k for k in keys if k in m._inflight_store_keys]
            if mine:
                m.on_store_job_cancelled(mine)

    def abandon_load(self, keys: list[OffloadKey]) -> None:  # pragma: no cover
        raise AssertionError(
            "partitioned offload: staged parts abandon loads on their partition's manager"
        )

    def _forget(self, finished: list) -> list:
        for f in finished:
            self._job_partition.pop(f.job_id, None)
        return finished

    def poll_finished_jobs(self) -> list:
        self.begin_remote("poll_finished_jobs")
        out: list = []
        for m in self.managers:
            out.extend(m.poll_finished_jobs())
        return self._forget(out)

    def drain_jobs(self, job_ids: set[int]) -> list:
        by_part: dict[int, set[int]] = {}
        for job_id in job_ids:
            p = self._job_partition.get(job_id)
            if p is not None:
                by_part.setdefault(p, set()).add(job_id)
        out: list = []
        for p, ids in by_part.items():
            out.extend(self.managers[p].drain_jobs(ids))
        return self._forget(out)

    # -- out-of-process stores (offload/store_server.py) -----------------------

    def begin_remote(self, name: str) -> None:
        """Start ``name`` (a poll or an event drain) on every out-of-process
        manager before any is collected, so a step pays about one round
        trip for all of them. In-process managers: nothing."""
        for m in self.managers:
            if getattr(m, "remote", False):
                m.begin(name)

    def prefetch_lookups(self, req_id: str, keys: Sequence[OffloadKey]) -> None:
        """Out-of-process stores: run the owner's prefix lookups over
        ``keys`` in one round trip ahead of the scheduler's per-key walk."""
        m = self.for_request(req_id)
        prefetch = getattr(m, "prefetch_lookups", None) if m is not None else None
        if prefetch is not None and keys:
            prefetch(req_id, keys)

    # -- request-free Raiden calls -------------------------------------------

    def enable_loss_trace(self) -> None:
        for m in self.managers:
            m.enable_loss_trace()

    @property
    def _stats(self) -> _MergedStats:
        return _MergedStats([m._stats for m in self.managers if m._stats is not None])

    def resident_prefix_tokens(
        self, partition: int, keys: Iterable[OffloadKey], tokens_per_chunk: int
    ) -> int:
        """Tokens of ``keys``' leading run resident in ``partition``'s store
        (side-effect free)."""
        return self.managers[partition].count_resident_prefix(keys) * tokens_per_chunk

    def resident_prefix_tokens_batch(
        self,
        partition_keys: Mapping[int, Sequence[OffloadKey]],
        tokens_per_chunk: int,
    ) -> dict[int, int]:
        """Parallel ``resident_prefix_tokens`` across ``partition_keys``:
        out-of-process store servers execute concurrently in one round trip."""
        remote_parts: list[int] = []
        out: dict[int, int] = {}
        for p, keys in partition_keys.items():
            if not keys:
                out[p] = 0
                continue
            m = self.managers[p]
            if getattr(m, "remote", False) and hasattr(m, "begin_call"):
                m.begin_call("count_resident_prefix", (list(keys),))
                remote_parts.append(p)
            else:
                out[p] = m.count_resident_prefix(keys) * tokens_per_chunk
        for p in remote_parts:
            out[p] = (
                self.managers[p].collect_call("count_resident_prefix")
                * tokens_per_chunk
            )
        return out

    def keys_to_store_batch(
        self, partition_keys: Mapping[int, Sequence[OffloadKey]]
    ) -> dict[int, set[OffloadKey]]:
        """Parallel ``keys_to_store`` across ``partition_keys``: coalesces
        per-partition write-back probes into one round trip across all
        out-of-process store servers."""
        remote_parts: list[int] = []
        out: dict[int, set[OffloadKey]] = {}
        for p, keys in partition_keys.items():
            if not keys:
                out[p] = set()
                continue
            m = self.managers[p]
            if getattr(m, "remote", False) and hasattr(m, "begin_call"):
                m.begin_call("keys_to_store", (list(keys),))
                remote_parts.append(p)
            else:
                out[p] = set(m.keys_to_store(keys))
        for p in remote_parts:
            out[p] = set(self.managers[p].collect_call("keys_to_store"))
        return out


class PartitionedStagedScheduler:
    """One `StagedTransferScheduler` per partition (each owns its rank's
    staging rows and drives that partition's manager) behind the calls the
    offload scheduler makes. Jobs arrive with engine block ids and go to their
    partition's scheduler at owner-local ids; outputs are merged, with the
    partition of every part in ``out.partitions`` so each worker packs and
    unpacks only its own parts (and acks every part)."""

    def __init__(self, manager: PartitionedRaidenManager, make: Callable[[Any], Any]):
        from vllm_torchtpu.offload import raiden_staging as rs

        self._manager = manager
        self.parts = []
        for p, m in enumerate(manager.managers):
            s = make(m)
            s._next_part_id = rs._PART_ID_BASE + p * PART_ID_PARTITION_STRIDE
            self.parts.append(s)
        self._pending: list = [rs.StagedStepOutput() for _ in self.parts]
        # Log/stat attributes read by the connector (same on every partition).
        first = self.parts[0]
        self.max_part_rows = first.max_part_rows
        self.store_reserve = first.store_reserve
        self.load_rows = first.load_rows
        self.eager_load_refill = first.eager_load_refill
        self.rescue_split = first.rescue_split

    def add_store_job(self, job_id, keys, device_block_ids) -> None:
        p, local = self._manager.to_local(device_block_ids)
        self.parts[p].add_store_job(job_id, keys, local)

    def add_urgent_store_job(self, job_id, keys, device_block_ids, out) -> bool:
        p, local = self._manager.to_local(device_block_ids)
        return self.parts[p].add_urgent_store_job(job_id, keys, local, self._pending[p])

    def add_load_job(
        self,
        job_id,
        keys,
        device_block_ids,
        req_id,
        pinned=True,
        skip_excl_restore=False,
    ) -> None:
        p, local = self._manager.to_local(device_block_ids)
        owner = self._manager.owner(req_id)
        if owner is not None and owner != p:
            raise ValueError(
                f"partitioned offload: load of {req_id} (owner {owner}) into "
                f"partition {p}'s blocks"
            )
        self.parts[p].add_load_job(
            job_id,
            keys,
            local,
            req_id,
            pinned=pinned,
            skip_excl_restore=skip_excl_restore,
        )

    def flush(self, job_ids, out, reallocated=None) -> None:
        local = (
            self._manager.split_local(reallocated) if reallocated is not None else None
        )
        for p, s in enumerate(self.parts):
            s.flush(
                job_ids,
                self._pending[p],
                reallocated=None if local is None else local[p],
            )

    def _merge(self, out) -> None:
        from vllm_torchtpu.offload import raiden_staging as rs

        for p, pending in enumerate(self._pending):
            for name in ("packs", "urgent_packs", "unpacks"):
                src = getattr(pending, name)
                getattr(out, name).update(src)
                out.partitions.update(dict.fromkeys(src, p))
            out.finished_store_job_ids.extend(pending.finished_store_job_ids)
            out.finished_load_jobs.update(pending.finished_load_jobs)
            out.failed_load_req_ids.update(pending.failed_load_req_ids)
            self._pending[p] = rs.StagedStepOutput()

    def _remote(self) -> bool:
        return all(getattr(m, "remote", False) for m in self._manager.managers)

    def step(self, out) -> None:
        if self._remote():
            # Out-of-process stores: launch on every partition, start every
            # poll, then collect. Each partition still sees launch, poll,
            # collect in that order (partitions share no store).
            for p, s in enumerate(self.parts):
                s.step_launch(self._pending[p])
            self._manager.begin_remote("poll_finished_jobs")
            for p, s in enumerate(self.parts):
                s.step_collect(self._pending[p])
        else:
            for p, s in enumerate(self.parts):
                s.step(self._pending[p])
        self._merge(out)

    def refill(self) -> None:
        if self.eager_load_refill and self._remote():
            # refill polls first: start every partition's poll up front.
            self._manager.begin_remote("poll_finished_jobs")
        for s in self.parts:
            s.refill()

    def on_fenced(self, fenced) -> None:
        for s in self.parts:
            s.on_fenced(fenced)

    def on_unpacked(self, unpacked) -> None:
        for s in self.parts:
            s.on_unpacked(unpacked)

    def has_pending_work(self) -> bool:
        return any(s.has_pending_work() for s in self.parts)

    def is_part(self, job_id: int) -> bool:
        return any(s.is_part(job_id) for s in self.parts)

    def owns_job(self, job_id: int) -> bool:
        return any(s.owns_job(job_id) for s in self.parts)


def classify_partition_storages(
    named: Sequence[tuple[str, Any]], num_blocks: int, parts: int
) -> list[str]:
    """Per storage (layer name, first tensor): "target" (``num_blocks // parts``
    owner-local pages) or "full" (every engine block: a request-owned DSpark
    draft pool, ``parts * bpr`` pages, leading dim ``parts * bpr``)."""
    bpr = num_blocks // parts
    out = []
    for name, tensor in named:
        nbytes = tensor.untyped_storage().nbytes()
        lead = int(tensor.shape[0]) if tensor.dim() else 0
        if lead == parts * bpr and nbytes % (parts * bpr) == 0:
            out.append("full")
        elif nbytes % bpr == 0:
            out.append("target")
        else:
            raise ValueError(
                f"partitioned offload: storage of {name!r} ({nbytes} B, leading "
                f"dim {lead}) holds neither {bpr} owner-local nor {parts} x {bpr} "
                "engine blocks"
            )
    return out
