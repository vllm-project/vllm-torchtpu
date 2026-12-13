# SPDX-License-Identifier: Apache-2.0
"""Mooncake Store L3 pool behind the Raiden host tier (C1).

Keys the host tier is about to evict are written to a Mooncake Store pool
(``put``), then evicted locally; a later lookup that misses the host tier but
finds the key in the pool loads it from Mooncake straight into the device
blocks the scheduler allocated (``get`` -> staging host blocks -> ``h2d``),
outside Raiden. KV bytes are copied as is (FP8 stays FP8).

Split of work:

- ``MooncakePoolPlanner`` (scheduler, one per tier-class manager): picks the
  victims, pins them, tracks put/get ops and a bounded mirror of pooled keys.
  It never talks to Mooncake.
- ``MooncakeWorkerAgent`` (worker process): the only Mooncake client. Reads
  host blocks (``KVCacheManager.read_block_bytes``) for puts, and writes staging
  host blocks then ``h2d`` for gets, on a background thread pool.

Wire format (plain tuples, picklable):

- op: ``(kind, class_name, op_id, items)``; ``kind`` is ``"put"`` (items
  ``(prefix, sub_hash, host_block_id)``), ``"get"`` (items
  ``(prefix, sub_hash, device_row)``) or ``"remove"`` (items
  ``(prefix, sub_hash)``; fire-and-forget, no ack).
- ack: ``{(class_name, op_id): [ok, fail, nbytes]}``, one ok or fail per class
  worker, summed across workers.

Objects leaving the mirror are removed explicitly; removal waits while any get
reads the objects.

Any Mooncake fault degrades to plain eviction (put) or recompute (get).
"""

from __future__ import annotations

import os
import queue
import socket
import sys
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

PUT = "put"
GET = "get"
REMOVE = "remove"
# Most (prefix, sub_hash) objects one planner sends for removal a step.
REMOVE_BATCH = 512

_COUNTERS = (
    "puts",
    "put_keys",
    "put_fail",
    "put_timeout",
    "exported",
    "evicted",
    "not_host",
    "group_desync",
    "gets",
    "get_keys",
    "get_fail",
    "pool_hits",
    "bytes_put",
    "bytes_get",
    "removed",  # pool keys queued for removal (telemetry: mc_removed)
)


def _env(name: str, default: str) -> str:
    from vllm_torchtpu import envs as _tpu_envs
    val = getattr(_tpu_envs, name, "") if hasattr(_tpu_envs, name) else ""
    return str(val) if val != "" else default


def _host(name_or_ip: str) -> str:
    """An env var naming the host (IP2 on exos) or the host itself; IPv6 bracketed."""
    h = os.environ.get(name_or_ip, name_or_ip).strip().strip("[]")
    return f"[{h}]" if ":" in h else h


def _hostport(addr: str) -> str:
    host, sep, port = addr.rpartition(":")
    return f"{_host(host)}:{port}" if sep and host else addr


@dataclass(frozen=True)
class MooncakeConfig:
    enabled: bool = False
    master: str = "127.0.0.1:50051"
    metadata_url: str = "http://127.0.0.1:8080/metadata"
    protocol: str = "tcp"
    device: str = ""
    local_host: str = ""
    segment_bytes: int = 0
    buffer_bytes: int = 512 << 20
    pool_bytes: int = 250 << 30
    low: float = 0.05
    batch: int = 32
    max_ops: int = 4
    put_timeout_s: float = 120.0
    read: bool = True
    staging: int = 64
    get_timeout_s: float = 30.0
    threads: int = 4
    key_prefix: str = "q38c1"
    # Class-coherent export (MooncakeExportGroup); 0 = per-class triggers.
    groups: bool = True
    path: str = ""
    # Copy-not-move (env default on; the dataclass default keeps the legacy
    # move so direct construction is unchanged): a pooled key stays held
    # locally and Raiden's own LRU evicts it. Export runs ahead of eviction
    # over the oldest ``lead`` fraction of capacity instead of the ``low``
    # free-space trigger.
    copy: bool = False
    lead: float = 0.10

    @property
    def reads(self) -> bool:
        return self.enabled and self.read and self.staging > 0

    @classmethod
    def from_env(cls) -> MooncakeConfig:
        p = "VLLM_TPU_OFFLOAD_MOONCAKE"
        return cls(
            enabled=_env(p, "0") not in ("", "0", "false", "False"),
            master=_hostport(_env(f"{p}_MASTER", cls.master)),
            metadata_url=_env(f"{p}_METADATA", "")
            or "http://{}:{}/metadata".format(
                _hostport(_env(f"{p}_MASTER", cls.master)).rpartition(":")[0],
                _env(f"{p}_METADATA_PORT", "8080"),
            ),
            protocol=_env(f"{p}_PROTOCOL", cls.protocol),
            device=_env(f"{p}_DEVICE", ""),
            local_host=_host(_env(f"{p}_LOCAL_HOST", "VLLM_HOST_IP"))
            if os.environ.get(_env(f"{p}_LOCAL_HOST", "VLLM_HOST_IP"))
            or _env(f"{p}_LOCAL_HOST", "")
            else "",
            segment_bytes=int(float(_env(f"{p}_SEGMENT_MB", "0")) * (1 << 20)),
            buffer_bytes=int(float(_env(f"{p}_BUFFER_MB", "512")) * (1 << 20)),
            pool_bytes=int(float(_env(f"{p}_POOL_GB", "250")) * (1 << 30)),
            low=float(_env(f"{p}_LOW", "0.05")),
            batch=max(1, int(_env(f"{p}_BATCH", "32"))),
            max_ops=max(1, int(_env(f"{p}_MAX_OPS", "4"))),
            put_timeout_s=float(_env(f"{p}_PUT_TIMEOUT_S", "120")),
            read=_env(f"{p}_READ", "1") not in ("", "0", "false", "False"),
            staging=max(0, int(_env(f"{p}_STAGING", "64"))),
            get_timeout_s=float(_env(f"{p}_GET_TIMEOUT_S", "30")),
            threads=max(1, int(_env(f"{p}_THREADS", "4"))),
            key_prefix=_env(f"{p}_KEY_PREFIX", "q38c1"),
            groups=_env(f"{p}_GROUPS", "1") not in ("", "0", "false", "False"),
            path=_env(f"{p}_PATH", ""),
            copy=_env(f"{p}_COPY", "1") not in ("", "0", "false", "False"),
            lead=float(_env(f"{p}_LEAD", "0.10")),
        )


def mirror_caps(
    pool_bytes: int, class_host_bytes: list[int], bytes_per_entry: list[int]
) -> list[int]:
    """Pool keys each class may mirror: the pool split in proportion to each
    class's host-tier bytes, in entries of that class."""
    total = sum(class_host_bytes) or 1
    return [
        max(1, int(pool_bytes * hb / total) // max(1, bpe))
        for hb, bpe in zip(class_host_bytes, bytes_per_entry)
    ]


def worker_key(prefix: str, sub_hash: bytes, label: str, rank: int) -> str:
    return f"{prefix}/{sub_hash.hex()}/{label}.{rank}"


# -- scheduler side -------------------------------------------------------------


@dataclass
class PoolOp:
    op_id: int
    kind: str
    keys: list[Any]
    items: list[tuple]
    started: float
    # Put: the sub-hashes pinned for the read. Get: the load's sub-hashes.
    sub_hashes: list[bytes] = field(default_factory=list)
    ok: int = 0
    fail: int = 0
    nbytes: int = 0


class MooncakePoolPlanner:
    """Scheduler-side pool state of one tier-class ``RaidenOffloadingManager``."""

    def __init__(
        self,
        manager: Any,
        class_name: str,
        world: int,
        cfg: MooncakeConfig,
        mirror_cap: int,
        clock=time.monotonic,
    ):
        self._m = manager
        self.class_name = class_name
        self.world = max(1, int(world))
        self.cfg = cfg
        self.mirror_cap = max(1, int(mirror_cap))
        self._clock = clock
        self._epoch = uuid.uuid4().hex[:8]
        self._next_op = 0
        self.ops: dict[int, PoolOp] = {}
        self.mirror: OrderedDict[Any, str] = OrderedDict()
        self.exporting: dict[Any, int] = {}
        self.landed: OrderedDict[Any, None] = OrderedDict()
        self.skip: dict[Any, int] = {}
        self._tick = 0
        self._outbox: list[tuple] = []
        self._done: list[bytes] = []
        self._failed: list[bytes] = []
        self._fail_streak = 0
        self._paused_until = 0.0
        self.counts = dict.fromkeys(_COUNTERS, 0)
        # Class-coherent export (MooncakeExportGroup): set when this class is
        # in a group; op_id -> group op id for the puts the group launched.
        self.group: MooncakeExportGroup | None = None
        self.group_index = 0
        self.op_group: dict[int, int] = {}
        # Objects to remove from Mooncake, and the objects pending gets read
        # ((prefix, sub_hash) -> open get count): those are removed later.
        self._remove: OrderedDict[tuple[str, bytes], None] = OrderedDict()
        self._reading: dict[tuple[str, bytes], int] = {}

    @property
    def reads(self) -> bool:
        return self.cfg.reads

    # -- write path -------------------------------------------------------

    def _free_keys(self, incoming: int) -> int:
        m = self._m
        factor = m._device_block_size_factor
        with m._eviction_lock:
            num_held = len(m._held)
            partial = sum(factor - len(lost) for lost in m._evicted_sub_hashes.values())
        used = (num_held + len(m._inflight_store_keys) + incoming) * factor + partial
        return (m._capacity_keys * factor - used) // factor

    def _open_puts(self) -> int:
        return sum(1 for op in self.ops.values() if op.kind == PUT)

    def can_launch(self) -> bool:
        return (
            self._clock() >= self._paused_until
            and self._open_puts() < self.cfg.max_ops
        )

    def want_keys(self, incoming: int) -> int:
        """Keys to export now so free host keys stay above the low-water mark.
        COPY: the LRU window (in held positions, oldest first) that is within
        ``lead`` of capacity of being evicted; the caller walks it and exports
        the unmirrored keys, at most ``batch``."""
        m = self._m
        if self.cfg.copy:
            return int(m._capacity_keys * self.cfg.lead) - self._free_keys(incoming)
        low = int(m._capacity_keys * self.cfg.low)
        want = low - self._free_keys(incoming) - len(self.exporting)
        return min(want, self.cfg.batch) if want > 0 else 0

    def next_tick(self) -> int:
        self._tick += 1
        if len(self.skip) > 4 * self._m._capacity_keys:
            self.skip.clear()
        return self._tick

    def eligible(self, key: Any, tick: int) -> bool:
        """Held, not in flight anywhere, not partially evicted, not parked.
        Caller holds the manager's _eviction_lock."""
        m = self._m
        if key not in m._held:
            return False
        if key in self.exporting or key in self.landed:
            return False
        if key in m._inflight_store_keys or key in m._evicted_sub_hashes:
            return False
        until = self.skip.get(key)
        if until is not None:
            if until > tick:
                return False
            del self.skip[key]
        return True

    def export_tick(self, incoming: int = 0) -> int:
        """Launch one put op of the oldest held keys when free host keys fall
        under the low-water mark. Returns the keys launched. In a group only
        the leader's call triggers, and the group picks for every member."""
        m = self._m
        if m._held is None:
            return 0
        if self.group is not None:
            return self.group.tick(self, incoming)
        if not self.can_launch():
            return 0
        want = self.want_keys(incoming)
        if want <= 0:
            return 0
        tick = self.next_tick()
        picked: list[Any] = []
        safe = 0
        if self.cfg.copy:
            picked = self._copy_pick(want, tick)
            _, launched = self.launch_put(picked, tick)
            return len(launched)
        with m._eviction_lock:
            for key in m._held:
                if len(picked) + safe >= want:
                    break
                if not self.eligible(key, tick):
                    continue
                if key in self.mirror:
                    # Already pooled (content-addressed): plain LRU may drop it.
                    safe += 1
                    continue
                picked.append(key)
        _, launched = self.launch_put(picked, tick)
        return len(launched)

    def _copy_pick(self, window: int, tick: int) -> list[Any]:
        """COPY: the eligible unmirrored keys among the ``window`` oldest held
        keys, at most ``batch``. Mirrored and in-flight keys use up window
        positions but are not exported again."""
        m = self._m
        picked: list[Any] = []
        with m._eviction_lock:
            for pos, key in enumerate(m._held):
                if pos >= window or len(picked) >= self.cfg.batch:
                    break
                if key in self.mirror or not self.eligible(key, tick):
                    continue
                picked.append(key)
        return picked

    def launch_put(self, picked: list[Any], tick: int) -> tuple[int | None, list[Any]]:
        """Pin ``picked`` (the ones wholly on host and not owned by a live
        job) and queue one put op for them. Returns (op id, keys launched)."""
        m = self._m
        busy = set(m._hash_to_admission)
        picked = [k for k in picked if not any(h in busy for h in m._sub_hashes(k))]
        if not picked:
            return None, []
        host = (m._block_status.HOST, m._block_status.HOST_AND_HBM)
        items: list[tuple] = []
        keys: list[Any] = []
        pinned: list[bytes] = []
        op_id = self._next_op
        prefix = f"{self.cfg.key_prefix}/{self._epoch}/{self.class_name}/{op_id}"
        for key in picked:
            subs = m._sub_hashes(key)
            found = m._store.lookup(subs)  # pins what it finds
            ok = len(found) == len(subs) and all(
                b.status in host and int(getattr(b, "host_block_id", -1)) >= 0
                for _, b in found
            )
            if not ok:
                unpinned = (m._block_status.REMOTE, m._block_status.SHARED_STORAGE)
                held = [h for h, b in found if b.status not in unpinned]
                if held:
                    m._store.release(held)
                self.skip[key] = tick + 64
                self.counts["not_host"] += 1
                continue
            keys.append(key)
            for h, b in found:
                items.append((prefix, h, int(b.host_block_id)))
                pinned.append(h)
        if not keys:
            return None, []
        self._next_op += 1
        self.ops[op_id] = PoolOp(
            op_id, PUT, keys, items, self._clock(), sub_hashes=pinned
        )
        for key in keys:
            self.exporting[key] = op_id
        self._outbox.append((PUT, self.class_name, op_id, items))
        self.counts["puts"] += 1
        self.counts["put_keys"] += len(keys)
        return op_id, keys

    def _finish_put(self, op: PoolOp, success: bool) -> None:
        gop = self.op_group.pop(op.op_id, None)
        if self.cfg.copy and op.sub_hashes:
            # Nothing is evicted by us: the pins only cover the workers' read.
            # Give them back now so Raiden can evict, not once the group ends.
            self._m._store.release(op.sub_hashes)
            op.sub_hashes = []
        if gop is not None and self.group is not None:
            # The group decides once every member's put of this tick ended.
            self.group.on_put_done(gop, self, op, success)
            return
        if success:
            self.commit_put(op, set(op.keys))
        else:
            self.abort_put(op)

    def abort_put(self, op: PoolOp) -> None:
        """Release the pins; the keys stay local and are parked a while."""
        for key in op.keys:
            self.exporting.pop(key, None)
        if op.sub_hashes:
            self._m._store.release(op.sub_hashes)
        self._fail_streak += 1
        if self._fail_streak >= 3:
            self._paused_until = self._clock() + 60.0
            self._fail_streak = 0
        for key in op.keys:
            self.skip[key] = self._tick + 64
        # Workers may have written some objects before the op failed.
        self._queue_remove_items(op.items, op.keys)

    def commit_put(self, op: PoolOp, readable: set) -> None:
        """Release the pins, mirror the ``readable`` keys, evict every key of
        the op locally (COPY: keep them held; Raiden's LRU evicts)."""
        for key in op.keys:
            self.exporting.pop(key, None)
        if op.sub_hashes:
            self._m._store.release(op.sub_hashes)
        self._fail_streak = 0
        self.counts["exported"] += len(op.keys)
        self.counts["bytes_put"] += op.nbytes
        prefix = op.items[0][0] if op.items else ""
        for key in op.keys:
            if key in readable:
                old = self.mirror.pop(key, None)
                self.mirror[key] = prefix
                if old is not None and old != prefix:
                    self.queue_remove(key, old)
            if not self.cfg.copy:
                self.landed[key] = None
            elif key not in readable:
                # Not readable (group desync): park it so the window does
                # not re-export it every step.
                self.skip[key] = self._tick + 64
        unread = [k for k in op.keys if k not in readable]
        if unread:
            self._queue_remove_items(op.items, unread)
        if self.group is None:
            while len(self.mirror) > self.mirror_cap:
                key, old = self.mirror.popitem(last=False)
                self.queue_remove(key, old)
        if not self.cfg.copy:
            self.evict_landed()

    def evict_landed(self) -> None:
        """Evict the pooled keys still held locally; a key pinned by a load
        stays parked and is retried on a later step."""
        if not self.landed:
            return
        m = self._m
        keys = list(self.landed)
        # Not under _eviction_lock: evict fires the eviction callback.
        try:
            m._store.evict(m._expand_keys(keys))
        except Exception as exc:  # noqa: BLE001 - the pool must not stop serving
            logger.warning("mooncake pool[%s]: evict raised: %s", self.class_name, exc)
            return
        with m._eviction_lock:
            gone = [k for k in keys if k not in m._held]
        for key in gone:
            del self.landed[key]
        self.counts["evicted"] += len(gone)

    # -- read path --------------------------------------------------------

    def pooled(self, key: Any) -> str | None:
        return self.mirror.get(key) if self.reads else None

    def submit_get(
        self, job_id: int, sub_hashes: list[bytes], device_rows: list[int], keys
    ) -> bool:
        """One get op for a load's pooled sub-hashes (prefix by key)."""
        m = self._m
        items = []
        for h, row in zip(sub_hashes, device_rows):
            parsed = m._sub_hash_to_offload_key(h)
            prefix = self.mirror.get(parsed[0]) if parsed is not None else None
            if prefix is None:
                return False
            items.append((prefix, h, int(row)))
        op_id = self._next_op
        self._next_op += 1
        self.ops[op_id] = PoolOp(
            op_id, GET, list(keys), items, self._clock(), sub_hashes=list(sub_hashes)
        )
        self._outbox.append((GET, self.class_name, op_id, items))
        for prefix, h, _ in items:
            obj = (prefix, h)
            self._reading[obj] = self._reading.get(obj, 0) + 1
        self.counts["gets"] += 1
        self.counts["get_keys"] += len(keys)
        for key in keys:
            # Refresh pool recency of a key that is being reused.
            prefix = self.mirror.pop(key, None)
            if prefix is not None:
                self.mirror[key] = prefix
            if self.group is not None:
                self.group.touch(key)
        return True

    def _finish_get(self, op: PoolOp, success: bool) -> None:
        for prefix, h, _ in op.items:
            obj = (prefix, h)
            n = self._reading.get(obj, 0) - 1
            if n > 0:
                self._reading[obj] = n
            else:
                self._reading.pop(obj, None)
        if success:
            self._done.extend(op.sub_hashes)
            self.counts["bytes_get"] += op.nbytes
            return
        self._failed.extend(op.sub_hashes)
        self.counts["get_fail"] += 1
        for key in op.keys:
            # Likely evicted from the pool: stop offering it (in every class
            # of the group, so no class reads a block its partners lost).
            prefix = self.mirror.pop(key, None)
            if prefix is not None:
                self.queue_remove(key, prefix)
            if self.group is not None:
                self.group.drop(block_hash_of(key))

    def has_results(self) -> bool:
        return bool(self._done or self._failed)

    def take_results(self) -> tuple[list[bytes], list[bytes]]:
        done, failed = self._done, self._failed
        self._done, self._failed = [], []
        return done, failed

    # -- acks, step, wire -------------------------------------------------

    def on_ack(self, op_id: int, ok: int, fail: int, nbytes: int = 0) -> None:
        op = self.ops.get(op_id)
        if op is None:
            return  # timed out earlier: the late ack is ignored
        op.ok += ok
        op.fail += fail
        op.nbytes += nbytes
        if op.ok + op.fail < self.world:
            return
        del self.ops[op_id]
        success = op.fail == 0
        if op.kind == PUT:
            if not success:
                self.counts["put_fail"] += 1
            self._finish_put(op, success)
        else:
            self._finish_get(op, success)

    def step(self) -> None:
        """Per scheduler step: time out put ops, retry parked evictions, and
        export if the host tier is short of room."""
        now = self._clock()
        for op in [o for o in self.ops.values() if o.kind == PUT]:
            if now - op.started > self.cfg.put_timeout_s:
                del self.ops[op.op_id]
                self.counts["put_timeout"] += 1
                self._finish_put(op, False)
        if self.landed:
            self.evict_landed()
        self.export_tick(0)

    def take_wire_ops(self) -> list[tuple]:
        out, self._outbox = self._outbox, []
        return out

    # -- removal ----------------------------------------------------------

    def queue_remove(self, key: Any, prefix: str) -> None:
        """``key`` left the mirror: remove its objects (every sub-hash; each
        worker adds its labels and ranks) from Mooncake."""
        if not prefix or self.mirror.get(key) == prefix:
            return
        for h in self._m._sub_hashes(key):
            self._remove[(prefix, h)] = None
        self.counts["removed"] += 1

    def _queue_remove_items(self, items: list[tuple], keys: list[Any]) -> None:
        """Remove the objects of ``items`` (put items) that belong to ``keys``."""
        if not items or not keys:
            return
        prefix = items[0][0]
        for key in dict.fromkeys(keys):
            self.queue_remove(key, prefix)

    def take_remove_ops(self, limit: int = REMOVE_BATCH) -> list[tuple]:
        """At most one remove op of up to ``limit`` objects (call once per
        step). Objects a pending get reads, or mirrored again, wait."""
        if not self._remove:
            return []
        items: list[tuple] = []
        for obj in list(self._remove):
            if len(items) >= limit:
                break
            if obj in self._reading:
                continue  # removed after the get finishes
            del self._remove[obj]
            items.append(obj)
        if not items:
            return []
        op_id = self._next_op
        self._next_op += 1
        return [(REMOVE, self.class_name, op_id, items)]

    def stats(self) -> dict[str, int]:
        return dict(
            self.counts,
            mirror=len(self.mirror),
            exporting=len(self.exporting),
            remove_queued=len(self._remove),
            landed_held=len(self.landed),
            ops=len(self.ops),
            paused=int(self._clock() < self._paused_until),
        )


def block_hash_of(key: Any) -> bytes:
    """The block hash of an OffloadKey (its last 4 bytes are the group)."""
    return bytes(key[:-4])


def key_of(block_hash: bytes, group: int) -> Any:
    from vllm.v1.kv_offload.base import make_offload_key

    return make_offload_key(block_hash, group)


@dataclass
class _GroupOp:
    gop_id: int
    hashes: list[bytes]
    # Block hashes every member exported in full: the only readable ones.
    complete: set[bytes]
    pending: set[tuple[int, int]]  # (member index, op id)
    done: list[tuple[MooncakePoolPlanner, PoolOp]] = field(default_factory=list)
    failed: bool = False


class MooncakeExportGroup:
    """Class-coherent export over the tier classes of one key space.

    Classes whose keys share block hashes (token-block classes: main, keys;
    checkpoint classes: gdn-ab, gdn-c, ple) must keep the same blocks: a main
    block whose keys partner is gone is useless. The leader (first member)
    alone runs the low-water trigger and picks block hashes from its oldest
    held keys; every member exports its keys of exactly those hashes in the
    same tick. A member that does not hold a hash's keys wholly on host skips
    them (``group_desync``). Local eviction waits for every member's put; any
    failure releases all and keeps the hash local everywhere. A hash is
    mirrored (readable) only in full, and leaves every member's mirror at
    once (cap, failed get).
    """

    def __init__(
        self,
        name: str,
        members: list[tuple[MooncakePoolPlanner, tuple[int, ...]]],
    ):
        assert members
        self.name = name
        self.members = members
        self.leader = members[0][0]
        self.cap = max(
            1, min(p.mirror_cap // max(1, len(groups)) for p, groups in members)
        )
        self.mirror: OrderedDict[bytes, None] = OrderedDict()
        self.skip: dict[bytes, int] = {}
        self.gops: dict[int, _GroupOp] = {}
        self._next = 0
        for i, (planner, _) in enumerate(members):
            planner.group = self
            planner.group_index = i

    def keys_of(self, i: int, block_hash: bytes) -> list[Any]:
        return [key_of(block_hash, g) for g in self.members[i][1]]

    def tick(self, caller: MooncakePoolPlanner, incoming: int) -> int:
        """Leader only: pick block hashes and launch every member's put."""
        if caller is not self.leader:
            return 0
        lead = self.leader
        m = lead._m
        if not lead.can_launch() or any(
            not p.can_launch() for p, _ in self.members[1:]
        ):
            return 0
        want = lead.want_keys(incoming)
        if want <= 0:
            return 0
        ticks = [p.next_tick() for p, _ in self.members]
        tick = ticks[0]
        if len(self.skip) > 4 * m._capacity_keys:
            self.skip.clear()
        busy_hashes = {
            block_hash_of(k) for p, _ in self.members for k in p.exporting
        }
        hashes: list[bytes] = []
        count = 0
        seen: set[bytes] = set()
        copy = lead.cfg.copy
        with m._eviction_lock:
            for pos, key in enumerate(m._held):
                if copy:
                    # want = LRU window in held positions; count = keys picked.
                    if pos >= want or count >= lead.cfg.batch:
                        break
                elif count >= want:
                    break
                bh = block_hash_of(key)
                if bh in seen:
                    continue
                seen.add(bh)
                until = self.skip.get(bh)
                if until is not None:
                    if until > tick:
                        continue
                    del self.skip[bh]
                if bh in busy_hashes:
                    continue
                lead_keys = self.keys_of(0, bh)
                if bh in self.mirror:
                    if not copy:
                        count += len(lead_keys)  # already pooled in full
                    continue
                if not all(lead.eligible(k, tick) for k in lead_keys):
                    continue
                hashes.append(bh)
                count += len(lead_keys)
        if not hashes:
            return 0
        complete = set(hashes)
        pending: set[tuple[int, int]] = set()
        launched_total = 0
        gop_id = self._next
        for i, (planner, _) in enumerate(self.members):
            pm = planner._m
            keys: list[Any] = []
            with pm._eviction_lock:
                for bh in hashes:
                    own = self.keys_of(i, bh)
                    have = [k for k in own if planner.eligible(k, ticks[i])]
                    if len(have) < len(own):
                        complete.discard(bh)
                        if i:
                            planner.counts["group_desync"] += 1
                    keys.extend(have)
            op_id, launched = planner.launch_put(keys, ticks[i])
            got = set(launched)
            for k in keys:
                if k not in got:
                    complete.discard(block_hash_of(k))
                    if i:
                        planner.counts["group_desync"] += 1
            if op_id is not None:
                pending.add((i, op_id))
                planner.op_group[op_id] = gop_id
                launched_total += len(launched)
        if not pending:
            return 0
        self._next += 1
        self.gops[gop_id] = _GroupOp(gop_id, hashes, complete, pending)
        return launched_total

    def on_put_done(
        self, gop_id: int, planner: MooncakePoolPlanner, op: PoolOp, success: bool
    ) -> None:
        g = self.gops.get(gop_id)
        if g is None:
            planner.abort_put(op)
            return
        g.pending.discard((planner.group_index, op.op_id))
        g.done.append((planner, op))
        g.failed |= not success
        if g.pending:
            return
        del self.gops[gop_id]
        if g.failed:
            for p, o in g.done:
                p.abort_put(o)
            for bh in g.hashes:
                self.skip[bh] = self.leader._tick + 64
            return
        if self.leader.cfg.copy:
            for bh in g.hashes:
                if bh not in g.complete:  # stays local, not readable: park
                    self.skip[bh] = self.leader._tick + 64
        for bh in g.hashes:  # oldest first: the cap drops the oldest
            if bh not in g.complete:
                continue
            self.mirror.pop(bh, None)
            self.mirror[bh] = None
        for p, o in g.done:
            p.commit_put(o, {k for k in o.keys if block_hash_of(k) in g.complete})
        while len(self.mirror) > self.cap:
            self.drop(next(iter(self.mirror)))

    def drop(self, block_hash: bytes) -> None:
        """Forget a pooled hash in every member's mirror and remove its
        objects from Mooncake."""
        self.mirror.pop(block_hash, None)
        for i, (planner, _) in enumerate(self.members):
            for k in self.keys_of(i, block_hash):
                prefix = planner.mirror.pop(k, None)
                if prefix is not None:
                    planner.queue_remove(k, prefix)

    def touch(self, key: Any) -> None:
        bh = block_hash_of(key)
        if bh in self.mirror:
            self.mirror.move_to_end(bh)


# -- worker side ----------------------------------------------------------------


def _import_store_cls(cfg: MooncakeConfig):
    if cfg.path and cfg.path not in sys.path:
        sys.path.insert(0, cfg.path)
    from mooncake.store import MooncakeDistributedStore

    return MooncakeDistributedStore


def _local_host(cfg: MooncakeConfig) -> str:
    if cfg.local_host:
        return cfg.local_host
    try:
        return socket.gethostbyname(socket.gethostname())
    except OSError:
        return "127.0.0.1"


def _wait_future(fut: Any) -> None:
    """Block on a tpu_sync copy future; raise on a reported error."""
    if fut is None:
        return
    for name in ("wait", "Await", "result"):
        fn = getattr(fut, name, None)
        if callable(fn):
            res = fn()
            break
    else:
        res = None
    err = getattr(fut, "error_message", None)
    if callable(err):
        err = err()
    if err:
        raise RuntimeError(f"h2d failed: {err}")
    if res is False:
        raise RuntimeError("h2d failed")


@dataclass
class _Run:
    """One op on one class worker."""

    key: tuple[str, int]
    kind: str
    started: float
    state: str = "run"  # run | h2d | done | abandoned


class MooncakeWorkerAgent:
    """Worker-process Mooncake client serving put/get ops for its class workers.

    ``class_workers``: class name -> list of ``(label, worker)``; a worker has
    ``_mgr`` (tpu_sync KVCacheManager, None until registered),
    ``_device_tensors`` (list of [tensor]), ``_rank`` and ``_mc_staging``
    (``(first host block, count)``, count 0 = no reads).
    """

    def __init__(
        self,
        cfg: MooncakeConfig,
        class_workers: dict[str, list[tuple[str, Any]]],
        store: Any = None,
        clock=time.monotonic,
    ):
        self.cfg = cfg
        self.class_workers = class_workers
        self._store = store
        self._store_failed = False
        self._clock = clock
        self._lock = threading.Lock()
        self._staging_locks: dict[str, threading.Lock] = {}
        # Daemon threads: a hung Mooncake call must never block process exit.
        self._queue: queue.Queue = queue.Queue()
        self._threads = [
            threading.Thread(target=self._loop, name=f"mooncake-c1-{i}", daemon=True)
            for i in range(cfg.threads)
        ]
        for t in self._threads:
            t.start()
        self._acks: dict[tuple[str, int], list[int]] = {}
        self._runs: list[_Run] = []
        self.removed = 0
        self.remove_fail = 0
        self._remove_fail_batches = 0

    # -- store --------------------------------------------------------------

    def _get_store(self) -> Any:
        with self._lock:
            if self._store is not None or self._store_failed:
                return self._store
            try:
                cls = _import_store_cls(self.cfg)
                # Bind the transfer engine's TCP listener to this host's address:
                # wildcard binds fail on the IPv6-only TPU pods.
                os.environ.setdefault(
                    "MC_TCP_BIND_ADDRESS", _local_host(self.cfg).strip("[]")
                )
                store = cls()
                rc = store.setup(
                    _local_host(self.cfg),
                    self.cfg.metadata_url,
                    self.cfg.segment_bytes,
                    self.cfg.buffer_bytes,
                    self.cfg.protocol,
                    self.cfg.device,
                    self.cfg.master,
                )
                if rc != 0:
                    raise RuntimeError(f"setup returned {rc}")
                self._store = store
                logger.info(
                    "mooncake pool: client up (master %s, metadata %s, %s)",
                    self.cfg.master,
                    self.cfg.metadata_url,
                    self.cfg.protocol,
                )
            except Exception as exc:  # noqa: BLE001
                self._store_failed = True
                logger.error("mooncake pool: client setup failed, pool off: %s", exc)
            return self._store

    # -- ops ----------------------------------------------------------------

    def submit(self, ops: list[tuple]) -> None:
        for kind, class_name, op_id, items in ops:
            workers = self.class_workers.get(class_name, [])
            if kind == REMOVE:
                if workers and items:
                    self._queue.put((None, workers, items))
                continue
            for label, worker in workers:
                run = _Run((class_name, op_id), kind, self._clock())
                with self._lock:
                    self._runs.append(run)
                self._queue.put((run, label, worker, items))

    def _loop(self) -> None:
        while True:
            task = self._queue.get()
            if task is None:
                return
            if task[0] is None:
                self._remove(task[1], task[2])
            else:
                self._run(*task)

    def _ack(self, run: _Run, ok: bool, nbytes: int = 0) -> None:
        with self._lock:
            if run.state in ("done", "abandoned"):
                return
            run.state = "done"
            a = self._acks.setdefault(run.key, [0, 0, 0])
            a[0 if ok else 1] += 1
            a[2] += nbytes

    def _run(self, run: _Run, label: str, worker: Any, items: list[tuple]) -> None:
        try:
            store = self._get_store()
            mgr = getattr(worker, "_mgr", None)
            if store is None or mgr is None:
                self._ack(run, False)
                return
            if run.kind == PUT:
                self._ack(run, True, self._put(store, mgr, label, worker, items))
            else:
                self._ack(run, *self._get(run, store, mgr, label, worker, items))
        except Exception as exc:  # noqa: BLE001 - a pool fault must not stop serving
            logger.warning(
                "mooncake pool: %s op %s on %s failed: %s",
                run.kind,
                run.key,
                label,
                exc,
            )
            self._ack(run, False)

    def _remove(self, workers: list[tuple[str, Any]], items: list[tuple]) -> None:
        """Fire-and-forget: remove this process's objects of ``items`` (every
        class worker label and rank). Failures are only logged."""
        try:
            store = self._get_store()
            if store is None:
                return
            keys = [
                worker_key(prefix, sub_hash, label, worker._rank)
                for label, worker in workers
                for prefix, sub_hash in items
            ]
            # force: a read in the last lease period (10 s) would block a plain
            # remove, and these keys are no longer mirrored or being read.
            res = store.batch_remove(keys, force=True)
            fails = sum(1 for r in (res or []) if int(r) != 0)
            with self._lock:
                self.removed += len(keys) - fails
                self.remove_fail += fails
                if fails:
                    self._remove_fail_batches += 1
                    loud = (
                        self._remove_fail_batches <= 10
                        or self._remove_fail_batches % 100 == 0
                    )
            # Missing objects (already evicted, put never landed) fail too:
            # log the first failing batches, then every 100th.
            if fails and loud:
                logger.warning(
                    "mooncake pool: remove %d of %d objects failed (total failed %d)",
                    fails,
                    len(keys),
                    self.remove_fail,
                )
        except Exception as exc:  # noqa: BLE001 - a pool fault must not stop serving
            with self._lock:
                self.remove_fail += len(items) * len(workers)
            logger.warning(
                "mooncake pool: remove of %d items failed: %s", len(items), exc
            )

    def _put(self, store, mgr, label, worker, items) -> int:
        sizes = self.layer_row_bytes(worker)
        nbytes = 0
        for prefix, sub_hash, host_block in items:
            parts = [
                mgr.read_block_bytes(layer, host_block)
                for layer in range(len(sizes))
            ]
            if [len(p) for p in parts] != sizes:
                # A get checks lengths against the device rows: a put that
                # could never be read back is refused here, loudly.
                raise RuntimeError(
                    f"host block bytes {[len(p) for p in parts]} != device row "
                    f"bytes {sizes}"
                )
            key = worker_key(prefix, sub_hash, label, worker._rank)
            put_parts = getattr(store, "put_parts", None)
            rc = (
                put_parts(key, *parts) if put_parts else store.put(key, b"".join(parts))
            )
            if rc != 0:
                raise RuntimeError(f"put {key} returned {rc}")
            nbytes += sum(len(p) for p in parts)
        return nbytes

    @staticmethod
    def layer_row_bytes(worker) -> list[int]:
        sizes = getattr(worker, "_mc_row_bytes", None)
        if sizes is None:
            sizes = []
            for (t, *_rest) in worker._device_tensors:
                row = t[0]
                sizes.append(int(row.numel()) * int(row.element_size()))
            worker._mc_row_bytes = sizes
        return sizes

    def _get(self, run, store, mgr, label, worker, items) -> tuple[bool, int]:
        base, count = getattr(worker, "_mc_staging", (0, 0))
        if count <= 0:
            return False, 0
        sizes = self.layer_row_bytes(worker)
        total = sum(sizes)
        lock = self._staging_locks.setdefault(label, threading.Lock())
        nbytes = 0
        with lock:
            for start in range(0, len(items), count):
                chunk = items[start : start + count]
                for i, (prefix, sub_hash, _row) in enumerate(chunk):
                    key = worker_key(prefix, sub_hash, label, worker._rank)
                    data = store.get(key)
                    if not data or len(data) != total:
                        logger.warning(
                            "mooncake pool: get %s: %d bytes, want %d",
                            key,
                            len(data or b""),
                            total,
                        )
                        return False, nbytes
                    view = memoryview(data)
                    off = 0
                    for layer, size in enumerate(sizes):
                        mgr.write_block_bytes(
                            layer, base + i, bytes(view[off : off + size])
                        )
                        off += size
                    nbytes += total
                with self._lock:
                    if run.state != "run":
                        return False, nbytes  # abandoned by the watchdog
                    run.state = "h2d"
                fut = mgr.h2d(
                    [base + i for i in range(len(chunk))], [row for _, _, row in chunk]
                )
                _wait_future(fut)
                with self._lock:
                    if run.state == "h2d":
                        run.state = "run"
        return True, nbytes

    def poll(self) -> dict[tuple[str, int], list[int]]:
        """Acks ready to ship; also abandons get runs past the timeout (never
        one already writing HBM)."""
        now = self._clock()
        with self._lock:
            for run in self._runs:
                if (
                    run.kind == GET
                    and run.state == "run"
                    and now - run.started > self.cfg.get_timeout_s
                ):
                    a = self._acks.setdefault(run.key, [0, 0, 0])
                    a[1] += 1
                    run.state = "abandoned"
            self._runs = [r for r in self._runs if r.state not in ("done", "abandoned")]
            acks, self._acks = self._acks, {}
        return acks

    def shutdown(self) -> None:
        for _ in self._threads:
            self._queue.put(None)


def merge_acks(dst: dict, src: dict) -> dict:
    for k, v in src.items():
        a = dst.setdefault(k, [0, 0, 0])
        for i in range(3):
            a[i] += v[i]
    return dst
