# SPDX-License-Identifier: Apache-2.0
"""Prefix-cache block census of the scheduler's KV block pool (VLLM_TPU_HBM_CENSUS_S, engine core).

Logging only. With ``VLLM_TPU_HBM_CENSUS_S=P`` (seconds, > 0), every P seconds after a schedule pass the engine core
walks every block ID of each block pool and logs one ``HBM census`` line that puts each ID in exactly one class:

- ``running``: held by a request in ``Scheduler.running``.
- ``loading``: held by a request waiting for a host-tier or remote load (``WAITING_FOR_REMOTE_KVS``).
- ``pd_held``: held by a finished request whose blocks wait for the P/D transfer (freed when sending finishes).
- ``waiting``: held by any other waiting request (preempted, or holding blocks before it runs).
- ``ckpt_pinned``: a Mamba checkpoint pinned by a live request until its free (``mamba_checkpoint_retention``).
- ``touch_pin``: pinned only by an arrival-touch pin of a waiting request (``arrival_touch``).
- ``ref_other``: referenced, no holder found above.
- ``parked``: out of the free queue while its victim store runs (``VLLM_TPU_OFFLOAD_VICTIM_ASYNC``).
- ``free``: in the free queue with no hash (nothing cached).
- ``cached``: in the free queue with a hash, split by what it holds: attention groups (``attn``), Mamba state
  groups (``ckpt``) and the superseded part of those (``ckpt_super``, ``mamba_checkpoint_retention.is_superseded``).

Held classes are split the same way (attention / state ID counts), and every class reports its IDs per KV cache
group. Cached blocks also report their age since they entered the free queue (seconds, quantiles and the oldest,
i.e. the HBM retention of the LRU head), per kind.

The census also counts every prefix-cache eviction (``BlockPool._maybe_evict_cached_block`` on a hashed block) by
cause and kind, with the block's age since its last free: ``alloc`` (inside ``get_new_blocks``: the victim path),
``topup`` (the victim-async evict-ahead), ``other`` (decode-checkpoint retirement, failed-load invalidation and any
other caller). The counts in a line cover the window since the previous line.

A one-time ``HBM census groups`` line names each KV cache group: index, manager, block size, layer count.

Cost: one pass over the pool's IDs (about 8.7k on the served prefill) and over the live requests' block lists per
line, timed in the line (``us=``); a dict store per freed block and a counter per eviction in between. Nothing
here changes which block is allocated, freed, evicted or stored.
"""

from __future__ import annotations

import bisect
import time
from collections import Counter, defaultdict

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_PATCH_FLAG = "_tpu_hbm_census_patch"
_clock = time.monotonic

# Age histogram bucket upper edges, seconds; the last bucket is open.
AGE_EDGES = (10.0, 30.0, 60.0, 120.0, 240.0, 480.0, 960.0)
HELD_CLASSES = (
    "running",
    "loading",
    "pd_held",
    "waiting",
    "ckpt_pinned",
    "touch_pin",
    "ref_other",
)
FREE_CLASSES = ("parked", "free")
KINDS = ("attn", "ckpt", "ckpt_super")


class Census:
    """Free stamps, the eviction record and the period of the census lines (one per engine core)."""

    def __init__(self, period_s: float):
        self.period_s = period_s
        self.next_at = 0.0
        # block id -> monotonic time it last entered a free queue.
        self.freed_at: dict[int, float] = {}
        # (cause, kind) -> count, and age histograms (len(AGE_EDGES) + 1 buckets plus unknown age).
        self.evicted: Counter = Counter()
        self.evict_age: dict[tuple[str, str], list[int]] = defaultdict(
            lambda: [0] * (len(AGE_EDGES) + 2)
        )
        self.evict_age_sum: Counter = Counter()
        self.in_topup = 0
        self.lines = 0
        self.groups_logged = False
        # group id -> "attn" | "state" | "other", set from the coordinator on the first line.
        self.group_kind: dict[int, str] = {}

    # -- record ------------------------------------------------------------------

    def on_freed(self, blocks, now: float) -> None:
        for b in blocks:
            if not b.is_null:
                self.freed_at[b.block_id] = now

    def kind_of_hash(self, block_hash) -> str:
        from vllm.v1.core.kv_cache_utils import get_group_id

        kind = self.group_kind.get(get_group_id(block_hash), "attn")
        if kind != "state":
            return "attn" if kind == "attn" else "other"
        from vllm_torchtpu.core import mamba_checkpoint_retention as retention

        return "ckpt_super" if retention.is_superseded(block_hash) else "ckpt"

    def on_evict(self, block, now: float) -> None:
        from vllm_torchtpu.offload import victim

        cause = "alloc" if victim._IN_ALLOC else ("topup" if self.in_topup else "other")
        kind = self.kind_of_hash(block.block_hash)
        key = (cause, kind)
        self.evicted[key] += 1
        freed = self.freed_at.get(block.block_id)
        hist = self.evict_age[key]
        if freed is None:
            hist[-1] += 1
        else:
            age = now - freed
            hist[bisect.bisect_left(AGE_EDGES, age)] += 1
            self.evict_age_sum[key] += age

    # -- census ------------------------------------------------------------------

    def due(self, now: float) -> bool:
        if now < self.next_at:
            return False
        self.next_at = now + self.period_s
        return True

    def take_evictions(self) -> str:
        parts = []
        for (cause, kind), n in sorted(self.evicted.items()):
            hist = self.evict_age[(cause, kind)]
            known = n - hist[-1]
            mean = self.evict_age_sum[(cause, kind)] / known if known else 0.0
            parts.append(
                f"{cause}.{kind}={n}(mean_age_s={mean:.0f} hist={'/'.join(str(h) for h in hist)})"
            )
        self.evicted.clear()
        self.evict_age.clear()
        self.evict_age_sum.clear()
        return " ".join(parts) or "none"


def _quantiles(values: list[float]) -> str:
    if not values:
        return "n/a"
    values.sort()
    n = len(values)

    def q(p: float) -> float:
        return values[min(n - 1, int(p * n))]

    return f"p10={q(0.10):.0f} p50={q(0.50):.0f} p90={q(0.90):.0f} max={values[-1]:.0f}"


def _group_kinds(coordinator) -> dict[int, str]:
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager

    kinds = {}
    for gid, manager in enumerate(coordinator.single_type_managers):
        if isinstance(manager, MambaManager):
            kinds[gid] = "state"
        else:
            kinds[gid] = "attn"
    return kinds


def describe_groups(scheduler) -> str:
    coordinator = scheduler.kv_cache_manager.coordinator
    parts = []
    for gid, manager in enumerate(coordinator.single_type_managers):
        spec = manager.kv_cache_spec
        layers = None
        groups = getattr(scheduler, "kv_cache_config", None)
        if groups is not None and gid < len(groups.kv_cache_groups):
            layers = len(groups.kv_cache_groups[gid].layer_names)
        parts.append(
            f"g{gid}={type(manager).__name__}:{type(spec).__name__}:bs{spec.block_size}"
            f":layers{layers}:pool{id(manager.block_pool) & 0xFFFF:04x}"
        )
    return " ".join(parts)


def holders(scheduler, census: Census) -> dict[int, tuple[str, int]]:
    """block id -> (holder class, group id) for every block a live request or pin holds; the first class in
    HELD_CLASSES order wins when several hold one block."""
    from vllm.v1.request import RequestStatus

    coordinator = scheduler.kv_cache_manager.coordinator
    managers = list(enumerate(coordinator.single_type_managers))
    rank = {c: i for i, c in enumerate(HELD_CLASSES)}
    out: dict[int, tuple[str, int]] = {}

    def mark(blocks, cls: str, gid: int) -> None:
        r = rank[cls]
        for b in blocks:
            if b is None or b.is_null:
                continue
            prev = out.get(b.block_id)
            if prev is None or rank[prev[0]] > r:
                out[b.block_id] = (cls, gid)

    running = {id(r) for r in scheduler.running}
    for rid, request in list(scheduler.requests.items()):
        if id(request) in running:
            cls = "running"
        elif request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
            cls = "loading"
        elif RequestStatus.is_finished(request.status):
            cls = "pd_held"
        else:
            cls = "waiting"
        for gid, manager in managers:
            blocks = manager.req_to_blocks.get(rid)
            if blocks:
                mark(blocks, cls, gid)
    for gid, manager in managers:
        pinned = manager.__dict__.get("_tpu_pinned_checkpoints")
        if pinned:
            for blocks in list(pinned.values()):
                mark(blocks, "ckpt_pinned", gid)
    pins = scheduler.__dict__.get("_tpu_arrival_touch")
    if pins is not None and getattr(pins, "pins", None):
        for pin in list(pins.pins.values()):
            for gid, blocks in enumerate(pin.groups):
                mark(blocks, "touch_pin", gid)
    return out


def parked_ids() -> set[int]:
    from vllm_torchtpu.offload import raiden_connector

    vasync = raiden_connector._VASYNC
    if vasync is None:
        return set()
    return {b.block_id for rec in list(vasync.parked.values()) for b in rec.blocks}


def census_line(scheduler, census: Census, now: float) -> str:
    """One census over every block pool of the scheduler (see the module docstring)."""
    t0 = time.perf_counter()
    coordinator = scheduler.kv_cache_manager.coordinator
    if not census.group_kind:
        census.group_kind = _group_kinds(coordinator)
    held = holders(scheduler, census)
    parked = parked_ids()
    pools = {}
    for manager in coordinator.single_type_managers:
        pools.setdefault(id(manager.block_pool), manager.block_pool)
    from vllm.v1.core.kv_cache_utils import get_group_id

    lines = []
    for pool in pools.values():
        counts: Counter = Counter()
        per_group: dict[str, Counter] = defaultdict(Counter)
        hashed_held: Counter = Counter()
        ages: dict[str, list[float]] = defaultdict(list)
        age_hist: dict[str, list[int]] = defaultdict(lambda: [0] * (len(AGE_EDGES) + 1))
        total = 0
        for block in pool.blocks:
            if block.is_null:
                continue
            total += 1
            bid = block.block_id
            block_hash = block.block_hash
            if block.ref_cnt > 0:
                cls, gid = held.get(bid, ("ref_other", -1))
                if gid < 0 and block_hash is not None:
                    gid = get_group_id(block_hash)
                kind = census.group_kind.get(gid, "other") if gid >= 0 else "other"
                counts[f"{cls}.{kind}"] += 1
                per_group[cls][gid] += 1
                if block_hash is not None:
                    hashed_held[cls] += 1
                continue
            if bid in parked:
                counts["parked"] += 1
                continue
            if block_hash is None:
                counts["free"] += 1
                continue
            gid = get_group_id(block_hash)
            kind = census.kind_of_hash(block_hash)
            counts[f"cached.{kind}"] += 1
            per_group["cached"][gid] += 1
            freed = census.freed_at.get(bid)
            if freed is not None:
                age = now - freed
                ages[kind].append(age)
                age_hist[kind][bisect.bisect_left(AGE_EDGES, age)] += 1
        queue = pool.free_block_queue
        head = queue.fake_free_list_head.next_free_block
        head_age = "n/a"
        if head is not None and head is not queue.fake_free_list_tail:
            freed = census.freed_at.get(head.block_id)
            if freed is not None:
                head_age = f"{now - freed:.0f}"
        cls_part = " ".join(f"{k}={v}" for k, v in sorted(counts.items()))
        grp_part = " ".join(
            f"{cls}:" + ",".join(f"g{g}={n}" for g, n in sorted(c.items()))
            for cls, c in sorted(per_group.items())
        )
        hashed_part = (
            ",".join(f"{k}={v}" for k, v in sorted(hashed_held.items())) or "none"
        )
        age_part = " ".join(
            f"age.{kind}[{_quantiles(ages[kind])} hist={'/'.join(str(h) for h in age_hist[kind])}]"
            for kind in KINDS
            if ages.get(kind)
        )
        lines.append(
            f"pool={id(pool) & 0xFFFF:04x} ids={total} free_queue={queue.num_free_blocks} head_age_s={head_age} "
            f"{cls_part} held_hashed[{hashed_part}] groups[{grp_part}] {age_part}"
        )
    nreq = Counter()
    running = {id(r) for r in scheduler.running}
    from vllm.v1.request import RequestStatus

    for request in list(scheduler.requests.values()):
        if id(request) in running:
            nreq["running"] += 1
        elif request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
            nreq["loading"] += 1
        elif RequestStatus.is_finished(request.status):
            nreq["pd_held"] += 1
        else:
            nreq["waiting"] += 1
    pins = scheduler.__dict__.get("_tpu_arrival_touch")
    if pins is not None:
        nreq["touch_pins"] = len(getattr(pins, "pins", {}) or {})
    req_part = " ".join(f"{k}={v}" for k, v in sorted(nreq.items()))
    from vllm_torchtpu.core import mamba_checkpoint_retention as retention

    us = int((time.perf_counter() - t0) * 1e6)
    census.lines += 1
    return (
        f"HBM census n={census.lines} t={time.time():.1f} reqs[{req_part}] "
        + " | ".join(lines)
        + f" | evictions[{census.take_evictions()}] ckpt_super_fronted={retention.superseded_fronted} us={us}"
    )


_CENSUS: Census | None = None


def _wrap_top_up(census: Census) -> None:
    """Marks the victim-async evict-ahead so its evictions count as ``topup``."""
    from vllm_torchtpu.offload import raiden_connector

    cls = raiden_connector._VictimAsync
    if getattr(cls.top_up, _PATCH_FLAG, False):
        return
    orig_top_up = cls.top_up

    def top_up(self, step):
        census.in_topup += 1
        try:
            return orig_top_up(self, step)
        finally:
            census.in_topup -= 1

    setattr(top_up, _PATCH_FLAG, True)
    cls.top_up = top_up


def active() -> Census | None:
    return _CENSUS


def patch_hbm_census() -> None:
    """Wraps Scheduler.schedule, BlockPool._maybe_evict_cached_block, the free queue's append paths and the
    victim-async top-up. Installs nothing unless VLLM_TPU_HBM_CENSUS_S > 0. Idempotent."""
    global _CENSUS
    period = float(envs.VLLM_TPU_HBM_CENSUS_S)
    if period <= 0:
        return
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue
    from vllm.v1.core.sched.scheduler import Scheduler

    if getattr(Scheduler.schedule, _PATCH_FLAG, False):
        return
    census = Census(period)
    _CENSUS = census

    for name in ("append", "append_n", "prepend_n"):
        orig = FreeKVCacheBlockQueue.__dict__.get(name)
        if orig is None:
            continue

        def wrapped(self, arg, _orig=orig, _many=name != "append"):
            out = _orig(self, arg)
            census.on_freed(arg if _many else (arg,), _clock())
            return out

        setattr(wrapped, _PATCH_FLAG, True)
        setattr(FreeKVCacheBlockQueue, name, wrapped)

    orig_evict = BlockPool._maybe_evict_cached_block

    def _maybe_evict_cached_block(self, block):
        if block.block_hash is not None and not block.is_null:
            census.on_evict(block, _clock())
        return orig_evict(self, block)

    setattr(_maybe_evict_cached_block, _PATCH_FLAG, True)
    BlockPool._maybe_evict_cached_block = _maybe_evict_cached_block

    orig_schedule = Scheduler.schedule

    def schedule(self, *args, **kwargs):
        out = orig_schedule(self, *args, **kwargs)
        now = _clock()
        if census.due(now):
            try:
                if not census.groups_logged:
                    census.groups_logged = True
                    # The connector module is loaded by now (the scheduler built its connector).
                    _wrap_top_up(census)
                    logger.info("HBM census groups %s", describe_groups(self))
                logger.info("%s", census_line(self, census, now))
            except Exception:
                census.next_at = float("inf")
                logger.exception("HBM census failed; census off from now on.")
        return out

    setattr(schedule, _PATCH_FLAG, True)
    Scheduler.schedule = schedule
    logger.info(
        "Applied TPU patch: HBM block census every %g s (VLLM_TPU_HBM_CENSUS_S).",
        period,
    )
