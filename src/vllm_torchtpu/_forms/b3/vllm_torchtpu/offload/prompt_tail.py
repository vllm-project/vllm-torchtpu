# SPDX-License-Identifier: Apache-2.0
"""L3-b: compact prompt-end tail records in the host tier (VLLM_TPU_OFFLOAD_PROMPT_TAIL_UNIT = 128 or 640).

Design: B3B4-CLIMB-2, scratch/b3b4climb/design/gdn_promptend_ckpt_design_v1.md (sections 3 and 4). Built by
L3B-BUILD-1 for CACHEHIT-CLIMB-8. Unset (the default) installs nothing and every path below stays unreached.

A Qwen4Exp pool block is one GDN state page, 3,200 tokens, and prefix-cache keys are per block, so a warm turn
resumes at the previous prompt's last 3,200 boundary and recomputes the tail. With the flag on, for a prompt of
N tokens, f = floor(N / 3200) * 3200 and t = floor(N / u) * u:

- Chunk stop (``patch_prompt_tail_split``): the scheduler's mamba split also stops a prefill chunk at t when
  f < t < N (and N - t covers the prefill lookahead), so the GDN / short-conv state at t exists for one pass.
- State capture (``PromptTail.plan_capture``, the connector's build_connector_meta): in the step that schedules
  the chunk starting at t, every offloaded state group's running block is copied page-locally into a fresh block
  (``kv_cache_block_copies``; the TPU runner applies the copy before that step's forward, the same CoW the native
  partial-tail path uses). The copy is private: nothing else reads or frees it before the record is stored.
- Producer save at finish (``PromptTail.on_finished``, beside the victim store): one record a request, key hash
  H(block_hash[f / 3200 - 1], H(tokens[f:t]), t - f, layout salt), one tier key per offloaded group:
  attention rows [f, t) (the request's own block f / 3200 of each attention group; rows past t are never read),
  the captured state at t for each state group, and with fix E on the draft rows [f, t - 1) (R4: draft row t - 1
  was computed with token t, which the record does not cover). Stored synchronously like a victim store, then
  the copies are freed after the young-block guard. With VLLM_TPU_OFFLOAD_TIER_DEMOTE_SUPERSEDED the record
  supersedes the chain's checkpoint at f (a victim store of that checkpoint is skipped while the record's state
  is resident, and a tier copy of it is demoted) and the record the request itself loaded is demoted.
- Lookup (``PromptTail.extend``, the connector's ``_lookup``): after the block-aligned hit h, the tail index under
  block_hash[h / 3200 - 1] lists (L, token hash) candidates, longest first. A candidate is taken only if L is a
  positive multiple of u below a block that fits the prompt (h + L <= N - 1 and the load caps), the new prompt's
  H(tokens[h:h+L]) matches, and every target group's key is resident and not being loaded. The connector then
  reports h + L through vLLM's own per-request partial-tail boundary: the load writes the record's rows into the
  request's fresh block h / 3200 of each attention group and its state into the state block there
  (``_make_boundary_key`` answers the record key at that boundary).
- Refusals keep the hit at h and are counted: a wrong length (``tail_refused_len``), a token-hash mismatch
  (``tail_refused_hash``) and a one-sided record, some target groups resident and some not
  (``tail_refused_onesided``). A record whose keys are all gone was evicted (``tail_evicted``). Both leave the
  index. The index holds no pin and no capacity: a record lives in its tier classes like any entry (the classes'
  age-ordered LRU; under TIER_EXCLUSIVE a landed record is evicted like any landed load).

Counters (only with the flag on, on the offload-tier telemetry line): ``COUNTERS`` and ``tail_index``. The
prefix-lookup line gains ``tail_tokens``.
"""

from __future__ import annotations

import hashlib
import os
import sys
from array import array
from collections import OrderedDict
from collections.abc import Callable, Sequence
from functools import wraps
from typing import Any, NamedTuple

ENV = "VLLM_TPU_OFFLOAD_PROMPT_TAIL_UNIT"
# Whole QSA pages (128), whole compression groups (4) and whole GDN tiles (64) among the divisors of 3,200
# (q38f prefix_granularity.py's rule).
UNITS = (128, 640)
# Parent of a tail whose prompt holds no complete block (f = 0).
ROOT = b"\x00" * 32
# Most records the index remembers (oldest parent dropped first) and records kept under one parent.
INDEX_CAP = 1 << 16
PER_PARENT = 8
# Hashes of records whose store did not finish (never registered, even if the tier later reports them held).
POISON_CAP = 1 << 12
COUNTERS = (
    "tail_stored", "tail_hits", "tail_hit_tokens", "tail_refused_hash", "tail_refused_onesided",
    "tail_refused_len", "tail_evicted", "tail_captures", "tail_capture_skipped", "tail_store_failed",
    "tail_demoted", "tail_inflight_skip", "tail_draft_hits",
)
_PATCH_FLAG = "_tpu_prompt_tail_split_patch"


def unit() -> int | None:
    """The tail unit u, or None when the flag is unset. Any other value is refused."""
    raw = os.environ.get(ENV, "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        value = -1
    if value not in UNITS:
        raise ValueError(f"{ENV}={raw!r}: the tail unit must be one of {UNITS} (unset turns L3-b off)")
    return value


def bounds(num_prompt_tokens: int, u: int, block: int) -> tuple[int, int]:
    """(f, t): the prompt's last block boundary and its last u boundary."""
    return num_prompt_tokens // block * block, num_prompt_tokens // u * u


def split_stop(num_prompt_tokens: int, u: int, block: int) -> int:
    """t when the prompt has a tail record boundary (f < t < N), else 0."""
    f, t = bounds(num_prompt_tokens, u, block)
    return t if f < t < num_prompt_tokens else 0


def token_hash(tokens: Sequence[int]) -> bytes:
    data = array("I", (int(x) for x in tokens))
    if sys.byteorder != "little":
        data.byteswap()
    return hashlib.sha256(b"q38-l3b-tok\x00" + data.tobytes()).digest()


def record_hash(parent: bytes, tok_hash: bytes, length: int, salt: bytes) -> bytes:
    return hashlib.sha256(
        b"q38-l3b-rec\x00" + bytes(parent) + tok_hash + int(length).to_bytes(4, "big") + salt
    ).digest()


def layout_salt(u: int, block: int, groups: Sequence[tuple[int, str]]) -> bytes:
    text = f"l3b-v1|u={u}|block={block}|" + ",".join(f"{g}:{kind}" for g, kind in groups)
    return hashlib.sha256(text.encode()).digest()[:16]


class TailRecord(NamedTuple):
    parent: bytes
    tok_hash: bytes
    length: int
    rec_hash: bytes
    # Draft rows held, counted from f (0: none; with fix E, length - 1).
    draft_rows: int


class _Match:
    __slots__ = ("boundary", "record", "counted", "draft")

    def __init__(self, boundary: int, record: TailRecord):
        self.boundary, self.record, self.counted, self.draft = boundary, record, False, False


class PromptTail:
    """Scheduler-side tail index, captures and counters of one connector scheduler."""

    def __init__(
        self,
        u: int,
        block: int,
        configs: Sequence[Any],
        state_idx: Sequence[int],
        draft_idx: Sequence[int],
        make_key: Callable[[bytes, int], Any],
        salt: bytes,
        min_age: int,
        step: int = 1,
        cap: int = INDEX_CAP,
    ):
        if u not in UNITS or block % u or block <= u:
            raise ValueError(f"{ENV}: unit {u} does not divide the block {block}")
        self.u, self.block, self.step = int(u), int(block), int(step)
        self.configs = tuple(configs)
        self.state_idx = frozenset(state_idx)
        self.draft_idx = frozenset(draft_idx)
        self.target_idx = tuple(i for i in range(len(self.configs)) if i not in self.draft_idx)
        if not self.state_idx or not self.state_idx <= set(self.target_idx):
            raise ValueError(f"{ENV}: no offloaded recurrent-state group")
        if not set(self.target_idx) - self.state_idx:
            raise ValueError(f"{ENV}: no offloaded attention group")
        self.make_key = make_key
        self.salt = salt
        self.min_age = max(int(min_age), 1)
        self.cap = int(cap)
        self.index: OrderedDict[bytes, list[TailRecord]] = OrderedDict()
        self.size = 0
        self.poisoned: OrderedDict[bytes, None] = OrderedDict()
        self.matches: dict[str, _Match] = {}
        # req_id -> (t, {config index: fresh block}) of the state copies made at t.
        self.captures: dict[str, tuple[int, dict[int, Any]]] = {}
        self.deferred: list[tuple[int, list]] = []
        self.ticks = 0
        self.pool: Any = None
        self.counts = dict.fromkeys(COUNTERS, 0)

    def sync(self, sched) -> None:
        """Fix E's draft groups (installed after the connector's __init__): they leave the target set."""
        draft = frozenset(sched.__dict__.get("_q38_draft_tier_cfg", ()) or ())
        if draft != self.draft_idx:
            self.draft_idx = draft
            self.target_idx = tuple(i for i in range(len(self.configs)) if i not in draft)

    # -- keys and index ---------------------------------------------------------------------------------------

    def keys(self, record: TailRecord, idx: Sequence[int]) -> list:
        return [self.make_key(record.rec_hash, self.configs[i].group_idx) for i in idx]

    def parent_of(self, block_hashes: Sequence[bytes], boundary: int) -> bytes | None:
        """The block hash a tail starting at ``boundary`` hangs off (ROOT at 0), or None if not yet hashed."""
        if boundary == 0:
            return ROOT
        index = boundary // self.block * self.step - 1
        if index >= len(block_hashes):
            return None
        return bytes(block_hashes[index])

    def register(self, record: TailRecord) -> None:
        if record.rec_hash in self.poisoned:
            return
        records = self.index.get(record.parent)
        if records is None:
            records = self.index[record.parent] = []
        self.size -= len(records)
        records[:] = [r for r in records if r.rec_hash != record.rec_hash]
        records.insert(0, record)
        records.sort(key=lambda r: -r.length)
        del records[PER_PARENT:]
        self.size += len(records)
        self.index.move_to_end(record.parent)
        while self.size > self.cap and self.index:
            _, dropped = self.index.popitem(last=False)
            self.size -= len(dropped)

    def drop(self, record: TailRecord) -> None:
        records = self.index.get(record.parent)
        if not records:
            return
        kept = [r for r in records if r.rec_hash != record.rec_hash]
        self.size -= len(records) - len(kept)
        if kept:
            records[:] = kept
        else:
            del self.index[record.parent]

    def poison(self, rec_hash: bytes) -> None:
        self.poisoned[rec_hash] = None
        while len(self.poisoned) > POISON_CAP:
            self.poisoned.popitem(last=False)

    # -- lookup -----------------------------------------------------------------------------------------------

    def residency(self, sched, req_status, record: TailRecord, idx: Sequence[int]) -> str:
        """'hit' (every key resident), 'evicted' (none), 'onesided' (some), 'pending' (in flight / not readable)."""
        from vllm.v1.kv_offload.base import LookupResult

        being = sched.__dict__.get("_chunks_being_loaded") or ()
        found = missing = pending = 0
        for key in self.keys(record, idx):
            if key in being:
                return "inflight"
            result = sched.manager.lookup(key, req_status.req_context)
            if result == LookupResult.HIT:
                found += 1
            elif result == LookupResult.MISS:
                missing += 1
            else:
                pending += 1
        if not missing and not pending:
            return "hit"
        if missing and not found and not pending:
            return "evicted"
        if missing and found:
            return "onesided"
        return "pending"

    def extend(self, sched, req_status, hit: int | None, max_num_new_tokens: int | None = None) -> int | None:
        """The connector's lookup result ``hit`` (tokens past the local hit) extended by a matching tail record."""
        req = req_status.req
        rid = req.request_id
        self.matches.pop(rid, None)
        if hit is None or not self.index:
            return hit
        self.sync(sched)
        local = int(req_status.num_locally_computed_tokens)
        h = local + int(hit)
        tokens = getattr(req, "prompt_token_ids", None)
        if h % self.block or tokens is None:
            return hit
        room = int(req.num_prompt_tokens) - 1 - h
        if max_num_new_tokens is not None:
            room = min(room, local + int(max_num_new_tokens) - h)
        if req_status.max_load_tokens is not None:
            room = min(room, local + int(req_status.max_load_tokens) - h)
        parent = self.parent_of(req.block_hashes, h)
        records = self.index.get(parent) if parent is not None else None
        if not records:
            return hit
        counts = self.counts
        for record in list(records):
            length = record.length
            if length <= 0 or length % self.u or length >= self.block:
                self.drop(record)
                counts["tail_refused_len"] += 1
                continue
            if length > room:
                counts["tail_refused_len"] += 1
                continue
            if token_hash(tokens[h : h + length]) != record.tok_hash:
                counts["tail_refused_hash"] += 1
                continue
            state = self.residency(sched, req_status, record, self.target_idx)
            if state == "evicted":
                self.drop(record)
                counts["tail_evicted"] += 1
                continue
            if state == "onesided":
                self.drop(record)
                counts["tail_refused_onesided"] += 1
                continue
            if state != "hit":
                # Never delay a request for a tail: no tail this time.
                counts["tail_inflight_skip"] += 1
                continue
            self.matches[rid] = _Match(h + length, record)
            req_status.partial_tail_boundary = h + length
            return int(hit) + length
        return hit

    def boundary_key(self, request_id: str, group_idx: int, boundary: int):
        """The record key a load at the matched tail boundary reads for ``group_idx``, else None."""
        match = self.matches.get(request_id)
        if match is None or match.boundary != boundary:
            return None
        if not match.counted:
            match.counted = True
            self.counts["tail_hits"] += 1
            self.counts["tail_hit_tokens"] += match.record.length
        return self.make_key(match.record.rec_hash, group_idx)

    def draft_end(self, sched, req_status, start: int, dx: int) -> int:
        """Fix E: the draft window end, extended over the record's draft rows when the draft reaches h."""
        match = self.matches.get(req_status.req.request_id)
        if match is None or not self.draft_idx or match.record.draft_rows <= 0:
            return dx
        h = match.boundary - match.record.length
        if dx < h or start > h:
            return dx
        if self.residency(sched, req_status, match.record, sorted(self.draft_idx)) != "hit":
            return dx
        match.draft = True
        return max(dx, h + match.record.draft_rows)

    def draft_loads(self, request_id: str, d_end: int) -> bool:
        """Fix E's load: whether the draft window runs into the matched tail (the draft keys are the record's)."""
        match = self.matches.get(request_id)
        return bool(match is not None and match.draft and d_end > match.boundary - match.record.length)

    def tail_tokens(self, request_id: str) -> int:
        match = self.matches.get(request_id)
        return match.record.length if match is not None else 0

    # -- capture ----------------------------------------------------------------------------------------------

    def _defer(self, blocks) -> None:
        if blocks:
            self.deferred.append((self.ticks, list(blocks)))

    def _free_aged(self, force: bool = False) -> None:
        if not self.deferred or self.pool is None:
            return
        keep, free = [], []
        for tick, blocks in self.deferred:
            (free if force or self.ticks - tick >= self.min_age else keep).append((tick, blocks))
        self.deferred = keep
        for _, blocks in free:
            self.pool.free_blocks(blocks)

    def plan_capture(self, sched, scheduler_output) -> None:
        """Copies each state group's running block at t into a fresh block, for requests whose chunk starts at t."""
        self.ticks += 1
        if self.pool is None:
            self.pool = bound_pool()
        self._free_aged()
        self.sync(sched)
        scheduled = getattr(scheduler_output, "num_scheduled_tokens", None) or {}
        pool = self.pool
        copies = []
        for rid, num in scheduled.items():
            req_status = sched._req_status.get(rid)
            if req_status is None or not num:
                continue
            req = req_status.req
            t = split_stop(int(req.num_prompt_tokens), self.u, self.block)
            if not t or int(req.num_computed_tokens) != t:
                continue
            old = self.captures.get(rid)
            if old is not None and old[0] == t and old[1]:
                continue
            sources = {}
            for i in sorted(self.state_idx):
                ids = req_status.group_states[i].block_ids
                k = t // self.configs[i].tokens_per_block
                if k >= len(ids) or not ids[k]:
                    sources = None
                    break
                sources[i] = ids[k]
            if not sources or pool is None or pool.get_num_free_blocks() <= len(sources):
                self.counts["tail_capture_skipped"] += 1
                continue
            from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy

            fresh = pool.get_new_blocks(len(sources))
            if old is not None:
                self._defer(old[1].values())
            self.captures[rid] = (t, dict(zip(sorted(sources), fresh)))
            copies.extend(KVCacheBlockCopy(sources[i], b.block_id) for i, b in zip(sorted(sources), fresh))
            self.counts["tail_captures"] += 1
        if copies:
            existing = list(getattr(scheduler_output, "kv_cache_block_copies", None) or ())
            scheduler_output.kv_cache_block_copies = existing + copies

    # -- finish -----------------------------------------------------------------------------------------------

    def draft_valid(self, request, f: int, t: int) -> bool:
        """Fix E: the request's own draft rows [f, t - 1) are written (no draft hole [Dp, Hp) inside them)."""
        if not self.draft_idx:
            return False
        dp = getattr(request, "_q38_producer_draft_hit", None)
        if dp is None:
            return False
        hp = int(getattr(request, "num_cached_tokens", -1))
        return int(dp) >= t - 1 or 0 <= hp <= f

    def on_finished(self, sched, request) -> None:
        rid = request.request_id
        capture = self.captures.pop(rid, None)
        match = self.matches.pop(rid, None)
        try:
            if capture is None:
                return
            self.sync(sched)
            self._save(sched, request, capture, match)
        finally:
            if capture is not None:
                self._defer(capture[1].values())

    def _save(self, sched, request, capture, match) -> None:
        from vllm.v1.request import RequestStatus

        t, fresh = capture
        n = int(request.num_prompt_tokens)
        f = n // self.block * self.block
        tokens = getattr(request, "prompt_token_ids", None)
        if (
            t != split_stop(n, self.u, self.block)
            or int(request.num_computed_tokens) < t
            or request.status not in (RequestStatus.FINISHED_STOPPED, RequestStatus.FINISHED_LENGTH_CAPPED)
            or tokens is None
            or set(fresh) != self.state_idx
        ):
            self.counts["tail_capture_skipped"] += 1
            return
        req_status = sched._req_status.get(request.request_id)
        parent = self.parent_of(request.block_hashes, f)
        if req_status is None or parent is None:
            self.counts["tail_capture_skipped"] += 1
            return
        length = t - f
        tok = token_hash(tokens[f:t])
        rec_hash = record_hash(parent, tok, length, self.salt)
        draft = self.draft_valid(request, f, t)
        idx = list(self.target_idx) + (sorted(self.draft_idx) if draft else [])
        record = TailRecord(parent, tok, length, rec_hash, length - 1 if draft else 0)
        blocks = []
        for i in idx:
            if i in self.state_idx:
                blocks.append(fresh[i].block_id)
                continue
            ids = req_status.group_states[i].block_ids
            k = f // self.configs[i].tokens_per_block
            if k >= len(ids) or not ids[k]:
                self.counts["tail_capture_skipped"] += 1
                return
            blocks.append(ids[k])
        keys = self.keys(record, idx)
        ok = sched._tail_store(keys, blocks)
        if not ok:
            self.poison(rec_hash)
            self.counts["tail_store_failed"] += 1
            return
        self.register(record)
        self.counts["tail_stored"] += 1
        sup = sched.__dict__.get("_supersede")
        if sup is None:
            return
        demoted = 0
        if f:
            demoted += sup.supersede_by(parent, rec_hash)
        if match is not None and match.record.rec_hash != rec_hash:
            demoted += sched._raiden_manager.demote(self.keys(match.record, range(len(self.configs))))
        self.counts["tail_demoted"] += demoted

    def telemetry(self) -> str:
        fields = " ".join(f"{k}={v}" for k, v in self.counts.items())
        return f"{fields} tail_index={self.size} tail_unit={self.u}"


def patch_prompt_tail_split() -> None:
    """The scheduler's mamba split also stops a prefill chunk at the prompt's tail boundary t (flag on only)."""
    u = unit()
    if u is None:
        return
    from vllm.v1.core.sched.scheduler import Scheduler

    original = Scheduler._mamba_block_aligned_split
    if getattr(original, _PATCH_FLAG, False):
        return

    @wraps(original)
    def split(self, request, num_new_tokens, num_new_local_computed_tokens=0, num_external_computed_tokens=0):
        n = original(self, request, num_new_tokens, num_new_local_computed_tokens, num_external_computed_tokens)
        bind_pool(self)
        prompt = int(request.num_prompt_tokens)
        t = split_stop(prompt, u, int(self.cache_config.block_size))
        if not t or prompt - t < max(int(getattr(self, "num_prefill_lookahead", 1) or 1), 1):
            return n
        start = request.num_computed_tokens + num_new_local_computed_tokens + num_external_computed_tokens
        if start < t < start + n:
            return t - start
        return n

    setattr(split, _PATCH_FLAG, True)
    Scheduler._mamba_block_aligned_split = split
    from vllm_torchtpu.logger import init_logger

    init_logger(__name__).info(
        "Applied TPU patch: L3-b prompt-tail chunk stop at the prompt's last %d boundary (%s)", u, ENV
    )


# The engine's block pool, handed to the connector's tail state (the split patch binds it from the scheduler).
_BOUND: dict[str, Any] = {}


def bind_pool(scheduler) -> None:
    if "pool" not in _BOUND:
        pool = getattr(getattr(scheduler, "kv_cache_manager", None), "block_pool", None)
        if pool is not None:
            _BOUND["pool"] = pool


def bound_pool():
    return _BOUND.get("pool")
