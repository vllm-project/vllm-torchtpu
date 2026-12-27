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
"""The last-W window of a pipeline producer's DSpark draft KV
(`pp_validation.pp_draft_kv_window`).

A pipeline producer only writes its draft KV (context K/V of the target's
hidden states) and ships it; it never reads it. The decode's draft attention
reads only the sliding window, in whole decode pages: from
``align_down(len - W + 1, decode_page)`` on, ``len >= n_t`` (the producer's
published extent, the prompt ``n`` or ``n - 1``). So the producer needs the
draft pages of a request's blocks ``window_blocks(n)`` =
``[align_down(n - W, decode_page), ceil(n / block))`` only.

With the knob, the draft-owning stage keeps those pages in a side pool of
``num_slots`` pages per draft layer instead of one page per KV pool block:

- `DraftWindowPool` (scheduler process) maps pool block ids to slots. A
  block's slot is valid for the block's content; vLLM rewrites a block only
  after reallocating it, so "the block is written again" is the only
  invalidation. Slots of live requests are pinned; a finished request's
  window stays mapped (LRU) for later prefix hits, which `cap_local` /
  `cap_host` cut at the first window block without a draft page.
- `WorkerDraftWindow` (draft stage) holds the slot map on the device (draft
  writes, `remap`) and on the host (staging packs, `pack_slots`). Unmapped
  blocks write to `dump_slot` and pack `zero_slot` (never written).
"""

from __future__ import annotations

import collections
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

CLEAR = -1
# Block hashes whose host copy holds the real draft, at most this many (LRU;
# a forgotten hash counts as invalid: its host hits are capped).
HOST_VALID_MAX = 1 << 21


@dataclass(frozen=True)
class DraftWindowGeometry:
    """Window and side-pool sizes, identical in the scheduler and workers."""

    window_tokens: int
    block_tokens: int
    align_tokens: int
    max_live: int
    finished: int

    def __post_init__(self) -> None:
        for name in ("window_tokens", "block_tokens", "align_tokens", "max_live"):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"draft window {name} must be positive")
        if self.finished < 0:
            raise ValueError("draft window finished windows must be >= 0")
        if self.align_tokens % self.block_tokens:
            raise ValueError(
                f"decode page tokens {self.align_tokens} must be a multiple of "
                f"the block size {self.block_tokens}"
            )

    @property
    def max_window_blocks(self) -> int:
        """Most blocks one request's window spans."""
        return -(-(self.window_tokens + self.align_tokens - 1) // self.block_tokens)

    @property
    def num_slots(self) -> int:
        return (self.max_live + self.finished) * self.max_window_blocks

    @property
    def zero_slot(self) -> int:
        """Page never written: what a pack reads for an unmapped block."""
        return self.num_slots

    @property
    def dump_slot(self) -> int:
        """Write sink of unmapped blocks (draft writes, host unpacks)."""
        return self.num_slots + 1

    @property
    def num_pages(self) -> int:
        """Pages of each draft layer's side cache."""
        return self.num_slots + 2

    def window_start_block(self, num_tokens: int) -> int:
        start = max(0, int(num_tokens) - self.window_tokens)
        return (start // self.align_tokens) * self.align_tokens // self.block_tokens

    def window_blocks(self, num_tokens: int) -> range:
        """Blocks whose draft pages a request of `num_tokens` prompt tokens
        ships (decode reads no other draft byte)."""
        return range(
            self.window_start_block(num_tokens),
            -(-int(num_tokens) // self.block_tokens),
        )


def destination_dcp_size(vllm_config: Any) -> int:
    """The decode side's DCP degree from the Raiden connector's own extra
    config, top level or a child of TPUMultiConnector. The scheduler (inside
    the connector) and the workers (top-level config) must agree on it: it
    sets the window alignment and so the slot count."""
    from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
        _raiden_dst_shards,
        raiden_connector_extra_config,
    )

    extra = raiden_connector_extra_config(vllm_config) or {}
    degree = int(extra.get("destination_decode_context_parallel_size", 1))
    if degree <= 0 or _raiden_dst_shards() % degree:
        raise ValueError("destination DCP size must divide destination TP size")
    return degree


def geometry(vllm_config: Any) -> DraftWindowGeometry | None:
    """The window geometry of `vllm_config`, None with the knob off."""
    from vllm_torchtpu.platforms import pp_validation

    finished = pp_validation.pp_draft_kv_window(vllm_config)
    if finished <= 0:
        return None
    spec = getattr(vllm_config, "speculative_config", None)
    draft = getattr(spec, "draft_model_config", None)
    hf = getattr(draft, "hf_config", None)
    window = getattr(hf, "sliding_window", None)
    if not window:
        raise ValueError(
            "pp_draft_kv_window needs a sliding-window draft "
            "(speculative_config.draft_model_config.hf_config.sliding_window)"
        )
    block = int(vllm_config.cache_config.block_size)
    return DraftWindowGeometry(
        window_tokens=int(window),
        block_tokens=block,
        align_tokens=block * destination_dcp_size(vllm_config),
        max_live=int(vllm_config.scheduler_config.max_num_seqs),
        finished=int(finished),
    )


# -- scheduler side -----------------------------------------------------------


class DraftWindowExhausted(RuntimeError):
    pass


class DraftWindowPool:
    """Pool block id -> side slot, with live pins, an LRU of finished
    windows, host-store pins and the per-step map updates."""

    def __init__(self, geom: DraftWindowGeometry):
        self.geom = geom
        self._slot_of: dict[int, int] = {}
        self._free: list[int] = list(range(geom.num_slots - 1, -1, -1))
        # Mapped blocks no live request pins, oldest first.
        self._lru: collections.OrderedDict[int, None] = collections.OrderedDict()
        self._req_pins: dict[str, set[int]] = {}
        self._pins: collections.Counter[int] = collections.Counter()
        # Host stores in flight: job -> {block: block hash}; block -> jobs.
        self._store_jobs: dict[Any, dict[int, Any]] = {}
        self._store_pins: dict[int, set[Any]] = {}
        # Block hashes whose host copy holds the block's real draft (`True`
        # only; missing = not).
        self.host_valid: collections.OrderedDict[Any, bool] = collections.OrderedDict()
        self._updates: dict[int, int] = {}
        # Slots promised to admitted requests' windows, not yet assigned.
        self._reserved: dict[str, int] = {}
        self._reserved_total = 0
        self.evictions = 0
        self.store_invalidations = 0
        self.capped_local = 0

    # Queries.
    def is_valid(self, block_id: int) -> bool:
        return block_id in self._slot_of

    def slot(self, block_id: int) -> int | None:
        return self._slot_of.get(block_id)

    @property
    def num_free(self) -> int:
        return len(self._free) + len(self._lru)

    @property
    def num_mapped(self) -> int:
        return len(self._slot_of)

    # Slot bookkeeping.
    def _set(self, block_id: int, slot: int) -> None:
        self._slot_of[block_id] = slot
        self._updates[block_id] = slot

    def _clear(self, block_id: int) -> None:
        slot = self._slot_of.pop(block_id, None)
        if slot is None:
            return
        self._lru.pop(block_id, None)
        self._invalidate_store(block_id)
        self._free.append(slot)
        self._updates[block_id] = CLEAR

    def _take_slot(self) -> int:
        if self._free:
            return self._free.pop()
        # Finished windows first, those a pending host store holds last (its
        # host copy is then marked invalid).
        victim = next((b for b in self._lru if b not in self._store_pins), None)
        if victim is None:
            victim = next(iter(self._lru), None)
        if victim is None:
            raise DraftWindowExhausted(
                f"draft window side pool exhausted: {self.geom.num_slots} slots "
                "all pinned by live requests (raise max_num_seqs sizing)"
            )
        self.evictions += 1
        self._clear(victim)
        return self._free.pop()

    # Admission: a request's whole window is promised at its first
    # allocation, so a later chunk never runs out of slots.
    def knows(self, req_id: str) -> bool:
        return req_id in self._req_pins or req_id in self._reserved

    def window_need(self, num_prompt_tokens: int, hit_tokens: int) -> int:
        """Slots a request needs past its prefix hit (an upper bound)."""
        win = self.geom.window_blocks(num_prompt_tokens)
        first = max(0, int(hit_tokens)) // self.geom.block_tokens
        return max(0, win.stop - max(win.start, first))

    def reserve(self, req_id: str, count: int) -> bool:
        """Promise `count` slots to `req_id`; False (nothing promised) when
        the free and evictable slots not yet promised fall short."""
        if count > self.num_free - self._reserved_total:
            return False
        self._reserved[req_id] = self._reserved.get(req_id, 0) + count
        self._reserved_total += count
        return True

    def unreserve(self, req_id: str) -> None:
        self._reserved_total -= self._reserved.pop(req_id, 0)

    def _consume(self, req_id: str) -> None:
        left = self._reserved.get(req_id, 0)
        if left > 0:
            self._reserved[req_id] = left - 1
            self._reserved_total -= 1

    def _pin(self, req_pins: set[int], block_id: int) -> None:
        if block_id in req_pins:
            return
        req_pins.add(block_id)
        self._pins[block_id] += 1
        self._lru.pop(block_id, None)

    def note_allocation(
        self,
        req_id: str,
        num_prompt_tokens: int,
        block_ids: Sequence[int],
        write_start: int,
    ) -> None:
        """A request's blocks after an allocation that (re)writes every block
        from token `write_start` on (scheduled tokens, host loads, lookahead):
        window blocks get (and keep) a pinned slot, other written blocks lose
        a stale one; window blocks of its prefix hit are pinned."""
        win = self.geom.window_blocks(num_prompt_tokens)
        pins = self._req_pins.setdefault(req_id, set())
        first = max(0, int(write_start)) // self.geom.block_tokens
        for idx in range(first, len(block_ids)):
            block_id = int(block_ids[idx])
            if idx in win:
                if block_id not in self._slot_of:
                    self._consume(req_id)
                    self._set(block_id, self._take_slot())
                else:
                    # Rewritten: an in-flight host store of the old content
                    # may now pack the new one.
                    self._invalidate_store(block_id)
                self._pin(pins, block_id)
            elif block_id in self._slot_of and block_id not in pins:
                if self._pins[block_id]:
                    logger.warning_once(
                        "draft window: block %d rewritten while another "
                        "request pins its slot",
                        block_id,
                    )
                    continue
                self._clear(block_id)
        for idx in range(win.start, min(first, len(block_ids))):
            block_id = int(block_ids[idx])
            if block_id in self._slot_of:
                self._pin(pins, block_id)

    def release(self, req_id: str) -> None:
        """The request's blocks went back to vLLM: its window slots stay
        mapped, unpinned (LRU)."""
        self.unreserve(req_id)
        for block_id in self._req_pins.pop(req_id, ()):
            self._pins[block_id] -= 1
            if self._pins[block_id] <= 0:
                del self._pins[block_id]
                if block_id in self._slot_of:
                    self._lru[block_id] = None
                    self._lru.move_to_end(block_id)

    # Host-tier validity.
    def host_has_draft(self, block_hash: Any) -> bool:
        return self.host_valid.get(block_hash, False)

    def _set_host_valid(self, block_hash: Any, valid: bool) -> None:
        if not valid:
            self.host_valid.pop(block_hash, None)
            return
        self.host_valid[block_hash] = True
        self.host_valid.move_to_end(block_hash)
        while len(self.host_valid) > HOST_VALID_MAX:
            self.host_valid.popitem(last=False)

    def note_store(self, job_id: Any, blocks: Iterable[tuple[int, Any]]) -> None:
        """A host store of ``(block, block hash)`` pairs (only keys the host
        lacks): the host copy holds the real draft iff the block has a slot
        now. The slot is held until `store_done` (a staged or write-back pack
        may run steps later); a slot evicted or a block rewritten meanwhile
        marks the hash invalid."""
        held: dict[int, Any] = {}
        for block_id, block_hash in blocks:
            block_id = int(block_id)
            if block_hash is None:
                continue
            valid = block_id in self._slot_of
            self._set_host_valid(block_hash, valid)
            if valid:
                held[block_id] = block_hash
                self._store_pins.setdefault(block_id, set()).add(job_id)
        if held:
            self._store_jobs[job_id] = held

    def store_done(self, job_id: Any) -> None:
        """The store finished (or was dropped): release its slot holds."""
        for block_id in self._store_jobs.pop(job_id, {}):
            jobs = self._store_pins.get(block_id)
            if jobs is not None:
                jobs.discard(job_id)
                if not jobs:
                    del self._store_pins[block_id]

    def store_jobs(self) -> list[Any]:
        return list(self._store_jobs)

    def _invalidate_store(self, block_id: int) -> None:
        for job_id in self._store_pins.pop(block_id, ()):
            held = self._store_jobs.get(job_id)
            if held is None:
                continue
            block_hash = held.pop(block_id, None)
            if block_hash is not None:
                self._set_host_valid(block_hash, False)
                self.store_invalidations += 1
            if not held:
                del self._store_jobs[job_id]

    # Prefix-hit caps.
    def cap_local(
        self, num_prompt_tokens: int, hit_tokens: int, block_ids: Sequence[int]
    ) -> int:
        """A local hit of `hit_tokens` over `block_ids`, cut at the first
        window block without a draft page; a partial (copy-on-write) tail
        block inside the window is cut too (the copy has no slot)."""
        if hit_tokens <= 0:
            return hit_tokens
        bt = self.geom.block_tokens
        start = self.geom.window_start_block(num_prompt_tokens)
        end = -(-int(hit_tokens) // bt)
        out = int(hit_tokens)
        for idx in range(start, end):
            if idx >= len(block_ids) or int(block_ids[idx]) not in self._slot_of:
                out = min(out, idx * bt)
                break
        else:
            if hit_tokens % bt and end - 1 >= start:
                out = (int(hit_tokens) // bt) * bt
        if out < hit_tokens:
            self.capped_local += 1
        return out

    def cap_host(
        self,
        num_prompt_tokens: int,
        num_computed_tokens: int,
        block_hashes: Sequence[Any],
    ) -> int | None:
        """At most how many tokens past `num_computed_tokens` a host load may
        bring: up to the first window block whose host copy lacks its real
        draft (`host_valid`); None = no cap."""
        bt = self.geom.block_tokens
        start = self.geom.window_start_block(num_prompt_tokens)
        first = -(-int(num_computed_tokens) // bt)
        for idx in range(max(start, first), len(block_hashes)):
            if not self.host_has_draft(block_hashes[idx]):
                return max(0, idx * bt - int(num_computed_tokens))
        return None

    def drain_updates(self) -> list[tuple[int, int]]:
        """``(block, slot or CLEAR)`` since the last drain, for the draft
        stage's map (`WorkerDraftWindow.apply`)."""
        out = sorted(self._updates.items())
        self._updates.clear()
        return out


# -- scheduler hooks (vLLM KVCacheManager, patched when the pool exists) ------


def install_scheduler_hooks() -> None:
    """Wrap vLLM's KVCacheManager in this (scheduler) process: prefix hits
    are capped (`cap_local`), allocations promise and map window slots, and
    frees unpin them. Each wrapper passes through while no pool exists."""
    import functools
    import inspect

    from vllm.v1.core.kv_cache_manager import KVCacheManager

    if getattr(KVCacheManager, "_tpu_draft_window_patch", False):
        return
    orig_get = KVCacheManager.get_computed_blocks
    orig_alloc = KVCacheManager.allocate_slots
    orig_free = KVCacheManager.free
    alloc_sig = inspect.signature(orig_alloc)

    @functools.wraps(orig_get)
    def get_computed_blocks(self, request):
        blocks, num_hit, boundary = orig_get(self, request)
        window = _pool
        if window is None or num_hit <= 0:
            return blocks, num_hit, boundary
        groups = blocks.get_block_ids()
        capped = window.cap_local(request.num_prompt_tokens, num_hit, groups[0])
        if capped >= num_hit:
            return blocks, num_hit, boundary
        keep = capped // window.geom.block_tokens
        cut = self.create_kv_cache_blocks(tuple(g[:keep] for g in blocks.blocks))
        return cut, capped, min(boundary, capped) if boundary else 0

    @functools.wraps(orig_alloc)
    def allocate_slots(self, request, *args, **kwargs):
        window = _pool
        if window is None:
            return orig_alloc(self, request, *args, **kwargs)
        bound = alloc_sig.bind(self, request, *args, **kwargs)
        bound.apply_defaults()
        local = int(bound.arguments.get("num_new_computed_tokens") or 0)
        write_start = int(request.num_computed_tokens) + local
        req_id = request.request_id
        fresh = not window.knows(req_id)
        if fresh and not window.reserve(
            req_id, window.window_need(request.num_prompt_tokens, write_start)
        ):
            return None  # the side pool is full: admit later, like the KV pool
        out = orig_alloc(self, request, *args, **kwargs)
        if out is None:
            if fresh:
                window.unreserve(req_id)
            return out
        window.note_allocation(
            req_id,
            request.num_prompt_tokens,
            self.get_block_ids(req_id)[0],
            write_start,
        )
        return out

    @functools.wraps(orig_free)
    def free(self, request):
        orig_free(self, request)
        window = _pool
        if window is not None:
            window.release(request.request_id)

    KVCacheManager.get_computed_blocks = get_computed_blocks
    KVCacheManager.allocate_slots = allocate_slots
    KVCacheManager.free = free
    KVCacheManager._tpu_draft_window_patch = True
    logger.info(
        "Applied TPU patch: pp_draft_kv_window prefix-hit cap and window slots "
        "on KVCacheManager."
    )


def setup_scheduler(vllm_config: Any) -> DraftWindowPool | None:
    """The scheduler process's pool (and KVCacheManager hooks) when the
    knob is on; None (nothing patched) otherwise."""
    geom = geometry(vllm_config)
    if geom is None:
        return None
    unit = getattr(vllm_config.cache_config, "prefix_match_unit", None)
    if unit not in (None, geom.block_tokens):
        raise ValueError(
            "pp_draft_kv_window keys host draft validity by block hash: "
            f"prefix_match_unit {unit} must equal the block size "
            f"{geom.block_tokens}"
        )
    window = DraftWindowPool(geom)
    set_pool(window)
    install_scheduler_hooks()
    logger.info(
        "pp_draft_kv_window: scheduler side pool of %d slots (%d live + %d "
        "finished windows of up to %d blocks)",
        geom.num_slots,
        geom.max_live,
        geom.finished,
        geom.max_window_blocks,
    )
    return window


# -- worker side --------------------------------------------------------------


class WorkerDraftWindow:
    """The draft stage's slot map (device copy for writes, host copy for
    packs) and its side caches."""

    def __init__(
        self,
        geom: DraftWindowGeometry,
        num_blocks: int,
        layer_names: Iterable[str],
        device: Any = None,
    ):
        import numpy as np
        import torch

        self.geom = geom
        self.num_blocks = int(num_blocks)
        self.layer_names = frozenset(layer_names)
        self.host_map = np.full(self.num_blocks, CLEAR, dtype=np.int32)
        self.device_map = torch.full(
            (self.num_blocks,), geom.dump_slot, dtype=torch.int32, device=device
        )
        self._tensor_ids: set[int] = set()
        self.tensors: list[Any] = []

    def register_tensor(self, tensor: Any) -> None:
        if id(tensor) not in self._tensor_ids:
            self._tensor_ids.add(id(tensor))
            self.tensors.append(tensor)

    def is_draft_tensor(self, tensor: Any) -> bool:
        return id(tensor) in self._tensor_ids

    def pages(self, layer_name: str, num_blocks: int) -> int:
        return self.geom.num_pages if layer_name in self.layer_names else num_blocks

    def apply(self, updates: Iterable[tuple[int, int]]) -> None:
        """Map updates from `DraftWindowPool.drain_updates`, before the
        step's forward and packs."""
        import numpy as np
        import torch

        changed = False
        limit = self.geom.num_slots
        for block_id, slot in updates:
            slot = int(slot)
            if slot >= limit:
                # A scheduler pool larger than these side caches (geometry
                # mismatch): refuse here, not as a DMA bounds halt in a pack.
                raise RuntimeError(
                    f"pp_draft_kv_window: slot {slot} for block {block_id} is "
                    f"past this stage's {limit} side slots (scheduler and "
                    "worker window geometries differ)"
                )
            self.host_map[int(block_id)] = slot
            changed = True
        if not changed:
            return
        dev = np.where(self.host_map < 0, self.geom.dump_slot, self.host_map)
        self.device_map.copy_(
            torch.from_numpy(dev.astype(np.int32)).to(self.device_map.device)
        )

    def pack_slots(self, blocks: Sequence[int]) -> list[int]:
        zero = self.geom.zero_slot
        return [int(s) if s >= 0 else zero for s in self.host_map[list(blocks)]]

    def unpack_slots(self, blocks: Sequence[int]) -> list[int]:
        dump = self.geom.dump_slot
        return [int(s) if s >= 0 else dump for s in self.host_map[list(blocks)]]

    def remap(self, block_tables: Any) -> Any:
        """Pool block ids -> side slots (unmapped -> `dump_slot`)."""
        return self.device_map[block_tables.long()].to(block_tables.dtype)


# -- process registry ---------------------------------------------------------

_pool: DraftWindowPool | None = None
_worker: WorkerDraftWindow | None = None


def pool() -> DraftWindowPool | None:
    return _pool


def set_pool(value: DraftWindowPool | None) -> None:
    global _pool
    _pool = value


def worker() -> WorkerDraftWindow | None:
    return _worker


def set_worker(value: WorkerDraftWindow | None) -> None:
    global _worker
    _worker = value


def write_tables(block_tables: Any, layer_name: str | None) -> Any:
    """The block table a draft layer's context K/V write indexes its cache
    with: side slots when the layer has a window cache, else unchanged
    (decided by name: traced inside the compiled forward)."""
    window = _worker
    if window is None or layer_name not in window.layer_names:
        return block_tables
    return window.remap(block_tables)


# -- KV sizing ----------------------------------------------------------------


def layer_block_bytes(spec: Any) -> tuple[int, int]:
    """(page bytes, padded block stride) of one layer's spec."""
    page = int(spec.page_size_bytes)
    try:
        from vllm.v1.core.kv_cache_utils import _get_layer_block_stride

        stride = int(_get_layer_block_stride(spec))
    except Exception:  # pragma: no cover - older vLLM
        stride = page
    return page, max(page, stride)


def scaled_available(
    available: int,
    specs: Mapping[str, Any],
    draft_layers: Iterable[str],
    geom: DraftWindowGeometry,
) -> int:
    """The KV budget to report so vLLM's ``num_blocks = budget //
    bytes_per_block`` (every layer's page per block) gives the blocks the
    main layers alone fit in after the side caches: ``(available - side) *
    total / main``, rounded down so the main caches never exceed it."""
    draft = set(draft_layers)
    total_low = main_high = draft_high = 0
    for name, spec in specs.items():
        page, stride = layer_block_bytes(spec)
        total_low += page
        if name in draft:
            draft_high += stride
        else:
            main_high += stride
    if not draft_high or not main_high:
        return available
    side = geom.num_pages * draft_high
    usable = int(available) - side
    if usable <= 0:
        raise ValueError(
            f"pp_draft_kv_window side caches ({side / 2**30:.2f} GiB, "
            f"{geom.num_pages} pages) exceed the KV budget "
            f"({available / 2**30:.2f} GiB)"
        )
    return usable * total_low // main_high


def draft_layer_names(runner: Any) -> set[str]:
    """The drafter's attention layers on this stage (none off the last)."""
    names = getattr(getattr(runner, "drafter", None), "_draft_attn_layer_names", None)
    return set(names or ())


def runner_geometry(runner: Any) -> tuple[DraftWindowGeometry, set[str]] | None:
    """(geometry, draft layers) when this stage keeps the draft window."""
    geom = geometry(runner.vllm_config)
    if geom is None:
        return None
    names = draft_layer_names(runner)
    if not names:
        return None
    return geom, names


def log_sizing(geom: DraftWindowGeometry, draft_page_bytes: int) -> None:
    logger.info(
        "pp_draft_kv_window: W=%d, decode page %d tokens, %d slots "
        "(%d live + %d finished windows x %d blocks) + 2, side caches %.2f GiB",
        geom.window_tokens,
        geom.align_tokens,
        geom.num_slots,
        geom.max_live,
        geom.finished,
        geom.max_window_blocks,
        geom.num_pages * draft_page_bytes / 2**30,
    )


__all__ = [
    "CLEAR",
    "DraftWindowExhausted",
    "DraftWindowGeometry",
    "DraftWindowPool",
    "WorkerDraftWindow",
    "geometry",
]
