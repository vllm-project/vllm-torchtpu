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
"""Write-back host tier of the Raiden offload connector.

`kv_connector_extra_config["store_policy"]` set to `"write_back"` makes the
connector store a finished request's chunks only when they near eviction,
instead of writing every computed chunk through to the host. The options are
documented in `docs/user_guide/kv_offload.md`.

`WriteBackScheduler` keeps the state and the decisions;
`TPURaidenOffloadingScheduler` calls it from its scheduler hooks
(`bind_gpu_block_pool`, `build_connector_meta`).
"""

from __future__ import annotations

import dataclasses
import itertools
import time
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterator, Mapping, Set
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from vllm.distributed.kv_transfer.kv_connector.utils import yield_req_data

from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
    from vllm.v1.core.sched.output import SchedulerOutput

    from vllm_torchtpu.offload.raiden_store import RaidenOffloadingManager

logger = init_logger(__name__)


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
    of HBM.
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

    @classmethod
    def from_extra_config(cls, extra_config: Mapping) -> WriteBackPolicy | None:
        """``None`` for the default write-through policy. Raises ValueError
        for an unknown option or a value of the wrong type."""
        policy = extra_config.get("store_policy")
        if policy is None or policy == "write_through":
            return None
        if policy == "write_back":
            policy = {"mode": "write_back"}
        if not isinstance(policy, Mapping) or policy.get("mode") != "write_back":
            raise ValueError(
                f"store_policy must be 'write_through', 'write_back' or "
                f"{{'mode': 'write_back', ...}}, got {policy!r}"
            )
        options = {k: v for k, v in policy.items() if k != "mode"}
        fields = {f.name: f for f in dataclasses.fields(cls)}
        unknown = set(options) - set(fields)
        if unknown:
            raise ValueError(f"unknown store_policy options: {sorted(unknown)}")
        for name, value in options.items():
            default = fields[name].default
            # bool is an int subclass: check it first, and both ways.
            if isinstance(default, bool) or isinstance(value, bool):
                ok = isinstance(default, bool) and isinstance(value, bool)
            else:
                ok = isinstance(value, type(default))
            if not ok:
                raise ValueError(
                    f"store_policy {name} must be a {type(default).__name__}, "
                    f"got {value!r}"
                )
        written = cls(**options)
        if written.window_blocks <= 0 or written.max_requests_per_step <= 0:
            raise ValueError(f"store_policy options must be positive: {policy!r}")
        if written.granularity not in ("request", "block"):
            raise ValueError(
                f"store_policy granularity must be 'request' or 'block': {policy!r}"
            )
        if written.hold_all_chunks and written.granularity != "block":
            raise ValueError(
                f"store_policy hold_all_chunks needs granularity 'block': {policy!r}"
            )
        if written.late_store and written.granularity != "block":
            raise ValueError(
                f"store_policy late_store needs granularity 'block': {policy!r}"
            )
        return written

    @property
    def per_block(self) -> bool:
        return self.granularity == "block"


def allocated_block_ids(scheduler_output: SchedulerOutput) -> set[int]:
    """Blocks the scheduler output allocates, by the rule of
    `_update_req_states` (which computes the same set inside the base
    build_connector_meta)."""
    allocated: set[int] = set()
    for _, new_block_id_groups, _ in yield_req_data(scheduler_output):
        for group in new_block_id_groups or ():
            allocated.update(bid for bid in group if bid != 0)
    allocated.update(copy_destinations(scheduler_output))
    return allocated


def copy_destinations(scheduler_output: SchedulerOutput) -> set[int]:
    """Blocks this step's `kv_cache_block_copies` write (the runner applies
    them before the step's forward)."""
    return {copy.dst_block_id for copy in scheduler_output.kv_cache_block_copies or ()}


def _free_queue_head(block_pool: Any, window_blocks: int) -> Iterator[Any]:
    """The next ``window_blocks`` blocks the pool's free queue hands out."""
    return itertools.islice(
        block_pool.free_block_queue.iter_blocks_after(None), window_blocks
    )


class WriteBackScheduler:
    """Write-back state and decisions of one `TPURaidenOffloadingScheduler`.

    Holds finished requests whose chunks are not stored yet (their connector
    finish is deferred, never their blocks), the blocks each would store and
    each such block's owners (shared prefix blocks have several). Each step,
    `scheduler_output` rewrites the output the base build sees, so the base
    stores held requests (or, per block, their chunks) near eviction through
    its normal finish path, and `build` runs the base build.

    `req_status` is the scheduler's own request map; a held request with
    nothing left to store is finished here, as the base finishes one.
    `storable_chunks(req_status)` gives, per KV group, the chunks the base
    store of a finished request covers (request granularity holds only
    those); without it every keyed chunk is held.
    """

    def __init__(
        self,
        policy: WriteBackPolicy,
        req_status: dict[str, Any],
        manager: RaidenOffloadingManager,
        blocks_per_chunk: int,
        storable_chunks: Callable[[Any], list[int]] | None = None,
        sw_keep_by_group: Mapping[int, int] | None = None,
    ) -> None:
        self.policy = policy
        self._req_status = req_status
        self._manager = manager
        self._blocks_per_chunk = blocks_per_chunk
        self._storable_chunks = storable_chunks
        # group_state index -> trailing chunks to retain for sliding-window
        # groups (window + LCM-alignment slack). Advancing
        # next_stored_chunk_idx keeps vLLM's _update_req_states SWA scan O(W)
        # instead of O(seq_len) while preserving the final reachable window.
        self._sw_keep_by_group: dict[int, int] = dict(sw_keep_by_group or {})
        self.block_pool: Any = None
        self.blocks: OrderedDict[str, set[int]] = OrderedDict()
        self.owners: dict[int, set[str]] = {}
        # Request granularity and ``late_store``: each held block's pool
        # `block_hash` when it was registered (see `_reallocated`).
        self.registered_hashes: dict[int, Any] = {}
        self.counters: Counter[str] = Counter()
        # Per-block, from `scheduler_output` to `build` of the same step.
        self.allowed: dict[str, set] = {}
        self.urgent: set[str] = set()
        self.to_release: set[str] = set()
        self._last_log: float | None = None

    # -- hooks --------------------------------------------------------------
    def bind_block_pool(self, block_pool: Any) -> None:
        """The scheduler's block pool: its free queue tells which held
        requests near eviction."""
        self.block_pool = block_pool

    def scheduler_output(
        self, scheduler_output: SchedulerOutput, alloc_block_ids: Set[int]
    ) -> SchedulerOutput:
        """The scheduler output the base build sees. `alloc_block_ids` are
        the blocks `update_state_after_alloc` saw this step, which include
        requests that wait for a load and are not in `scheduler_output`."""
        allocated = allocated_block_ids(scheduler_output) | alloc_block_ids
        if self._sw_keep_by_group:
            bpc = self._blocks_per_chunk
            for req_status in self._req_status.values():
                for gi, keep in self._sw_keep_by_group.items():
                    gs = req_status.group_states[gi]
                    floor = len(gs.block_ids) // bpc - keep
                    if floor > gs.next_stored_chunk_idx:
                        gs.next_stored_chunk_idx = floor
        if self.policy.per_block:
            return self._output_blocks(scheduler_output, allocated)
        return self._output_requests(scheduler_output, allocated)

    def build(
        self,
        scheduler_output: SchedulerOutput,
        base_build: Callable[[SchedulerOutput], KVConnectorMetadata],
    ) -> KVConnectorMetadata:
        """`base_build(scheduler_output)`; per block, with `prepare_store`
        limited to the allowed chunks of each holder, whose stored-chunk
        index is restored afterwards (later chunks still store)."""
        if not self.policy.per_block:
            return base_build(scheduler_output)
        allowed = self.allowed
        saved: list[tuple[Any, int]] = []
        for req_id in allowed:
            req_status = self._req_status.get(req_id)
            if req_status is None:
                continue
            saved.extend(
                (gs, gs.next_stored_chunk_idx) for gs in req_status.group_states
            )
            if self.policy.hold_all_chunks:
                # The base offers chunks from next_stored_chunk_idx only; the
                # allowed set alone decides what this holder stores. Keep SWA
                # groups bounded to their trailing reachable window so the
                # base _update_req_states scan stays O(window).
                for gi, gs in enumerate(req_status.group_states):
                    keep = self._sw_keep_by_group.get(gi)
                    if keep is None:
                        gs.next_stored_chunk_idx = 0
                    else:
                        gs.next_stored_chunk_idx = max(0, len(gs.offload_keys) - keep)
        try:
            with self._manager.only_store_keys(allowed):
                meta = base_build(scheduler_output)
        finally:
            for gs, idx in saved:
                gs.next_stored_chunk_idx = idx
            self.allowed = {}
        for req_id in self.to_release:
            if not self.blocks.get(req_id):
                self._finish(req_id, "released_requests")
        self.to_release = set()
        return meta

    def take_urgent(self) -> set[str]:
        """The late-store holders of this step (stored without the fence)."""
        urgent, self.urgent = self.urgent, set()
        return urgent

    # -- state --------------------------------------------------------------
    def _unregister(self, req_id: str) -> None:
        for bid in self.blocks.pop(req_id, ()):
            owners = self.owners.get(bid)
            if owners is not None:
                owners.discard(req_id)
                if not owners:
                    del self.owners[bid]
                    self.registered_hashes.pop(bid, None)

    def _finish(self, req_id: str, counter: str) -> None:
        """Finish a held request without storing it, without the base
        finish path (which would store every chunk past
        ``next_stored_chunk_idx``, reused blocks included); `counter` names
        why ("dropped_requests": a block was reused; "released_requests":
        per block, nothing left to store)."""
        self._unregister(req_id)
        req_status = self._req_status.get(req_id)
        if req_status is None:
            return
        self.counters[counter] += 1
        req_status.finished_signaled = True
        self._manager.on_request_finished(req_status.req_context)
        if not req_status.transfer_jobs:
            del self._req_status[req_id]

    def _register(self, req_id: str) -> bool:
        """Hold a finished request; False if it has nothing left to store."""
        req_status = self._req_status.get(req_id)
        if req_status is None:
            return False
        bpc = self._blocks_per_chunk
        hold_all = self.policy.per_block and self.policy.hold_all_chunks
        # Request granularity holds only the chunks the base store covers: a
        # keyed tail block the prefix cache never committed (block-boundary
        # finish, abort mid-prefill) is reused first and would drop or flush
        # the holder at once. Block granularity still holds every keyed
        # chunk (the base store skips such a chunk anyway).
        # TODO(https://github.com/vllm-project/vllm-torchtpu/issues/4169):
        # bound block granularity too (RFC item 3 of the #3180 / #3139
        # follow-ups), with an A/B on the served config.
        storable = (
            self._storable_chunks(req_status)
            if self._storable_chunks is not None and not self.policy.per_block
            else None
        )
        blocks: set[int] = set()
        for i, group_state in enumerate(req_status.group_states):
            # Only blocks of keyed (full) chunks can be stored; the partial
            # tail block has no hash, so the pool reuses it first.
            num_chunks = len(group_state.offload_keys)
            if storable is not None:
                num_chunks = min(num_chunks, storable[i])
            keep = self._sw_keep_by_group.get(i)
            if keep is not None:
                start = max(0, (num_chunks - keep) * bpc)
            else:
                start = 0 if hold_all else group_state.next_stored_chunk_idx * bpc
            end = num_chunks * bpc
            blocks.update(b for b in group_state.block_ids[start:end] if b != 0)
        if not blocks:
            return False
        self.blocks[req_id] = blocks
        for bid in blocks:
            self.owners.setdefault(bid, set()).add(req_id)
        if self._compares_hashes and self.block_pool is not None:
            pool_blocks = self.block_pool.blocks
            for bid in blocks:
                self.registered_hashes[bid] = pool_blocks[bid].block_hash
        return True

    @property
    def _compares_hashes(self) -> bool:
        """Whether `_register` records the held blocks' hashes: request
        granularity drops a holder only for a reallocated block, and
        ``late_store`` stores only a reallocated block late. Block
        granularity without ``late_store`` stops holding a block that left
        the free queue either way, so it records none."""
        return self.policy.late_store or not self.policy.per_block

    def _reallocated(self, bids: Set[int]) -> set[int]:
        """The held blocks among `bids` (blocks that left the free queue this
        step) that the pool handed out as new blocks, not as prefix hits.

        vLLM's `BlockPool.get_new_blocks` resets a block's `block_hash`, and
        `touch` (prefix hit) keeps it, so a block whose hash differs from the
        one recorded at `_register` was reallocated. That covers a new hash
        set by `cache_blocks` in the same step: a block with the old hash
        would have been a hit. A block registered without a hash (a keyed
        chunk the prefix cache never committed) cannot be a prefix hit, so
        leaving the free queue means it was reallocated."""
        if self.block_pool is None:
            return set()
        pool_blocks = self.block_pool.blocks
        late: set[int] = set()
        for bid in bids:
            if bid not in self.registered_hashes:
                continue
            registered = self.registered_hashes[bid]
            if registered is None or pool_blocks[bid].block_hash != registered:
                late.add(bid)
        return late

    def _forget_blocks(self, bids: Set[int]) -> set[str]:
        """Stop tracking `bids` for their holders; the holders left empty."""
        emptied: set[str] = set()
        for bid in bids:
            self.registered_hashes.pop(bid, None)
            for req_id in self.owners.pop(bid, ()):
                blocks = self.blocks.get(req_id)
                if blocks is None:
                    continue
                blocks.discard(bid)
                if not blocks:
                    emptied.add(req_id)
        return emptied

    # -- request granularity -------------------------------------------------
    def _near_eviction(self) -> list[str]:
        """Held requests with a block among the next ``window_blocks`` the
        free queue hands out, oldest first, at most ``max_requests_per_step``.
        Without a block pool, every held request (store at finish)."""
        if self.block_pool is None:
            return list(self.blocks)
        limit = self.policy.max_requests_per_step
        picked: dict[str, None] = {}
        for block in _free_queue_head(self.block_pool, self.policy.window_blocks):
            for req_id in self.owners.get(block.block_id, ()):
                picked.setdefault(req_id)
            if len(picked) >= limit:
                break
        return list(picked)[:limit]

    def _output_requests(
        self, scheduler_output: SchedulerOutput, allocated: set[int]
    ) -> SchedulerOutput:
        """No running request stores (no write-through), newly finished
        requests are held (their finish deferred), and held requests near
        eviction finish now, so the base stores them."""
        c = self.counters
        c["steps"] += 1
        c["allocated_blocks"] += len(allocated)
        finished = set(scheduler_output.finished_req_ids or ())
        passed = {r for r in finished if not self._register(r)}
        # After registering: a request that finished last step may already
        # have a block reallocated by this step's allocation. Its base store
        # would read the new contents, so the holder is finished without a
        # store. A prefix hit keeps the block's contents and hash: the holder
        # keeps the block, and its later store reads the same bytes. A block
        # that left the free queue counts as reallocated without a block
        # pool, as a copy destination, without a recorded hash, or when its
        # holder was registered this step (the hash was recorded after this
        # step's allocation, so it cannot tell).
        reused = allocated & self.owners.keys()
        if self.block_pool is None:
            reallocated = reused
        else:
            registered_now = set().union(*(self.blocks[r] for r in finished - passed))
            reallocated = (
                self._reallocated(reused)
                | (reused - self.registered_hashes.keys())
                | (reused & copy_destinations(scheduler_output))
                | (reused & registered_now)
            )
        for req_id in {r for bid in reallocated for r in self.owners.get(bid, ())}:
            self._finish(req_id, "dropped_requests")
        flush = self._near_eviction()
        for req_id in flush:
            self._unregister(req_id)
        c["flushed_requests"] += len(flush)
        c["held_requests"] = len(self.blocks)
        self._maybe_log()
        return dataclasses.replace(
            scheduler_output,
            finished_req_ids=passed | set(flush),
            num_scheduled_tokens={},
        )

    # -- block granularity ---------------------------------------------------
    def _window_blocks(self) -> dict[str, set[int]]:
        """Held blocks among the next ``window_blocks`` the free queue hands
        out, by holder. Without a block pool, every held block (store at
        finish, as request granularity does)."""
        if self.block_pool is None:
            return {r: set(bs) for r, bs in self.blocks.items()}
        picked: dict[str, set[int]] = {}
        for block in _free_queue_head(self.block_pool, self.policy.window_blocks):
            for req_id in self.owners.get(block.block_id, ()):
                picked.setdefault(req_id, set()).add(block.block_id)
        return picked

    def _output_blocks(
        self, scheduler_output: SchedulerOutput, allocated: set[int]
    ) -> SchedulerOutput:
        """For each holder with blocks near the free-queue head, store only
        the chunks of those blocks (`build` limits `prepare_store` to them),
        and keep the holder for the rest."""
        c = self.counters
        c["steps"] += 1
        c["allocated_blocks"] += len(allocated)
        finished = set(scheduler_output.finished_req_ids or ())
        passed = {r for r in finished if not self._register(r)}
        # A held block handed out again lost its contents (reallocation) or is
        # now held by a running request that registers it at its own finish
        # (prefix hit): either way its old holder no longer stores it.
        reused = allocated & self.owners.keys()
        c["blocks_left_queue"] += len(reused)
        bpc = self._blocks_per_chunk
        picked = self._window_blocks()
        urgent: set[str] = set()
        if self.policy.late_store and reused:
            # Reallocated this step before the window reached them: store now.
            # Holders registered this step are skipped (their last forward may
            # not have been fenced yet), and so are copy destinations: the
            # runner writes the copied bytes into them before the late store
            # reads them.
            new_holders = finished - passed
            late = self._reallocated(reused) - copy_destinations(scheduler_output)
            for bid in late:
                for req_id in self.owners.get(bid, ()):
                    if req_id in new_holders:
                        continue
                    picked.setdefault(req_id, set()).add(bid)
                    urgent.add(req_id)
            c["late_store_requests"] += len(urgent)
        release = self._forget_blocks(reused - set().union(*picked.values()))
        allowed: dict[str, set] = {}
        for req_id, bids in picked.items():
            req_status = self._req_status.get(req_id)
            if req_status is None:
                continue
            keys: set = set()
            chunk_bids: set[int] = set()
            for group_state in req_status.group_states:
                block_ids = group_state.block_ids
                chunks = {i // bpc for i, b in enumerate(block_ids) if b in bids}
                for ci in chunks:
                    if ci < len(group_state.offload_keys):
                        keys.add(group_state.offload_keys[ci])
                    chunk_bids.update(
                        b for b in block_ids[ci * bpc : (ci + 1) * bpc] if b != 0
                    )
            if keys:
                allowed[req_id] = keys
                c["stored_chunks"] += len(keys)
            release |= self._forget_blocks(chunk_bids | bids)
        self.allowed = allowed
        self.urgent = urgent & allowed.keys()
        self.to_release = release - passed
        c["held_requests"] = len(self.blocks)
        self._maybe_log()
        return dataclasses.replace(
            scheduler_output,
            finished_req_ids=passed,
            num_scheduled_tokens=dict.fromkeys(allowed, 0),
        )

    # -- logging -------------------------------------------------------------
    def _maybe_log(self, interval_s: float = 30.0) -> None:
        """One log line per interval. Not on the KV Transfer stats line: the
        Prometheus logger asserts every stats key is registered, and with
        no ``spec_name`` in the connector config its spec lookup resolves to
        the CPU spec, so names added by this spec would not be registered.
        ``allocated_blocks / steps`` (blocks handed out per step, i.e. the
        eviction rate at steady state) is what ``window_blocks`` should
        cover for a few steps."""
        now = time.monotonic()
        last = self._last_log
        if last is None:
            self._last_log = now
            return
        if now - last < interval_s:
            return
        c = self.counters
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
            len(self.owners),
        )
        if self.policy.per_block:
            logger.info(
                "KV write-back per block: %d chunks stored, %d held blocks left "
                "the free queue (hit or reuse), %d holders released, %d late "
                "stores",
                c["stored_chunks"],
                c["blocks_left_queue"],
                c["released_requests"],
                c["late_store_requests"],
            )
        held = c["held_requests"]
        c.clear()
        c["held_requests"] = held
        self._last_log = now
