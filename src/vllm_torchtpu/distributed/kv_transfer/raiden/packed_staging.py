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
"""Model-agnostic 1-storage packed Stage-3 Raiden staging controller.

Multi-pool heterogeneous KV models can coalesce every KV cache array for one
logical block into a single block-major ``int8`` HBM staging row so Stage-3
Raiden registers 1 storage / 1 pool and executes 1 DMA per block.

Config parsing, HBM reserve calculation, bounded chunked pack/unpack, and the
``PackedStage3StagingController`` lifecycle live here; tags, manifests,
byte spans, and layout fingerprints live in their sibling ``raiden`` modules.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import torch

from vllm_torchtpu.distributed.kv_transfer.raiden.byte_spans import (
    PoolSpanRegistration,
    lower_symmetric_identity_spans,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import (
    event_is_retired,
    record_fence_event,
    synchronize_tensors,
)

if TYPE_CHECKING:
    from vllm_torchtpu.offload.raiden_staging import StagingBuffer, StagingRows

logger = init_logger(__name__)

# kv_connector_extra_config key on TPURaidenConnector: packed staging rows per
# rank (0 or absent: off). Mirrors offload/raiden_staging's ``staging_blocks``.
PACKED_STAGING_ROWS_KEY = "packed_staging_rows"

# Cap per-call pack/unpack pair counts so precompile builds only bounded
# buckets ([8, 32, 128]) and transient HBM stays bounded regardless of depth.
PACKED_STAGE3_CHUNK_MAX = 128


def parse_packed_staging_rows(extra_config: Mapping[str, Any]) -> int:
    """Parse ``kv_connector_extra_config["packed_staging_rows"]`` (0 when off)."""
    value = extra_config.get(PACKED_STAGING_ROWS_KEY)
    if value is None or value == "":
        return 0
    if isinstance(value, bool):
        raise ValueError(f"{PACKED_STAGING_ROWS_KEY} must be an integer, got {value!r}")
    try:
        rows = int(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"{PACKED_STAGING_ROWS_KEY} must be an integer, got {value!r}"
        ) from None
    if rows < 0 or str(rows) != str(value).strip():
        raise ValueError(
            f"{PACKED_STAGING_ROWS_KEY} must be a non-negative integer, got {value!r}"
        )
    return rows


def packed_staging_hbm_reserve_from_leaves(rows: int, leaves: Mapping[str, Any]) -> int:
    """HBM bytes taken by ``rows`` packed Stage-3 staging rows on one worker."""
    if rows <= 0:
        return 0
    from vllm_torchtpu.offload.raiden_staging import (
        padded_row_bytes,
        staged_layer_page_bytes,
    )

    pages = staged_layer_page_bytes(leaves, skip_draft_kv=False)
    if not pages:
        return 0
    return rows * padded_row_bytes(sum(pages.values()))


def packed_staging_hbm_reserve_bytes(
    rows: int, kv_cache_spec: Mapping[str, Any]
) -> int:
    """Runner-side HBM reserve for ``rows`` packed Stage-3 staging rows."""
    if rows <= 0:
        return 0
    from vllm_torchtpu.offload.raiden_staging import flatten_runner_kv_cache_specs

    return packed_staging_hbm_reserve_from_leaves(
        rows, flatten_runner_kv_cache_specs(kv_cache_spec)
    )


def pack_blocks_chunked(
    staging: StagingBuffer,
    blocks: Sequence[int],
    rows: Sequence[int],
    *,
    chunk_max: int = PACKED_STAGE3_CHUNK_MAX,
) -> None:
    """Pack ``blocks[i] -> rows[i]`` in chunks of at most ``chunk_max`` pairs."""
    if len(blocks) != len(rows):
        raise ValueError(
            f"blocks and rows length mismatch: {len(blocks)} vs {len(rows)}"
        )
    if chunk_max <= 0:
        raise ValueError(f"chunk_max must be positive, got {chunk_max}")
    if not blocks:
        return
    if len(set(rows)) != len(rows):
        raise ValueError("pack_blocks_chunked requires distinct target rows")
    for start in range(0, len(blocks), chunk_max):
        staging.pack(
            blocks[start : start + chunk_max],
            rows[start : start + chunk_max],
        )


def unpack_blocks_chunked(
    staging: StagingBuffer,
    rows: Sequence[int],
    blocks: Sequence[int],
    *,
    chunk_max: int = PACKED_STAGE3_CHUNK_MAX,
) -> None:
    """Unpack ``rows[i] -> blocks[i]`` in chunks of at most ``chunk_max`` pairs."""
    if len(rows) != len(blocks):
        raise ValueError(
            f"rows and blocks length mismatch: {len(rows)} vs {len(blocks)}"
        )
    if chunk_max <= 0:
        raise ValueError(f"chunk_max must be positive, got {chunk_max}")
    if not rows:
        return
    if len(set(blocks)) != len(blocks):
        raise ValueError("unpack_blocks_chunked requires distinct destination blocks")
    for start in range(0, len(rows), chunk_max):
        staging.unpack(
            rows[start : start + chunk_max],
            blocks[start : start + chunk_max],
        )


class PackedStage3StagingController:
    """Worker-side 1-storage packed Stage-3 staging lifecycle controller.

    Manages HBM staging row allocation, producer send queuing/batch-packing,
    consumer TP-synchronized row allocation, event-fenced unpack retirement,
    and TTL-bounded quarantine for uncertain Stage-3 timeouts.
    """

    def __init__(
        self,
        *,
        tag: str,
        staging: StagingBuffer,
        rows: StagingRows,
        chunk_max: int = PACKED_STAGE3_CHUNK_MAX,
    ) -> None:
        if chunk_max <= 0:
            raise ValueError(f"chunk_max must be positive, got {chunk_max}")
        self.tag = tag
        self.staging = staging
        self.rows = rows
        self.chunk_max = chunk_max
        self.send_rows: dict[str, list[int]] = {}
        self.pending_sends: deque[tuple[str, Any]] = deque()
        self.pending_send_ids: set[str] = set()
        self.recv_rows: dict[str, list[int]] = {}
        self.pending_loads: deque[tuple[str, Any, bool]] = deque()
        self.unpacking: list[tuple[list[str], Any]] = []
        self.unpacked_reqs: set[str] = set()
        self.local_retired: dict[str, bool] = {}
        self.rank_retirements: dict[str, dict[int, bool]] = {}
        # Rank-0 owned quarantine for uncertain Stage-3 timeouts without a
        # native terminal: req_id -> (dst_rows, reclaim_at_unix_s).
        self.quarantined: dict[str, tuple[list[int], float]] = {}

    @property
    def num_rows(self) -> int:
        return int(self.rows.num_rows)

    @property
    def num_pending_sends(self) -> int:
        return len(self.pending_sends)

    @property
    def has_pending_sends(self) -> bool:
        return bool(self.pending_sends)

    @property
    def has_pending_loads(self) -> bool:
        return bool(self.pending_loads)

    def sync_staging(self, wait: bool = True) -> None:
        """Enqueue the staging writes; ``wait=False`` leaves the host free
        when the caller fences them some other way (prefill_async)."""
        synchronize_tensors([self.staging.tensor], wait=wait)

    def drop_pending_send(self, req_id: str) -> bool:
        """Removes a queued (not yet packed or registered) send."""
        if req_id not in self.pending_send_ids:
            return False
        self.pending_send_ids.discard(req_id)
        self.pending_sends = deque(
            (rid, meta) for rid, meta in self.pending_sends if rid != req_id
        )
        return True

    def release_send_rows(self, req_id: str) -> None:
        rows = self.send_rows.pop(req_id, None)
        if rows is not None:
            self.rows.give(rows)

    def enqueue_sends(
        self,
        *,
        reqs_to_send: Mapping[str, Any],
        page_tokens: int,
        src_dcp_size: int,
        terminal_sends: Mapping[str, Any],
        registered_sends: Mapping[str, Any],
    ) -> None:
        """Validate and queue producer send requests for packed staging."""
        logical_block_tokens = page_tokens * src_dcp_size
        for req_id, req_meta in reqs_to_send.items():
            uuid = int(req_meta.uuid)
            num_tokens = int(req_meta.num_tokens or 0)
            expiration_time = float(req_meta.expiration_time)
            if num_tokens <= 0:
                raise ValueError("Stage-3 producer send metadata requires num_tokens")
            if expiration_time <= 0:
                raise ValueError(
                    "Stage-3 producer send metadata requires a positive expiration_time"
                )
            scheduler_ids = tuple(
                int(block_id) for block_id in req_meta.local_block_ids
            )
            expected_pages = (
                num_tokens + logical_block_tokens - 1
            ) // logical_block_tokens
            if len(scheduler_ids) != expected_pages:
                raise ValueError(
                    "Stage-3 packed producer send block count mismatch: "
                    f"got {len(scheduler_ids)}, expected {expected_pages} for "
                    f"{num_tokens} tokens at page_tokens={page_tokens}, "
                    f"dcp_size={src_dcp_size}"
                )
            if len(scheduler_ids) > self.num_rows:
                raise ValueError(
                    f"Stage-3 packed send for req_id={req_id} needs "
                    f"{len(scheduler_ids)} staging rows, exceeding capacity "
                    f"{self.num_rows}"
                )
            terminal = terminal_sends.get(req_id)
            if terminal is not None:
                if (
                    terminal.uuid != uuid
                    or terminal.local_block_ids != scheduler_ids
                    or terminal.num_tokens != num_tokens
                ):
                    raise ValueError(
                        "Conflicting replay after terminal Stage-3 producer "
                        f"registration for req_id={req_id}"
                    )
                continue
            existing = registered_sends.get(req_id)
            if existing is not None:
                if (
                    existing.uuid != uuid
                    or existing.local_block_ids != scheduler_ids
                    or existing.num_tokens != num_tokens
                ):
                    raise ValueError(
                        "Conflicting duplicate Stage-3 producer registration "
                        f"for req_id={req_id}"
                    )
                continue
            if req_id in self.pending_send_ids:
                for pending_id, pending_meta in self.pending_sends:
                    if pending_id != req_id:
                        continue
                    pending_ids = tuple(
                        int(block_id) for block_id in pending_meta.local_block_ids
                    )
                    if (
                        int(pending_meta.uuid) != uuid
                        or pending_ids != scheduler_ids
                        or int(pending_meta.num_tokens or 0) != num_tokens
                    ):
                        raise ValueError(
                            "Conflicting duplicate queued Stage-3 producer "
                            f"registration for req_id={req_id}"
                        )
                    break
                continue
            self.pending_sends.append((req_id, req_meta))
            self.pending_send_ids.add(req_id)

    def drain_pending_sends(
        self,
        *,
        page_tokens: int,
        src_dcp_size: int,
        transfer_rank: int,
        transfer_parallelism: int,
        row_bytes: int,
        register_one: Callable[
            [str, Any, tuple[int, ...], list[int], list[PoolSpanRegistration]], bool
        ],
        wait: bool = True,
    ) -> None:
        """Pack as many queued sends as fit in HBM staging and register them.

        ``register_one`` returns ``True`` when the registration succeeded and
        now owns ``src_rows``, or ``False`` when the registration was already
        cancelled and ``src_rows`` should be returned immediately. If
        ``register_one`` raises before a live controller registration exists,
        ``register_one`` must either return ``False`` or not leave an active
        registration referencing ``src_rows``; any subsequent unattempted batch
        rows are always returned to ``self.rows``.

        ``wait=False`` registers without waiting for the packs to execute; only
        for sends whose consumer cannot pull before a fence the caller places
        behind them (prefill_async: the step's sampled-token copy).
        """
        if not self.pending_sends:
            return
        batch: list[tuple[str, Any, tuple[int, ...], list[int]]] = []
        while self.pending_sends:
            req_id, req_meta = self.pending_sends[0]
            scheduler_ids = tuple(
                int(block_id) for block_id in req_meta.local_block_ids
            )
            src_rows = self.rows.take(len(scheduler_ids))
            if src_rows is None:
                break
            self.pending_sends.popleft()
            self.pending_send_ids.discard(req_id)
            batch.append((req_id, req_meta, scheduler_ids, src_rows))

        if not batch:
            return

        all_blocks: list[int] = []
        all_rows: list[int] = []
        for _, _, scheduler_ids, src_rows in batch:
            all_blocks.extend(scheduler_ids)
            all_rows.extend(src_rows)
        try:
            pack_blocks_chunked(
                self.staging, all_blocks, all_rows, chunk_max=self.chunk_max
            )
            if wait:
                self.sync_staging()
            else:
                self.sync_staging(wait=False)
        except Exception:
            for _, _, _, src_rows in batch:
                self.rows.give(src_rows)
            raise

        for idx, (req_id, req_meta, scheduler_ids, src_rows) in enumerate(batch):
            num_tokens = int(req_meta.num_tokens or 0)
            try:
                pool_spans = [
                    lower_symmetric_identity_spans(
                        tag=self.tag,
                        num_tokens=num_tokens,
                        page_tokens=page_tokens,
                        dcp_size=src_dcp_size,
                        transfer_rank=transfer_rank,
                        transfer_parallelism=transfer_parallelism,
                        live_bytes_per_block=row_bytes,
                        block_ids=src_rows,
                    )
                ]
            except Exception:
                for _, _, _, rem_rows in batch[idx:]:
                    self.rows.give(rem_rows)
                raise
            try:
                registered = register_one(
                    req_id, req_meta, scheduler_ids, src_rows, pool_spans
                )
            except Exception:
                # Only return rows for later unattempted requests; the current
                # request's rows may already be referenced by a live controller
                # registration if register_one failed after registering.
                for _, _, _, rem_rows in batch[idx + 1 :]:
                    self.rows.give(rem_rows)
                raise
            if registered:
                self.send_rows[req_id] = src_rows
            else:
                self.rows.give(src_rows)

    def enqueue_load(
        self,
        *,
        req_id: str,
        req_meta: Any,
        local_blocks: Sequence[int],
        synchronous: bool,
    ) -> bool:
        """Queue a consumer load if ``local_blocks`` fits staging capacity."""
        if not local_blocks or len(local_blocks) > self.num_rows:
            return False
        self.pending_loads.append((req_id, req_meta, synchronous))
        return True

    def mark_local_retired(self, req_id: str) -> None:
        if req_id in self.recv_rows:
            self.local_retired.setdefault(req_id, True)

    def pending_local_active_loads(self, tp_rank: int) -> set[str]:
        return {
            req_id
            for req_id in self.recv_rows
            if req_id not in self.unpacked_reqs
            and req_id not in self.local_retired
            and tp_rank not in self.rank_retirements.get(req_id, {})
        }

    def poll_unpacking(self) -> None:
        if not self.unpacking:
            return
        still_unpacking: list[tuple[list[str], Any]] = []
        for req_ids, event in self.unpacking:
            if event_is_retired(event):
                for req_id in req_ids:
                    self.local_retired[req_id] = True
            else:
                still_unpacking.append((req_ids, event))
        self.unpacking = still_unpacking

    def wait_for_unpacks(self) -> None:
        while self.unpacking:
            self.poll_unpacking()
            if self.unpacking:
                time.sleep(0.001)

    def reclaim_expired_quarantine(self) -> None:
        """Return quarantined rows once producer registry TTL + pull timeout
        have both elapsed, guaranteeing no late H2D can still target them."""
        if not self.quarantined:
            return
        now = time.time()
        reclaimed = 0
        for req_id in list(self.quarantined):
            rows, reclaim_at = self.quarantined[req_id]
            if now < reclaim_at:
                continue
            del self.quarantined[req_id]
            self.rows.give(rows)
            reclaimed += len(rows)
        if reclaimed:
            logger.info(
                "Reclaimed %d quarantined Stage-3 packed staging rows after "
                "registry TTL + pull timeout; %d/%d rows free",
                reclaimed,
                self.rows.num_free,
                self.rows.num_rows,
            )

    def sync_consumer_retirements(
        self,
        *,
        tp_group: Any,
        tp_rank: int,
        reclaim_delay_s: float,
    ) -> None:
        """Return consumer staging rows only once every TP rank retires its
        unpack/terminal; quarantine rows on uncertain timeouts."""
        if tp_group is None or tp_rank == 0:
            self.reclaim_expired_quarantine()
        if not self.recv_rows:
            return
        self.poll_unpacking()
        delta = dict(self.local_retired)
        self.local_retired.clear()
        if tp_group is not None:
            world_size = int(tp_group.world_size)
            all_deltas: list[dict[str, bool] | None] = [None] * world_size
            torch.distributed.all_gather_object(
                all_deltas, delta, group=tp_group.cpu_group
            )
            rank_deltas = [d or {} for d in all_deltas]
        else:
            world_size = 1
            rank_deltas = [delta]

        for rank_idx, rank_delta in enumerate(rank_deltas):
            for req_id, safe_to_reuse in rank_delta.items():
                if req_id not in self.recv_rows:
                    continue
                reports = self.rank_retirements.setdefault(req_id, {})
                reports[rank_idx] = safe_to_reuse

        for req_id in list(self.rank_retirements):
            reports = self.rank_retirements[req_id]
            if len(reports) < world_size:
                continue
            del self.rank_retirements[req_id]
            dst_rows = self.recv_rows.pop(req_id, None)
            self.unpacked_reqs.discard(req_id)
            if dst_rows is None:
                continue
            if all(reports.values()):
                if tp_group is None or tp_rank == 0:
                    self.rows.give(dst_rows)
            else:
                if tp_group is None or tp_rank == 0:
                    self.quarantined[req_id] = (
                        dst_rows,
                        time.time() + reclaim_delay_s,
                    )
                logger.warning(
                    "Quarantining %d Stage-3 packed staging rows for req_id=%s "
                    "for %.0fs after uncertain Stage-3 timeout without native "
                    "terminal",
                    len(dst_rows),
                    req_id,
                    reclaim_delay_s,
                )

    def handle_transfer_outcomes(
        self,
        *,
        done_recving: Sequence[str],
        failed_recving: Sequence[str],
        expired_uncertain: set[str],
        finished_loads_pending_cleanup: set[str],
        load_block_ids: Mapping[str, list[int]],
    ) -> None:
        """Unpack newly landed consumer transfers and record failure retirements."""
        self.poll_unpacking()
        landed_reqs: list[tuple[str, list[int], list[int]]] = []
        for req_id in done_recving:
            dst_rows = self.recv_rows.get(req_id)
            if (
                dst_rows is None
                or req_id in self.unpacked_reqs
                or req_id in self.local_retired
            ):
                continue
            self.unpacked_reqs.add(req_id)
            if req_id in finished_loads_pending_cleanup:
                self.local_retired[req_id] = True
                continue
            local_blocks = load_block_ids.get(req_id)
            if not local_blocks or len(local_blocks) != len(dst_rows):
                n_local = 0 if not local_blocks else len(local_blocks)
                raise RuntimeError(
                    f"Stage-3 packed unpack block mismatch for req_id={req_id}: "
                    f"dst_rows={len(dst_rows)}, local_blocks={n_local}"
                )
            landed_reqs.append((req_id, dst_rows, list(local_blocks)))

        if landed_reqs:
            all_rows: list[int] = []
            all_blocks: list[int] = []
            for _, dst_rows, local_blocks in landed_reqs:
                all_rows.extend(dst_rows)
                all_blocks.extend(local_blocks)
            if len(set(all_blocks)) == len(all_blocks):
                unpack_blocks_chunked(
                    self.staging, all_rows, all_blocks, chunk_max=self.chunk_max
                )
            else:
                for _, dst_rows, local_blocks in landed_reqs:
                    unpack_blocks_chunked(
                        self.staging,
                        dst_rows,
                        local_blocks,
                        chunk_max=self.chunk_max,
                    )
            synchronize_tensors(list(self.staging.pools), wait=False)
            event = record_fence_event()
            self.unpacking.append(([req_id for req_id, _, _ in landed_reqs], event))

        for req_id in failed_recving:
            if (
                req_id in self.recv_rows
                and req_id not in self.unpacked_reqs
                and req_id not in self.local_retired
            ):
                self.local_retired[req_id] = req_id not in expired_uncertain

    def drain_pending_loads(
        self,
        *,
        tp_group: Any,
        tp_rank: int,
        aborted_req_ids: set[str],
        load_block_ids: Mapping[str, list[int]],
        reclaim_delay_s: float,
        on_drop: Callable[[str, Any, bool, bool], None],
        on_dispatch: Callable[[str, Any, list[int], bool], None],
    ) -> set[str]:
        """Allocate TP-synchronized staging rows for queued consumer loads and
        dispatch them. Must be called at a TP-wide step boundary."""
        self.sync_consumer_retirements(
            tp_group=tp_group,
            tp_rank=tp_rank,
            reclaim_delay_s=reclaim_delay_s,
        )
        if not self.pending_loads:
            return set()

        decisions: tuple[list[str], list[str], list[tuple[str, list[int]]]] | None = (
            None
        )
        if tp_group is None or tp_rank == 0:
            aborted_list: list[str] = []
            unschedulable_list: list[str] = []
            allocated_list: list[tuple[str, list[int]]] = []
            for req_id, _, _ in self.pending_loads:
                if req_id in aborted_req_ids:
                    aborted_list.append(req_id)
            aborted_set = set(aborted_list)
            quarantined_rows = sum(len(rows) for rows, _ in self.quarantined.values())
            usable_capacity = self.num_rows - quarantined_rows
            for req_id, _, _ in self.pending_loads:
                if req_id in aborted_set:
                    continue
                need = len(load_block_ids[req_id])
                if need > usable_capacity:
                    # Even after every active load retires, this request cannot
                    # fit while quarantined rows are held; fail pre-arm so the
                    # queue cannot wedge indefinitely.
                    unschedulable_list.append(req_id)
                    continue
                dst_rows = self.rows.take(need)
                if dst_rows is None:
                    break
                allocated_list.append((req_id, dst_rows))
            decisions = (aborted_list, unschedulable_list, allocated_list)
        if tp_group is not None:
            decisions = tp_group.broadcast_object(decisions, src=0)
        assert decisions is not None
        aborted_list, unschedulable_list, allocated_list = decisions

        drop_set = set(aborted_list) | set(unschedulable_list)
        if drop_set:
            aborted_set = set(aborted_list)
            kept: deque[tuple[str, Any, bool]] = deque()
            for entry in self.pending_loads:
                req_id, req_meta, synchronous = entry
                if req_id not in drop_set:
                    kept.append(entry)
                    continue
                on_drop(req_id, req_meta, synchronous, req_id in aborted_set)
            self.pending_loads = kept

        dispatched: set[str] = set()
        for req_id, dst_rows in allocated_list:
            entry_id, req_meta, synchronous = self.pending_loads.popleft()
            assert entry_id == req_id, (
                f"TP packed-load queue diverged: expected {req_id}, got {entry_id}"
            )
            assert req_id not in self.recv_rows, (
                f"Duplicate active packed staging allocation for req_id={req_id}"
            )
            self.recv_rows[req_id] = list(dst_rows)
            on_dispatch(req_id, req_meta, list(dst_rows), synchronous)
            dispatched.add(req_id)
        return dispatched
