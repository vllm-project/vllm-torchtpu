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
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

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

# Per-rank SHM gather chunk cap for same-node TP Stage-3 control sync.
# 256 KiB comfortably holds >4,000 request-ID retirement deltas while using
# only 7 MiB total /dev/shm across 7 follower rings (4 chunks each).
_SHM_GATHER_MAX_CHUNK_BYTES = 262144
_SHM_GATHER_MAX_CHUNKS = 4


class ShmObjectAllGather:
    """Same-node POSIX SHM object all-gather with symmetric Gloo fallback.

    Uses per-follower vLLM ``MessageQueue`` SHM rings into rank 0 followed by
    ``tp_group.broadcast_object`` (~0.12 ms vs ~4.6 ms Gloo TCP on 8 ranks).
    Falls back symmetrically across all ranks to
    ``torch.distributed.all_gather_object`` on multi-host groups, mocks, or any
    SHM ring initialization failure on any rank.
    """

    def __init__(self) -> None:
        self._state: tuple[Any, Any, list[Any]] | None = None
        self._disabled = False

    def _init(self, tp_group: Any) -> bool:
        if self._state is not None:
            return self._state[0] is tp_group
        if self._disabled:
            return False
        from vllm.distributed.device_communicators.shm_broadcast import MessageQueue
        from vllm.distributed.parallel_state import (
            GroupCoordinator,
            in_the_same_node_as,
        )

        if (
            not isinstance(tp_group, GroupCoordinator)
            or tp_group.mq_broadcaster is None
            or int(tp_group.world_size) <= 1
            or not isinstance(tp_group.cpu_group, torch.distributed.ProcessGroup)
        ):
            self._disabled = True
            return False
        same_node = in_the_same_node_as(tp_group.cpu_group, source_rank=0)
        if not all(same_node):
            self._disabled = True
            return False
        world_size = int(tp_group.world_size)
        rank = int(tp_group.rank_in_group)
        send_q: Any = None
        handle: Any = None
        if rank != 0:
            try:
                send_q = MessageQueue(
                    n_reader=1,
                    n_local_reader=1,
                    local_reader_ranks=[0],
                    max_chunk_bytes=_SHM_GATHER_MAX_CHUNK_BYTES,
                    max_chunks=_SHM_GATHER_MAX_CHUNKS,
                )
                handle = send_q.export_handle()
            except Exception as exc:  # pylint: disable=broad-except
                logger.warning(
                    "Stage-3 SHM gather ring init failed on rank %d; "
                    "falling back to Gloo all_gather: %s",
                    rank,
                    exc,
                )
                send_q = None
                handle = None
        all_handles: list[Any] = [None] * world_size
        torch.distributed.all_gather_object(
            all_handles, handle, group=tp_group.cpu_group
        )
        if any(h is None for h in all_handles[1:]):
            self._disabled = True
            return False
        recv_qs: list[Any] = []
        rank0_ok = True
        if rank == 0:
            try:
                for peer_rank in range(1, world_size):
                    mq = MessageQueue.create_from_handle(all_handles[peer_rank], 0)
                    if mq.buffer is None or mq.buffer.shared_memory.buf is None:
                        raise FileNotFoundError(
                            f"SHM segment missing for peer rank {peer_rank}"
                        )
                    recv_qs.append(mq)
            except Exception as exc:  # pylint: disable=broad-except
                logger.warning(
                    "Stage-3 SHM gather attach failed on rank 0; "
                    "falling back to Gloo all_gather: %s",
                    exc,
                )
                recv_qs.clear()
                rank0_ok = False
        # Confirm rank-0 SHM attachment before any rank enters wait_until_ready().
        ready_flags: list[bool | None] = [None] * world_size
        torch.distributed.all_gather_object(
            ready_flags, rank0_ok, group=tp_group.cpu_group
        )
        if not ready_flags[0]:
            self._disabled = True
            return False
        if rank == 0:
            for mq in recv_qs:
                mq.wait_until_ready()
        else:
            assert send_q is not None
            send_q.wait_until_ready()
        self._state = (tp_group, send_q, recv_qs)
        return True

    def __call__(self, tp_group: Any, obj: Any) -> list[Any]:
        if self._init(tp_group):
            assert self._state is not None
            _, send_q, recv_qs = self._state
            rank = int(tp_group.rank_in_group)
            if rank == 0:
                gathered = [obj]
                for mq in recv_qs:
                    gathered.append(mq.dequeue())
                return tp_group.broadcast_object(gathered, src=0)
            assert send_q is not None
            send_q.enqueue(obj)
            return tp_group.broadcast_object(None, src=0)
        world_size = int(tp_group.world_size)
        out: list[Any] = [None] * world_size
        torch.distributed.all_gather_object(out, obj, group=tp_group.cpu_group)
        return out


class _RowSubsetPool:
    """Disjoint free list over an explicit subset of staging row IDs."""

    def __init__(self, row_ids: Sequence[int]) -> None:
        if not row_ids:
            raise ValueError("row_ids must be non-empty")
        self.num_rows = len(row_ids)
        self._free: list[int] = list(reversed(row_ids))
        self._taken: set[int] = set()

    @property
    def num_free(self) -> int:
        return len(self._free)

    def take(self, n: int) -> list[int] | None:
        assert 0 < n <= self.num_rows, (n, self.num_rows)
        if n > len(self._free):
            return None
        taken = [self._free.pop() for _ in range(n)]
        self._taken.update(taken)
        return taken

    def give(self, rows: Sequence[int]) -> None:
        for row in rows:
            assert row in self._taken, f"staging row {row} returned twice"
            self._taken.remove(row)
            self._free.append(row)


class _PreparedPackedSend(NamedTuple):
    req_id: str
    req_meta: Any
    scheduler_ids: tuple[int, ...]
    src_rows: list[int]
    draft_src_rows: list[int] | None
    pool_spans: list[PoolSpanRegistration]


@dataclass(frozen=True)
class Stage3Slice:
    """One suffix-first Stage-3 transfer slice covering logical pages
    ``[start_page, end_page)``."""

    slice_index: int
    slice_req_id: str
    slice_uuid: int
    start_page: int
    end_page: int
    slice_num_tokens: int
    has_draft: bool
    skip_pages: int
    local_start: int
    local_end: int

    @property
    def page_count(self) -> int:
        return self.end_page - self.start_page

    @property
    def transfer_page_count(self) -> int:
        return self.local_end - self.local_start

    @property
    def is_skipped(self) -> bool:
        return self.transfer_page_count <= 0


@dataclass(frozen=True)
class Stage3SlicePlan:
    """Complete suffix-first slice plan shared by Stage-3 producer and consumer."""

    num_pages: int
    prefix_pages: int
    slice_pages: int
    slices: tuple[Stage3Slice, ...]

    @property
    def needed_slices(self) -> tuple[Stage3Slice, ...]:
        return tuple(s for s in self.slices if not s.is_skipped)

    @property
    def skipped_slices(self) -> tuple[Stage3Slice, ...]:
        return tuple(s for s in self.slices if s.is_skipped)


def stage3_slice_plan(
    *,
    req_id: str,
    uuid: int,
    num_tokens: int,
    logical_block_tokens: int,
    slice_pages: int = 0,
    skip_tokens: int = 0,
) -> Stage3SlicePlan:
    """Partition logical pages ``[0, N)`` from the tail backward into slices of
    at most ``slice_pages`` pages.

    When ``slice_pages == 0`` or ``N <= slice_pages``, returns a single slice
    using ``(req_id, uuid)`` verbatim (byte-identical to unsliced Stage-3).
    When ``N > slice_pages``, slice ``0`` is the tail ``[N - T, N)`` carrying
    ``(req_id, uuid)`` and optional draft SWA KV; earlier slices ``k >= 1`` use
    ``(f"{req_id}#s{k}", uuid + k)`` with target KV only.
    """
    if num_tokens <= 0:
        raise ValueError(f"num_tokens must be positive, got {num_tokens}")
    if logical_block_tokens <= 0:
        raise ValueError(
            f"logical_block_tokens must be positive, got {logical_block_tokens}"
        )
    if slice_pages < 0:
        raise ValueError(f"slice_pages must be non-negative, got {slice_pages}")
    if skip_tokens < 0:
        raise ValueError(f"skip_tokens must be non-negative, got {skip_tokens}")
    if skip_tokens % logical_block_tokens != 0:
        raise ValueError(
            f"skip_tokens={skip_tokens} must align to "
            f"logical_block_tokens={logical_block_tokens}"
        )
    if skip_tokens >= num_tokens:
        raise ValueError(
            f"skip_tokens={skip_tokens} must be strictly less than "
            f"num_tokens={num_tokens}"
        )

    num_pages = (num_tokens + logical_block_tokens - 1) // logical_block_tokens
    prefix_pages = skip_tokens // logical_block_tokens
    effective_slice = num_pages if slice_pages <= 0 else min(slice_pages, num_pages)

    slices: list[Stage3Slice] = []
    end_page = num_pages
    slice_index = 0
    while end_page > 0:
        start_page = max(0, end_page - effective_slice)
        is_tail = slice_index == 0
        slice_req_id = req_id if is_tail else f"{req_id}#s{slice_index}"
        slice_uuid = int(uuid) + slice_index
        slice_num_tokens = (
            num_tokens - start_page * logical_block_tokens
            if is_tail
            else (end_page - start_page) * logical_block_tokens
        )
        if end_page <= prefix_pages:
            skip_pages = end_page - start_page
            local_start = 0
            local_end = 0
        else:
            skip_pages = max(0, prefix_pages - start_page)
            local_start = (start_page + skip_pages) - prefix_pages
            local_end = end_page - prefix_pages
        slices.append(
            Stage3Slice(
                slice_index=slice_index,
                slice_req_id=slice_req_id,
                slice_uuid=slice_uuid,
                start_page=start_page,
                end_page=end_page,
                slice_num_tokens=slice_num_tokens,
                has_draft=is_tail,
                skip_pages=skip_pages,
                local_start=local_start,
                local_end=local_end,
            )
        )
        end_page = start_page
        slice_index += 1

    return Stage3SlicePlan(
        num_pages=num_pages,
        prefix_pages=prefix_pages,
        slice_pages=slice_pages,
        slices=tuple(slices),
    )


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


def packed_staging_hbm_reserve_from_leaves(
    rows: int,
    leaves: Mapping[str, Any],
    *,
    draft_kv_swa_cap: bool = False,
    draft_rows: int = 0,
) -> int:
    """HBM bytes taken by Stage-3 packed staging rows on one worker."""
    if rows <= 0:
        return 0
    from vllm_torchtpu.offload.raiden_staging import (
        draft_layer_page_bytes,
        padded_row_bytes,
        staged_layer_page_bytes,
    )

    pages = staged_layer_page_bytes(leaves, skip_draft_kv=draft_kv_swa_cap)
    if not pages:
        return 0
    total = rows * padded_row_bytes(sum(pages.values()))
    if draft_kv_swa_cap and draft_rows > 0:
        draft_pages = draft_layer_page_bytes(leaves)
        if draft_pages:
            total += draft_rows * padded_row_bytes(sum(draft_pages.values()))
    return total


def packed_staging_hbm_reserve_bytes(
    rows: int,
    kv_cache_spec: Mapping[str, Any],
    *,
    draft_kv_swa_cap: bool = False,
    draft_rows: int = 0,
) -> int:
    """Runner-side HBM reserve for Stage-3 packed staging rows."""
    if rows <= 0:
        return 0
    from vllm_torchtpu.offload.raiden_staging import flatten_runner_kv_cache_specs

    return packed_staging_hbm_reserve_from_leaves(
        rows,
        flatten_runner_kv_cache_specs(kv_cache_spec),
        draft_kv_swa_cap=draft_kv_swa_cap,
        draft_rows=draft_rows,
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


@dataclass(frozen=True)
class _PackedSendSlice:
    """Producer-side send metadata for one packed Stage-3 slice."""

    base_req_id: str
    slice_req_id: str
    uuid: int
    local_block_ids: tuple[int, ...]
    num_tokens: int
    expiration_time: float
    has_draft: bool


def take_disjoint_pair(
    target_pool: StagingRows,
    target_n: int,
    draft_pool: StagingRows,
    draft_n: int,
) -> tuple[list[int], list[int], bool] | None:
    """Allocate ``target_n`` target rows and ``draft_n`` draft rows, preferring
    numerically disjoint IDs so Raiden ``dst_window_blocks`` is not bypassed.

    Returns ``None`` if either pool lacks enough free rows. Otherwise returns
    ``(target_rows, draft_rows, is_disjoint)``: achieves exact disjointness
    whenever ``|T| >= target_n and |D| >= draft_n and |T | D| >= target_n + draft_n``
    by drawing target rows from ``T \\ D`` before ``T & D``, and falls back to
    standard (possibly overlapping) allocation with ``is_disjoint=False`` when
    disjointness is impossible so callers never deadlock under quarantine.
    """
    assert 0 < target_n <= target_pool.num_rows, (target_n, target_pool.num_rows)
    assert 0 < draft_n <= draft_pool.num_rows, (draft_n, draft_pool.num_rows)
    if target_n > target_pool.num_free or draft_n > draft_pool.num_free:
        return None
    d_free_set = set(draft_pool._free)
    t_only = [r for r in target_pool._free if r not in d_free_set]
    if len(t_only) + len(draft_pool._free) >= target_n + draft_n:
        if len(t_only) >= target_n:
            taken_t = t_only[-target_n:][::-1]
        else:
            need_shared = target_n - len(t_only)
            shared = [r for r in target_pool._free if r in d_free_set]
            taken_t = t_only[::-1] + shared[-need_shared:][::-1]
        taken_t_set = set(taken_t)
        d_avail = [r for r in draft_pool._free if r not in taken_t_set]
        taken_d = d_avail[-draft_n:][::-1]
        taken_d_set = set(taken_d)
        target_pool._free = [r for r in target_pool._free if r not in taken_t_set]
        target_pool._taken.update(taken_t)
        draft_pool._free = [r for r in draft_pool._free if r not in taken_d_set]
        draft_pool._taken.update(taken_d)
        return taken_t, taken_d, True
    taken_t_fb = target_pool.take(target_n)
    taken_d_fb = draft_pool.take(draft_n)
    assert taken_t_fb is not None and taken_d_fb is not None
    return taken_t_fb, taken_d_fb, False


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
        slice_pages: int = 0,
        draft_tag: str | None = None,
        draft_staging: StagingBuffer | None = None,
        draft_rows: StagingRows | None = None,
        draft_sliding_window: int | None = None,
        draft_block_translator: Callable[[Sequence[int], str], list[int]] | None = None,
        small_lane_rows: int = 0,
        small_lane_max_pages: int = 0,
        all_gather: ShmObjectAllGather | None = None,
        dst_window_blocks: int = 0,
        load_srpt_credit_pages: int = 0,
        load_wire_cap_pages: int = 0,
        load_min_inflight_reqs: int = 0,
        load_floor_max_pages: int = 0,
        load_small_bypass_pages: int = 0,
        load_small_bypass_headroom_pages: int = 0,
        load_srpt_max_wait_s: float = 0.5,
        sync_unpack: bool = False,
    ) -> None:
        if chunk_max <= 0:
            raise ValueError(f"chunk_max must be positive, got {chunk_max}")
        if slice_pages < 0:
            raise ValueError(f"slice_pages must be non-negative, got {slice_pages}")
        if dst_window_blocks < 0:
            raise ValueError(
                f"dst_window_blocks must be non-negative, got {dst_window_blocks}"
            )
        if (
            load_srpt_credit_pages < 0
            or load_wire_cap_pages < 0
            or load_min_inflight_reqs < 0
            or load_floor_max_pages < 0
            or load_small_bypass_pages < 0
            or load_small_bypass_headroom_pages < 0
        ):
            raise ValueError(
                "load admission page/concurrency bounds must be non-negative"
            )
        if load_srpt_max_wait_s < 0:
            raise ValueError(
                f"load_srpt_max_wait_s must be non-negative, got {load_srpt_max_wait_s}"
            )
        if small_lane_rows < 0 or small_lane_max_pages < 0:
            raise ValueError(
                "small_lane_rows and small_lane_max_pages must be non-negative"
            )
        draft_args = (draft_tag, draft_staging, draft_rows, draft_sliding_window)
        if any(arg is not None for arg in draft_args) and not all(
            arg is not None for arg in draft_args
        ):
            raise ValueError(
                "draft_tag, draft_staging, draft_rows, and draft_sliding_window "
                "must all be provided together"
            )
        if draft_sliding_window is not None and draft_sliding_window <= 0:
            raise ValueError(
                f"draft_sliding_window must be positive, got {draft_sliding_window}"
            )
        self.tag = tag
        self.staging = staging
        self.rows = rows
        self.chunk_max = chunk_max
        self.slice_pages = int(slice_pages)
        self.draft_tag = draft_tag
        self.draft_staging = draft_staging
        self.draft_rows = draft_rows
        self.draft_sliding_window = draft_sliding_window
        self.draft_block_translator = draft_block_translator
        # Optional deterministic 2-lane static partition for unsliced producers:
        # disjoint small/large row pools eliminate HoL blocking behind giant
        # requests with zero cross-rank collectives and zero AB-BA risk.
        self._small_rows: _RowSubsetPool | None = None
        self._small_draft_rows: _RowSubsetPool | None = None
        self._small_row_ids: frozenset[int] = frozenset()
        self._small_draft_row_ids: frozenset[int] = frozenset()
        self._small_lane_max_pages = 0
        self._large_lane_capacity = int(rows.num_rows)
        if small_lane_rows > 0:
            if self.slice_pages > 0:
                raise ValueError("small_lane_rows requires unsliced staging")
            if small_lane_rows >= int(rows.num_rows):
                raise ValueError(
                    f"small_lane_rows ({small_lane_rows}) must be < "
                    f"rows.num_rows ({rows.num_rows})"
                )
            large_lane_capacity = int(rows.num_rows) - int(small_lane_rows)
            if (
                small_lane_max_pages <= 0
                or small_lane_max_pages > small_lane_rows
                or small_lane_max_pages >= large_lane_capacity
            ):
                raise ValueError(
                    f"small_lane_max_pages ({small_lane_max_pages}) must be in "
                    f"[1, min({small_lane_rows}, {large_lane_capacity - 1})]"
                )
            if draft_rows is not None and int(draft_rows.num_rows) != int(
                rows.num_rows
            ):
                raise ValueError(
                    "small_lane_rows requires draft_rows.num_rows == rows.num_rows"
                )
            small_ids = rows.take(small_lane_rows)
            assert small_ids is not None
            self._small_rows = _RowSubsetPool(small_ids)
            self._small_row_ids = frozenset(small_ids)
            if draft_rows is not None:
                small_draft_ids = draft_rows.take(small_lane_rows)
                assert small_draft_ids is not None
                self._small_draft_rows = _RowSubsetPool(small_draft_ids)
                self._small_draft_row_ids = frozenset(small_draft_ids)
            self._small_lane_max_pages = int(small_lane_max_pages)
            self._large_lane_capacity = large_lane_capacity
        self.send_rows: dict[str, list[int]] = {}
        self.draft_send_rows: dict[str, list[int]] = {}
        self.pending_sends: deque[tuple[str, Any]] = deque()
        self._small_pending_sends: deque[tuple[str, Any]] = deque()
        self.pending_send_ids: set[str] = set()
        self._all_gather = (
            all_gather if all_gather is not None else ShmObjectAllGather()
        )
        # Async producer packs enqueued on the TPU stream awaiting fence
        # retirement before controller registration:
        # deque of (prepared_items, fence_event).
        self.packing_sends: deque[tuple[list[_PreparedPackedSend], Any]] = deque()
        self.packing_send_ids: dict[str, tuple[int, tuple[int, ...], int]] = {}
        # Packing slices cancelled while their TPU pack DMA is still in flight;
        # skipped at registration and freed only once the pack fence retires.
        self.cancelled_packing_send_ids: set[str] = set()
        self.recv_rows: dict[str, list[int]] = {}
        self.draft_recv_rows: dict[str, list[int]] = {}
        self.draft_local_offsets: dict[str, int] = {}
        self.pending_loads: deque[tuple[str, Any, bool]] = deque()
        self.unpacking: list[tuple[list[str], Any]] = []
        self.unpacked_reqs: set[str] = set()
        self.local_retired: dict[str, bool] = {}
        self.rank_retirements: dict[str, dict[int, bool]] = {}
        self.sync_unpack = bool(sync_unpack)
        self.local_wire_outcomes: dict[str, str] = {}
        self.rank_wire_outcomes: dict[str, dict[int, str]] = {}
        self.synced_unpack_ready: list[str] = []
        self.synced_failed: list[str] = []
        self.synced_aborted: list[str] = []
        # Rank-0 owned quarantine for uncertain Stage-3 timeouts without a
        # native terminal: req_id -> (dst_rows, reclaim_at_unix_s).
        self.quarantined: dict[str, tuple[list[int], float]] = {}
        self.draft_quarantined: dict[str, tuple[list[int], float]] = {}
        # Producer-side quarantine for failed sends whose sibling sub-plans may
        # still be in flight: req_id -> (src_rows, reclaim_at_unix_s).
        self.send_quarantined: dict[str, tuple[list[int], float]] = {}
        self.draft_send_quarantined: dict[str, tuple[list[int], float]] = {}
        # Consumer-side Raiden sub-transfer windowing & SRPT admission config.
        self.dst_window_blocks = int(dst_window_blocks)
        if (
            self.dst_window_blocks > 0
            and self.draft_rows is not None
            and not self.draft_rows._taken
        ):
            # Pop draft rows from the high end so target (low) and draft (high)
            # are naturally disjoint without modifying StagingRows itself.
            self.draft_rows._free.reverse()
        self.load_srpt_credit_pages = int(load_srpt_credit_pages)
        self.load_wire_cap_pages = int(load_wire_cap_pages)
        self.load_min_inflight_reqs = int(load_min_inflight_reqs)
        self.load_floor_max_pages = int(load_floor_max_pages)
        self.load_small_bypass_pages = int(load_small_bypass_pages)
        self.load_small_bypass_headroom_pages = int(load_small_bypass_headroom_pages)
        self.load_srpt_max_wait_s = float(load_srpt_max_wait_s)
        # Consumer loads allocated with disjoint target/draft IDs eligible for
        # Raiden dst_window_blocks chaining (deterministic across all TP ranks).
        self.windowed_reqs: set[str] = set()
        self._window_disjoint_fallbacks = 0
        # Rank-0 owned backoff, deadline, and SRPT fairness tracking.
        self._retry_not_before: dict[str, float] = {}
        self._retry_deadlines: dict[str, float] = {}
        self._retried_loads: set[str] = set()
        self._load_enqueued_at: dict[str, float] = {}
        self._load_bypass_pages: dict[str, int] = {}
        self._load_dispatched_at: dict[str, float] = {}

    @property
    def has_draft_swa(self) -> bool:
        return self.draft_staging is not None

    @property
    def num_rows(self) -> int:
        return int(self.rows.num_rows)

    @property
    def draft_num_rows(self) -> int:
        return int(self.draft_rows.num_rows) if self.draft_rows is not None else 0

    @property
    def num_pending_sends(self) -> int:
        return len(self.pending_sends) + len(self._small_pending_sends)

    @property
    def has_pending_sends(self) -> bool:
        return bool(self.pending_sends or self._small_pending_sends)

    def iter_pending_sends(self) -> Iterable[tuple[str, Any]]:
        yield from self._small_pending_sends
        yield from self.pending_sends

    def pending_send_pages(self) -> int:
        """Total source pages queued in ``pending_sends`` awaiting staging rows."""
        return sum(len(meta.local_block_ids) for _, meta in self.iter_pending_sends())

    def _give_send_rows(self, rows: Sequence[int]) -> None:
        if self._small_rows is not None and rows and rows[0] in self._small_row_ids:
            self._small_rows.give(rows)
        else:
            self.rows.give(rows)

    def _give_draft_send_rows(self, rows: Sequence[int]) -> None:
        if (
            self._small_draft_rows is not None
            and rows
            and rows[0] in self._small_draft_row_ids
        ):
            self._small_draft_rows.give(rows)
        elif self.draft_rows is not None:
            self.draft_rows.give(rows)

    def all_gather_objects(self, tp_group: Any, obj: Any) -> list[Any]:
        """Gather ``obj`` from every rank in ``tp_group`` via ``_all_gather``."""
        return self._all_gather(tp_group, obj)

    @property
    def has_packing_sends(self) -> bool:
        return bool(self.packing_sends)

    @property
    def has_pending_loads(self) -> bool:
        return bool(self.pending_loads)

    def sync_staging(self) -> None:
        tensors = [self.staging.tensor]
        if self.draft_staging is not None:
            tensors.append(self.draft_staging.tensor)
        synchronize_tensors(tensors, wait=True)

    def enqueue_staging_pack_fence(self) -> Any:
        """Enqueue staging pack writes without blocking and record a stream fence."""
        tensors = [self.staging.tensor]
        if self.draft_staging is not None:
            tensors.append(self.draft_staging.tensor)
        synchronize_tensors(tensors, wait=False)
        return record_fence_event()

    @property
    def has_send_quarantine(self) -> bool:
        return bool(self.send_quarantined or self.draft_send_quarantined)

    def release_send_rows(self, req_id: str) -> None:
        rows = self.send_rows.pop(req_id, None)
        if rows is not None:
            self._give_send_rows(rows)
        draft_rows = self.draft_send_rows.pop(req_id, None)
        if draft_rows is not None and self.draft_rows is not None:
            self._give_draft_send_rows(draft_rows)

    def quarantine_send_rows(self, req_id: str, reclaim_delay_s: float) -> None:
        """Hold failed producer send rows until registry TTL + pull timeout
        so any late sibling sub-plan cannot read overwritten staging data."""
        reclaim_at = time.time() + max(float(reclaim_delay_s), 0.0)
        rows = self.send_rows.pop(req_id, None)
        draft_rows = self.draft_send_rows.pop(req_id, None)
        if rows is not None:
            self.send_quarantined[req_id] = (rows, reclaim_at)
        if draft_rows is not None and self.draft_rows is not None:
            self.draft_send_quarantined[req_id] = (draft_rows, reclaim_at)
        if rows is not None or draft_rows is not None:
            logger.warning(
                "Quarantining %d target (+%d draft) producer Stage-3 packed "
                "staging rows for req_id=%s for %.0fs after sender transfer failure",
                len(rows) if rows is not None else 0,
                len(draft_rows) if draft_rows is not None else 0,
                req_id,
                reclaim_delay_s,
            )

    def reclaim_expired_send_quarantine(self) -> None:
        """Return quarantined producer send rows once their reclaim window elapses."""
        if not self.send_quarantined and not self.draft_send_quarantined:
            return
        now = time.time()
        reclaimed = 0
        for req_id in list(self.send_quarantined):
            rows, reclaim_at = self.send_quarantined[req_id]
            if now < reclaim_at:
                continue
            del self.send_quarantined[req_id]
            self._give_send_rows(rows)
            reclaimed += len(rows)
        draft_reclaimed = 0
        if self.draft_rows is not None:
            for req_id in list(self.draft_send_quarantined):
                d_rows, reclaim_at = self.draft_send_quarantined[req_id]
                if now < reclaim_at:
                    continue
                del self.draft_send_quarantined[req_id]
                self._give_draft_send_rows(d_rows)
                draft_reclaimed += len(d_rows)
        if reclaimed or draft_reclaimed:
            logger.info(
                "Reclaimed %d target (+%d draft) quarantined producer Stage-3 "
                "packed staging rows after failure hold",
                reclaimed,
                draft_reclaimed,
            )

    def return_unregistered_send_rows(
        self, src_rows: Sequence[int], pool_spans: Sequence[PoolSpanRegistration]
    ) -> None:
        """Return target (and optional SWA draft) send rows on pre-register failure."""
        self._give_send_rows(src_rows)
        if self.draft_rows is not None and self.draft_tag is not None:
            for reg in pool_spans:
                if reg.tag == self.draft_tag:
                    self._give_draft_send_rows(list(reg.block_ids))
                    break

    @property
    def max_transfer_rows(self) -> int:
        """Maximum target rows a single staged transfer may touch."""
        if self.slice_pages > 0:
            return min(self.num_rows, self.slice_pages)
        return self._large_lane_capacity

    def load_fits(
        self,
        *,
        req_meta: Any,
        local_blocks: Sequence[int],
        logical_block_tokens: int = 0,
    ) -> bool:
        """Return whether a single staged load fits target and draft capacity."""
        if not local_blocks or len(local_blocks) > self.max_transfer_rows:
            return False
        wants_draft = (
            self.draft_rows is not None
            and self.draft_sliding_window is not None
            and req_meta.has_draft
        )
        if wants_draft:
            assert self.draft_sliding_window is not None
            if logical_block_tokens <= 0:
                raise ValueError(
                    "logical_block_tokens must be positive when draft SWA staging is on"
                )
            from vllm_torchtpu.offload.draft_swa import draft_swa_stage3_transfer_plan

            plan = draft_swa_stage3_transfer_plan(
                num_tokens=int(req_meta.num_tokens),
                skip_tokens=int(req_meta.skip_tokens or 0),
                sliding_window=self.draft_sliding_window,
                logical_block_tokens=logical_block_tokens,
            )
            if plan.draft_block_count > self.draft_num_rows:
                return False
        return True

    def cancel_pending_send_slices(
        self, slice_ids: Iterable[str]
    ) -> list[_PackedSendSlice]:
        """Drop queued producer slices matching ``slice_ids`` in FIFO order."""
        targets = set(slice_ids) & self.pending_send_ids
        if not targets:
            return []
        dropped: list[_PackedSendSlice] = []
        kept_small: deque[tuple[str, Any]] = deque()
        for req_id, req_meta in self._small_pending_sends:
            if req_id in targets:
                self.pending_send_ids.discard(req_id)
                dropped.append(req_meta)
            else:
                kept_small.append((req_id, req_meta))
        self._small_pending_sends = kept_small
        kept: deque[tuple[str, Any]] = deque()
        for req_id, req_meta in self.pending_sends:
            if req_id in targets:
                self.pending_send_ids.discard(req_id)
                dropped.append(req_meta)
            else:
                kept.append((req_id, req_meta))
        self.pending_sends = kept
        return dropped

    def enqueue_sends(
        self,
        *,
        reqs_to_send: Mapping[str, Any],
        page_tokens: int,
        src_dcp_size: int,
        terminal_sends: Mapping[str, Any],
        registered_sends: Mapping[str, Any],
    ) -> dict[str, tuple[str, ...]]:
        """Validate and queue producer send requests for packed staging.

        Returns ``base_req_id -> tuple(slice_req_ids)`` for newly enqueued
        multi-slice requests (empty when unsliced or ``N <= slice_pages``).
        """
        logical_block_tokens = page_tokens * src_dcp_size
        staged_entries: list[_PackedSendSlice] = []
        multi_slice_groups: dict[str, tuple[str, ...]] = {}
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
            plan = stage3_slice_plan(
                req_id=req_id,
                uuid=uuid,
                num_tokens=num_tokens,
                logical_block_tokens=logical_block_tokens,
                slice_pages=self.slice_pages,
            )
            to_queue: list[_PackedSendSlice] = []
            any_known = False
            for s in plan.slices:
                slice_ids = scheduler_ids[s.start_page : s.end_page]
                if len(slice_ids) > self.max_transfer_rows:
                    raise ValueError(
                        f"Stage-3 packed send for req_id={s.slice_req_id} needs "
                        f"{len(slice_ids)} staging rows, exceeding capacity "
                        f"{self.max_transfer_rows}"
                    )
                if (
                    s.has_draft
                    and self.draft_rows is not None
                    and self.draft_sliding_window is not None
                ):
                    from vllm_torchtpu.offload.draft_swa import (
                        draft_swa_live_block_slice,
                    )

                    first_swa, num_pages = draft_swa_live_block_slice(
                        s.slice_num_tokens,
                        self.draft_sliding_window,
                        logical_block_tokens,
                    )
                    draft_need = num_pages - first_swa
                    max_draft = (
                        self._large_lane_capacity
                        if self._small_draft_rows is not None
                        else self.draft_num_rows
                    )
                    if draft_need > max_draft:
                        raise ValueError(
                            "Stage-3 draft packed send for "
                            f"req_id={s.slice_req_id} needs {draft_need} draft "
                            f"staging rows, exceeding capacity {max_draft}"
                        )
                terminal = terminal_sends.get(s.slice_req_id)
                if terminal is not None:
                    if (
                        terminal.uuid != s.slice_uuid
                        or terminal.local_block_ids != slice_ids
                        or terminal.num_tokens != s.slice_num_tokens
                    ):
                        raise ValueError(
                            "Conflicting replay after terminal Stage-3 producer "
                            f"registration for req_id={s.slice_req_id}"
                        )
                    any_known = True
                    continue
                existing = registered_sends.get(s.slice_req_id)
                if existing is not None:
                    if (
                        existing.uuid != s.slice_uuid
                        or existing.local_block_ids != slice_ids
                        or existing.num_tokens != s.slice_num_tokens
                    ):
                        raise ValueError(
                            "Conflicting duplicate Stage-3 producer registration "
                            f"for req_id={s.slice_req_id}"
                        )
                    any_known = True
                    continue
                if s.slice_req_id in self.packing_send_ids:
                    pack_uuid, pack_ids, pack_tokens = self.packing_send_ids[
                        s.slice_req_id
                    ]
                    if (
                        pack_uuid != s.slice_uuid
                        or pack_ids != slice_ids
                        or pack_tokens != s.slice_num_tokens
                    ):
                        raise ValueError(
                            "Conflicting duplicate packing Stage-3 producer "
                            f"registration for req_id={s.slice_req_id}"
                        )
                    any_known = True
                    continue
                if s.slice_req_id in self.pending_send_ids:
                    for pending_id, pending_meta in self.iter_pending_sends():
                        if pending_id != s.slice_req_id:
                            continue
                        pending_ids = tuple(
                            int(block_id) for block_id in pending_meta.local_block_ids
                        )
                        if (
                            int(pending_meta.uuid) != s.slice_uuid
                            or pending_ids != slice_ids
                            or int(pending_meta.num_tokens or 0) != s.slice_num_tokens
                        ):
                            raise ValueError(
                                "Conflicting duplicate queued Stage-3 producer "
                                f"registration for req_id={s.slice_req_id}"
                            )
                        break
                    any_known = True
                    continue
                to_queue.append(
                    _PackedSendSlice(
                        base_req_id=req_id,
                        slice_req_id=s.slice_req_id,
                        uuid=s.slice_uuid,
                        local_block_ids=slice_ids,
                        num_tokens=s.slice_num_tokens,
                        expiration_time=expiration_time,
                        has_draft=s.has_draft,
                    )
                )
            if not any_known and to_queue:
                staged_entries.extend(to_queue)
                if len(plan.slices) > 1:
                    multi_slice_groups[req_id] = tuple(
                        s.slice_req_id for s in plan.slices
                    )
        for entry in staged_entries:
            if (
                self._small_rows is not None
                and len(entry.local_block_ids) <= self._small_lane_max_pages
            ):
                self._small_pending_sends.append((entry.slice_req_id, entry))
            else:
                self.pending_sends.append((entry.slice_req_id, entry))
            self.pending_send_ids.add(entry.slice_req_id)
        return multi_slice_groups

    def cancel_packing_send_slices(
        self, slice_req_ids: set[str]
    ) -> list[tuple[str, int]]:
        """Mark still-packing sibling slices cancelled without freeing rows early.

        Staging rows remain held until ``drain_packing_sends()`` observes the
        in-flight pack fence retire, avoiding DMA use-after-free while skipping
        controller registration for the cancelled slices.
        """
        if not slice_req_ids or not self.packing_send_ids:
            return []
        cancelled: list[tuple[str, int]] = []
        for req_id, (uuid, _, _) in self.packing_send_ids.items():
            if (
                req_id in slice_req_ids
                and req_id not in self.cancelled_packing_send_ids
            ):
                self.cancelled_packing_send_ids.add(req_id)
                cancelled.append((req_id, uuid))
        return cancelled

    def _clear_packing_send_batch(
        self,
        prepared: Sequence[_PreparedPackedSend],
        *,
        return_rows: bool,
    ) -> None:
        for item in prepared:
            self.packing_send_ids.pop(item.req_id, None)
            if return_rows:
                self.cancelled_packing_send_ids.discard(item.req_id)
                self._give_send_rows(item.src_rows)
                if item.draft_src_rows is not None and self.draft_rows is not None:
                    self._give_draft_send_rows(item.draft_src_rows)

    def _register_packed_send_batch(
        self,
        prepared: Sequence[_PreparedPackedSend],
        register_one: Callable[
            [str, Any, tuple[int, ...], list[int], list[PoolSpanRegistration]], bool
        ],
    ) -> None:
        for idx, item in enumerate(prepared):
            if item.req_id in self.cancelled_packing_send_ids:
                self.cancelled_packing_send_ids.discard(item.req_id)
                self._give_send_rows(item.src_rows)
                if item.draft_src_rows is not None and self.draft_rows is not None:
                    self._give_draft_send_rows(item.draft_src_rows)
                continue
            try:
                registered = register_one(
                    item.req_id,
                    item.req_meta,
                    item.scheduler_ids,
                    item.src_rows,
                    item.pool_spans,
                )
            except Exception:
                # Only return rows for later unattempted requests; the current
                # request's rows may already be referenced by a live controller
                # registration if register_one failed after registering.
                for rem in prepared[idx + 1 :]:
                    self.cancelled_packing_send_ids.discard(rem.req_id)
                    self._give_send_rows(rem.src_rows)
                    if rem.draft_src_rows is not None and self.draft_rows is not None:
                        self._give_draft_send_rows(rem.draft_src_rows)
                raise
            if registered:
                self.send_rows[item.req_id] = item.src_rows
                if item.draft_src_rows is not None:
                    self.draft_send_rows[item.req_id] = item.draft_src_rows
            else:
                self._give_send_rows(item.src_rows)
                if item.draft_src_rows is not None and self.draft_rows is not None:
                    self._give_draft_send_rows(item.draft_src_rows)

    def drain_packing_sends(
        self,
        *,
        register_one: Callable[
            [str, Any, tuple[int, ...], list[int], list[PoolSpanRegistration]], bool
        ],
        wait: bool = False,
    ) -> int:
        """Register async-packed sends once their TPU pack fence retires.

        When ``wait=False``, polls non-blockingly in FIFO order and stops at
        the first still-running pack. When ``wait=True``, synchronizes every
        currently queued pack fence before registering.
        """
        drained = 0
        while self.packing_sends:
            prepared, event = self.packing_sends[0]
            if not wait:
                try:
                    retired = event_is_retired(event)
                except Exception:
                    self.packing_sends.popleft()
                    self._clear_packing_send_batch(prepared, return_rows=True)
                    raise
                if not retired:
                    break
                self.packing_sends.popleft()
                self._clear_packing_send_batch(prepared, return_rows=False)
            else:
                self.packing_sends.popleft()
                try:
                    event.synchronize()
                except Exception:
                    self._clear_packing_send_batch(prepared, return_rows=True)
                    raise
                self._clear_packing_send_batch(prepared, return_rows=False)
            self._register_packed_send_batch(prepared, register_one)
            drained += len(prepared)
        return drained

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
        draft_row_bytes: int = 0,
        asynchronous: bool = False,
    ) -> None:
        """Pack as many queued sends as fit in HBM staging and register them.

        When ``asynchronous=True``, enqueues the pack DMA and records a stream
        fence event into ``self.packing_sends`` without blocking the host;
        callers complete registration via :meth:`drain_packing_sends`.

        ``register_one`` returns ``True`` when the registration succeeded and
        now owns ``src_rows``, or ``False`` when the registration was already
        cancelled and ``src_rows`` should be returned immediately. If
        ``register_one`` raises before a live controller registration exists,
        ``register_one`` must either return ``False`` or not leave an active
        registration referencing ``src_rows``; any subsequent unattempted batch
        rows are always returned to ``self.rows``.
        """
        self.reclaim_expired_send_quarantine()
        if not self.has_pending_sends:
            return
        logical_block_tokens = page_tokens * src_dcp_size
        if self.has_draft_swa and draft_row_bytes <= 0:
            raise ValueError(
                f"draft_row_bytes must be positive when draft SWA staging is active, "
                f"got {draft_row_bytes}"
            )
        batch: list[
            tuple[str, Any, tuple[int, ...], list[int], int, list[int] | None]
        ] = []
        lanes: list[tuple[deque[tuple[str, Any]], Any, Any]] = []
        if self._small_rows is not None:
            lanes.append(
                (self._small_pending_sends, self._small_rows, self._small_draft_rows)
            )
        lanes.append((self.pending_sends, self.rows, self.draft_rows))
        for queue, target_pool, draft_pool in lanes:
            while queue:
                req_id, req_meta = queue[0]
                scheduler_ids = tuple(
                    int(block_id) for block_id in req_meta.local_block_ids
                )
                num_tokens = int(req_meta.num_tokens or 0)
                src_rows = target_pool.take(len(scheduler_ids))
                if src_rows is None:
                    break
                first_swa = 0
                draft_src_rows: list[int] | None = None
                wants_draft = (
                    draft_pool is not None
                    and self.draft_sliding_window is not None
                    and (
                        not isinstance(req_meta, _PackedSendSlice) or req_meta.has_draft
                    )
                )
                if wants_draft:
                    assert draft_pool is not None
                    assert self.draft_sliding_window is not None
                    from vllm_torchtpu.offload.draft_swa import (
                        draft_swa_live_block_slice,
                    )

                    first_swa, num_pages = draft_swa_live_block_slice(
                        num_tokens, self.draft_sliding_window, logical_block_tokens
                    )
                    draft_src_rows = draft_pool.take(num_pages - first_swa)
                    if draft_src_rows is None:
                        target_pool.give(src_rows)
                        break
                queue.popleft()
                self.pending_send_ids.discard(req_id)
                batch.append(
                    (
                        req_id,
                        req_meta,
                        scheduler_ids,
                        src_rows,
                        first_swa,
                        draft_src_rows,
                    )
                )

        if not batch:
            return

        prepared: list[_PreparedPackedSend] = []
        event: Any = None
        try:
            for (
                req_id,
                req_meta,
                scheduler_ids,
                src_rows,
                first_swa,
                draft_src_rows,
            ) in batch:
                num_tokens = int(req_meta.num_tokens or 0)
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
                if draft_src_rows is not None and self.draft_tag is not None:
                    draft_num_tokens = num_tokens - first_swa * logical_block_tokens
                    pool_spans.append(
                        lower_symmetric_identity_spans(
                            tag=self.draft_tag,
                            num_tokens=draft_num_tokens,
                            page_tokens=page_tokens,
                            dcp_size=src_dcp_size,
                            transfer_rank=transfer_rank,
                            transfer_parallelism=transfer_parallelism,
                            live_bytes_per_block=draft_row_bytes,
                            block_ids=draft_src_rows,
                        )
                    )
                prepared.append(
                    _PreparedPackedSend(
                        req_id=req_id,
                        req_meta=req_meta,
                        scheduler_ids=scheduler_ids,
                        src_rows=src_rows,
                        draft_src_rows=draft_src_rows,
                        pool_spans=pool_spans,
                    )
                )
            all_blocks: list[int] = []
            all_rows: list[int] = []
            all_draft_blocks: list[int] = []
            all_draft_rows: list[int] = []
            for req_id, _, scheduler_ids, src_rows, first_swa, draft_src_rows in batch:
                all_blocks.extend(scheduler_ids)
                all_rows.extend(src_rows)
                if draft_src_rows is not None:
                    draft_ids: Sequence[int] = scheduler_ids[first_swa:]
                    if self.draft_block_translator is not None:
                        draft_ids = self.draft_block_translator(
                            draft_ids, f"stage3_pack req_id={req_id}"
                        )
                    all_draft_blocks.extend(draft_ids)
                    all_draft_rows.extend(draft_src_rows)
            pack_blocks_chunked(
                self.staging, all_blocks, all_rows, chunk_max=self.chunk_max
            )
            if self.draft_staging is not None and all_draft_blocks:
                pack_blocks_chunked(
                    self.draft_staging,
                    all_draft_blocks,
                    all_draft_rows,
                    chunk_max=self.chunk_max,
                )
            if asynchronous:
                event = self.enqueue_staging_pack_fence()
            else:
                self.sync_staging()
        except Exception:
            for _, _, _, src_rows, _, draft_src_rows in batch:
                self._give_send_rows(src_rows)
                if draft_src_rows is not None and self.draft_rows is not None:
                    self._give_draft_send_rows(draft_src_rows)
            raise

        if asynchronous:
            for item in prepared:
                self.packing_send_ids[item.req_id] = (
                    int(item.req_meta.uuid),
                    item.scheduler_ids,
                    int(item.req_meta.num_tokens or 0),
                )
            self.packing_sends.append((prepared, event))
            return

        self._register_packed_send_batch(prepared, register_one)

    def enqueue_load(
        self,
        *,
        req_id: str,
        req_meta: Any,
        local_blocks: Sequence[int],
        synchronous: bool,
        logical_block_tokens: int = 0,
    ) -> bool:
        """Queue a consumer load if ``local_blocks`` fits staging capacity."""
        if self._small_rows is not None:
            raise ValueError("small_lane_rows is only supported for producer sends")
        if not self.load_fits(
            req_meta=req_meta,
            local_blocks=local_blocks,
            logical_block_tokens=logical_block_tokens,
        ):
            return False
        self.pending_loads.append((req_id, req_meta, synchronous))
        self._load_enqueued_at.setdefault(req_id, time.time())
        self._load_bypass_pages.setdefault(req_id, 0)
        return True

    def mark_local_retired(self, req_id: str) -> None:
        if req_id in self.recv_rows:
            self.local_retired.setdefault(req_id, True)

    def clear_retry_tracking(self, req_id: str) -> None:
        """Drop rank-0 retry backoff/deadline and SRPT bookkeeping for ``req_id``."""
        self._retry_not_before.pop(req_id, None)
        self._retry_deadlines.pop(req_id, None)
        self._retried_loads.discard(req_id)
        self._load_enqueued_at.pop(req_id, None)
        self._load_bypass_pages.pop(req_id, None)

    def requeue_unarmed_load(
        self,
        *,
        req_id: str,
        req_meta: Any,
        synchronous: bool,
        release_rows: bool,
        not_before: float = 0.0,
        deadline: float | None = None,
    ) -> None:
        """Release staging rows for an unarmed consumer load and re-queue it
        at the tail of ``pending_loads``.

        Must run in TP lockstep only after confirming no receiver RDMA was
        armed (e.g. a pre-arm ``Missing producer block registration`` reply),
        preventing unregistered loads from holding consumer staging rows while
        waiting for the producer to drain its own packed staging buffer.
        """
        if req_id not in self.recv_rows:
            raise RuntimeError(
                "Cannot requeue Stage-3 load without active staging rows "
                f"req_id={req_id}"
            )
        if req_id in self.unpacked_reqs:
            raise RuntimeError(
                f"Cannot requeue already-unpacked Stage-3 load req_id={req_id}"
            )
        if req_id in self.local_wire_outcomes or req_id in self.rank_wire_outcomes:
            raise RuntimeError(
                f"Cannot requeue wire-completed Stage-3 load req_id={req_id}"
            )
        dst_rows = self.recv_rows.pop(req_id)
        draft_dst_rows = self.draft_recv_rows.pop(req_id, None)
        self.draft_local_offsets.pop(req_id, None)
        self.local_retired.pop(req_id, None)
        self.rank_retirements.pop(req_id, None)
        self.windowed_reqs.discard(req_id)
        self._load_dispatched_at.pop(req_id, None)
        if release_rows:
            self.rows.give(dst_rows)
            if draft_dst_rows is not None and self.draft_rows is not None:
                self.draft_rows.give(draft_dst_rows)
        self.pending_loads.append((req_id, req_meta, synchronous))
        self._retried_loads.add(req_id)
        now = time.time()
        # Restart the wait-age clock at each re-queue (after backoff) so
        # repeatedly failing unregistered loads do not trip the age guard,
        # while a retried load genuinely starved behind smaller loads ages out
        # and is rescued before hitting its 30s deadline.
        self._load_enqueued_at[req_id] = (
            max(now, float(not_before)) if not_before > 0.0 else now
        )
        self._load_bypass_pages[req_id] = 0
        if not_before > 0.0:
            self._retry_not_before[req_id] = not_before
        else:
            self._retry_not_before.pop(req_id, None)
        if deadline is not None:
            self._retry_deadlines[req_id] = deadline

    def pending_local_active_loads(self, tp_rank: int) -> set[str]:
        return {
            req_id
            for req_id in self.recv_rows
            if req_id not in self.unpacked_reqs
            and req_id not in self.local_retired
            and req_id not in self.local_wire_outcomes
            and tp_rank not in self.rank_retirements.get(req_id, {})
            and tp_rank not in self.rank_wire_outcomes.get(req_id, {})
        }

    def wire_active_loads(self, tp_rank: int) -> set[str]:
        """Return loads still transferring on the wire for admission gating.

        Under ``sync_unpack``, a load stays wire-active until every TP rank
        reports completion (moving it into ``synced_unpack_ready`` or retiring
        it), preventing a fast rank 0 from over-admitting into lagging peers,
        while excluding ``synced_unpack_ready`` so already-landed loads awaiting
        flush do not phantom-block the next step.
        """
        if not self.sync_unpack:
            return self.pending_local_active_loads(tp_rank)
        landed = set(self.synced_unpack_ready)
        return {
            req_id
            for req_id in self.recv_rows
            if req_id not in self.unpacked_reqs
            and req_id not in self.local_retired
            and req_id not in landed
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
        if not self.quarantined and not self.draft_quarantined:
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
        draft_reclaimed = 0
        if self.draft_rows is not None:
            for req_id in list(self.draft_quarantined):
                d_rows, reclaim_at = self.draft_quarantined[req_id]
                if now < reclaim_at:
                    continue
                del self.draft_quarantined[req_id]
                self.draft_rows.give(d_rows)
                draft_reclaimed += len(d_rows)
        if reclaimed or draft_reclaimed:
            logger.info(
                "Reclaimed %d target (+%d draft) quarantined Stage-3 packed "
                "staging rows after registry TTL + pull timeout; %d/%d rows free",
                reclaimed,
                draft_reclaimed,
                self.rows.num_free,
                self.rows.num_rows,
            )

    def _retire_consumer_rows(
        self,
        req_id: str,
        *,
        safe_to_reuse: bool,
        tp_group: Any,
        tp_rank: int,
        reclaim_delay_s: float,
    ) -> None:
        self.rank_retirements.pop(req_id, None)
        self.rank_wire_outcomes.pop(req_id, None)
        self.local_wire_outcomes.pop(req_id, None)
        dst_rows = self.recv_rows.pop(req_id, None)
        draft_dst_rows = self.draft_recv_rows.pop(req_id, None)
        self.draft_local_offsets.pop(req_id, None)
        self.unpacked_reqs.discard(req_id)
        self.windowed_reqs.discard(req_id)
        self._load_dispatched_at.pop(req_id, None)
        if dst_rows is None:
            return
        if safe_to_reuse:
            if tp_group is None or tp_rank == 0:
                self.rows.give(dst_rows)
                if draft_dst_rows is not None and self.draft_rows is not None:
                    self.draft_rows.give(draft_dst_rows)
            return
        if tp_group is None or tp_rank == 0:
            reclaim_at = time.time() + reclaim_delay_s
            self.quarantined[req_id] = (dst_rows, reclaim_at)
            if draft_dst_rows is not None and self.draft_rows is not None:
                self.draft_quarantined[req_id] = (draft_dst_rows, reclaim_at)
        logger.warning(
            "Quarantining %d target (+%d draft) Stage-3 packed staging "
            "rows for req_id=%s for %.0fs after uncertain Stage-3 "
            "timeout or windowed transfer failure",
            len(dst_rows),
            len(draft_dst_rows) if draft_dst_rows is not None else 0,
            req_id,
            reclaim_delay_s,
        )

    def sync_consumer_retirements(
        self,
        *,
        tp_group: Any,
        tp_rank: int,
        reclaim_delay_s: float,
    ) -> None:
        """Return consumer staging rows only once every TP rank retires its
        unpack/terminal; quarantine rows on uncertain timeouts.

        When ``sync_unpack`` is enabled, piggybacks per-rank wire completion
        deltas onto the same SHM all-gather so all TP ranks enqueue
        ``staging.unpack`` on the exact same step.
        """
        if tp_group is None or tp_rank == 0:
            self.reclaim_expired_quarantine()
        if not self.recv_rows:
            return
        self.poll_unpacking()
        retired_delta = dict(self.local_retired)
        self.local_retired.clear()
        wire_delta = dict(self.local_wire_outcomes) if self.sync_unpack else {}
        if self.sync_unpack:
            self.local_wire_outcomes.clear()
        if tp_group is not None:
            world_size = int(tp_group.world_size)
            if self.sync_unpack:
                gathered = self.all_gather_objects(
                    tp_group, (retired_delta, wire_delta)
                )
                rank_deltas = [(item[0] or {}) if item else {} for item in gathered]
                rank_wire_deltas = [
                    (item[1] or {}) if item else {} for item in gathered
                ]
            else:
                all_deltas = self.all_gather_objects(tp_group, retired_delta)
                rank_deltas = [d or {} for d in all_deltas]
                rank_wire_deltas = []
        else:
            world_size = 1
            rank_deltas = [retired_delta]
            rank_wire_deltas = [wire_delta] if self.sync_unpack else []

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
            self._retire_consumer_rows(
                req_id,
                safe_to_reuse=all(reports.values()),
                tp_group=tp_group,
                tp_rank=tp_rank,
                reclaim_delay_s=reclaim_delay_s,
            )

        if self.sync_unpack:
            for rank_idx, w_delta in enumerate(rank_wire_deltas):
                for req_id, status in w_delta.items():
                    if req_id not in self.recv_rows or req_id in self.unpacked_reqs:
                        continue
                    outcomes = self.rank_wire_outcomes.setdefault(req_id, {})
                    outcomes.setdefault(rank_idx, status)
            for req_id in sorted(self.rank_wire_outcomes):
                outcomes = self.rank_wire_outcomes[req_id]
                if len(outcomes) < world_size:
                    continue
                del self.rank_wire_outcomes[req_id]
                if all(v == "done" for v in outcomes.values()):
                    self.synced_unpack_ready.append(req_id)
                    continue
                any_failed = any(v.startswith("fail") for v in outcomes.values())
                safe_to_reuse = all(v != "fail_quarantine" for v in outcomes.values())
                if any_failed:
                    self.synced_failed.append(req_id)
                else:
                    self.synced_aborted.append(req_id)
                self._retire_consumer_rows(
                    req_id,
                    safe_to_reuse=safe_to_reuse,
                    tp_group=tp_group,
                    tp_rank=tp_rank,
                    reclaim_delay_s=reclaim_delay_s,
                )

    def record_wire_outcomes(
        self,
        *,
        tp_rank: int,
        done_recving: Sequence[str],
        failed_recving: Sequence[str],
        expired_uncertain: set[str],
        finished_loads_pending_cleanup: set[str],
    ) -> tuple[list[str], list[str], list[str], list[str]]:
        """Buffer local wire completions for TP-synchronized unpack.

        Returns ``(buffered_done, buffered_failed, passthrough_done,
        passthrough_failed)``. Loads not tracked in ``recv_rows`` pass
        straight through to the immediate path. Failures are processed before
        completions so failure always wins if a request appears in both lists.
        """
        self.poll_unpacking()
        buffered_done: list[str] = []
        passthrough_done: list[str] = []
        buffered_failed: list[str] = []
        passthrough_failed: list[str] = []
        for req_id in failed_recving:
            if req_id not in self.recv_rows:
                passthrough_failed.append(req_id)
                continue
            if (
                req_id in self.unpacked_reqs
                or req_id in self.local_retired
                or req_id in self.local_wire_outcomes
                or tp_rank in self.rank_wire_outcomes.get(req_id, {})
            ):
                continue
            safe = req_id not in expired_uncertain and req_id not in self.windowed_reqs
            self.local_wire_outcomes[req_id] = (
                "fail_safe" if safe else "fail_quarantine"
            )
            buffered_failed.append(req_id)
        for req_id in done_recving:
            if req_id not in self.recv_rows:
                passthrough_done.append(req_id)
                continue
            if (
                req_id in self.unpacked_reqs
                or req_id in self.local_retired
                or req_id in self.local_wire_outcomes
                or tp_rank in self.rank_wire_outcomes.get(req_id, {})
            ):
                continue
            self.local_wire_outcomes[req_id] = (
                "aborted" if req_id in finished_loads_pending_cleanup else "done"
            )
            buffered_done.append(req_id)
        return buffered_done, buffered_failed, passthrough_done, passthrough_failed

    def flush_synced_outcomes(
        self,
        *,
        finished_loads_pending_cleanup: set[str],
        load_block_ids: Mapping[str, list[int]],
    ) -> tuple[list[str], list[str], list[str]]:
        """Execute lockstep unpacks for TP-ready loads and drain resolved
        failures/aborts."""
        ready = self.synced_unpack_ready
        failed = self.synced_failed
        aborted = self.synced_aborted
        self.synced_unpack_ready = []
        self.synced_failed = []
        self.synced_aborted = []
        if ready:
            self._unpack_landed_reqs(
                done_recving=ready,
                finished_loads_pending_cleanup=finished_loads_pending_cleanup,
                load_block_ids=load_block_ids,
            )
        return ready, failed, aborted

    def _unpack_landed_reqs(
        self,
        *,
        done_recving: Sequence[str],
        finished_loads_pending_cleanup: set[str],
        load_block_ids: Mapping[str, list[int]],
    ) -> None:
        self.poll_unpacking()
        landed_reqs: list[
            tuple[str, list[int], list[int], list[int] | None, list[int] | None]
        ] = []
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
            draft_dst_rows = self.draft_recv_rows.get(req_id)
            draft_blocks: list[int] | None = None
            if draft_dst_rows is not None:
                draft_offset = self.draft_local_offsets.get(req_id, 0)
                draft_blocks = list(local_blocks[draft_offset:])
                if len(draft_blocks) != len(draft_dst_rows):
                    raise RuntimeError(
                        "Stage-3 draft packed unpack block mismatch for "
                        f"req_id={req_id}: draft_dst_rows={len(draft_dst_rows)}, "
                        f"draft_blocks={len(draft_blocks)}, offset={draft_offset}"
                    )
                if self.draft_block_translator is not None and draft_blocks:
                    draft_blocks = self.draft_block_translator(
                        draft_blocks, f"stage3_unpack req_id={req_id}"
                    )
            landed_reqs.append(
                (req_id, dst_rows, list(local_blocks), draft_dst_rows, draft_blocks)
            )

        if landed_reqs:
            all_rows: list[int] = []
            all_blocks: list[int] = []
            all_draft_rows: list[int] = []
            all_draft_blocks: list[int] = []
            for _, dst_rows, local_blocks, draft_dst_rows, draft_blocks in landed_reqs:
                all_rows.extend(dst_rows)
                all_blocks.extend(local_blocks)
                if draft_dst_rows is not None and draft_blocks is not None:
                    all_draft_rows.extend(draft_dst_rows)
                    all_draft_blocks.extend(draft_blocks)
            if len(set(all_blocks)) == len(all_blocks):
                unpack_blocks_chunked(
                    self.staging, all_rows, all_blocks, chunk_max=self.chunk_max
                )
            else:
                for _, dst_rows, local_blocks, _, _ in landed_reqs:
                    unpack_blocks_chunked(
                        self.staging,
                        dst_rows,
                        local_blocks,
                        chunk_max=self.chunk_max,
                    )
            if self.draft_staging is not None and all_draft_rows:
                if len(set(all_draft_blocks)) == len(all_draft_blocks):
                    unpack_blocks_chunked(
                        self.draft_staging,
                        all_draft_rows,
                        all_draft_blocks,
                        chunk_max=self.chunk_max,
                    )
                else:
                    for _, _, _, draft_dst_rows, draft_blocks in landed_reqs:
                        if draft_dst_rows is not None and draft_blocks is not None:
                            unpack_blocks_chunked(
                                self.draft_staging,
                                draft_dst_rows,
                                draft_blocks,
                                chunk_max=self.chunk_max,
                            )
            sync_pools = list(self.staging.pools)
            if self.draft_staging is not None:
                sync_pools.extend(self.draft_staging.pools)
            synchronize_tensors(sync_pools, wait=False)
            event = record_fence_event()
            self.unpacking.append(
                ([req_id for req_id, _, _, _, _ in landed_reqs], event)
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
        self._unpack_landed_reqs(
            done_recving=done_recving,
            finished_loads_pending_cleanup=finished_loads_pending_cleanup,
            load_block_ids=load_block_ids,
        )

        for req_id in failed_recving:
            if (
                req_id in self.recv_rows
                and req_id not in self.unpacked_reqs
                and req_id not in self.local_retired
            ):
                # Quarantine windowed loads on any native failure so a late
                # sibling sub-plan H2D cannot overwrite reused staging rows.
                self.local_retired[req_id] = (
                    req_id not in expired_uncertain and req_id not in self.windowed_reqs
                )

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
        logical_block_tokens: int = 0,
        on_expired: Callable[[str, Any, bool], None] | None = None,
    ) -> set[str]:
        """Allocate TP-synchronized staging rows for queued consumer loads and
        dispatch them. Must be called at a TP-wide step boundary."""
        if self._small_rows is not None:
            raise ValueError("small_lane_rows is only supported for producer sends")
        self.sync_consumer_retirements(
            tp_group=tp_group,
            tp_rank=tp_rank,
            reclaim_delay_s=reclaim_delay_s,
        )
        if not self.pending_loads:
            return set()

        decisions: (
            tuple[
                list[str],
                list[str],
                list[str],
                list[tuple[str, list[int], list[int] | None, int]],
            ]
            | None
        ) = None
        if tp_group is None or tp_rank == 0:
            now = time.time()
            aborted_list: list[str] = []
            expired_list: list[str] = []
            unschedulable_list: list[str] = []
            allocated_list: list[tuple[str, list[int], list[int] | None, int]] = []
            for req_id, _, _ in self.pending_loads:
                if req_id in aborted_req_ids:
                    aborted_list.append(req_id)
                elif (
                    deadline := self._retry_deadlines.get(req_id)
                ) is not None and now >= deadline:
                    expired_list.append(req_id)
            skip_set = set(aborted_list) | set(expired_list)
            quarantined_rows = sum(len(rows) for rows, _ in self.quarantined.values())
            usable_capacity = self.num_rows - quarantined_rows
            usable_draft_capacity = 0
            if self.draft_rows is not None:
                draft_quarantined_rows = sum(
                    len(rows) for rows, _ in self.draft_quarantined.values()
                )
                usable_draft_capacity = self.draft_num_rows - draft_quarantined_rows

            def _alloc_rows(
                need: int, wants_draft: bool, draft_need: int, req_id: str
            ) -> tuple[list[int], list[int] | None] | None:
                if (
                    wants_draft
                    and self.dst_window_blocks > 0
                    and need > self.dst_window_blocks
                ):
                    assert self.draft_rows is not None
                    pair = take_disjoint_pair(
                        self.rows, need, self.draft_rows, draft_need
                    )
                    if pair is None:
                        return None
                    dst_rows, draft_dst_rows, is_disjoint = pair
                    if not is_disjoint:
                        self._window_disjoint_fallbacks += 1
                        if (
                            self._window_disjoint_fallbacks
                            & (self._window_disjoint_fallbacks - 1)
                        ) == 0:
                            logger.warning(
                                "Stage-3 dst_window_blocks disjoint draft row "
                                "fallback #%d for req_id=%s (need=%d, draft=%d); "
                                "omitting windowing for this request",
                                self._window_disjoint_fallbacks,
                                req_id,
                                need,
                                draft_need,
                            )
                    return dst_rows, draft_dst_rows
                dst_rows = self.rows.take(need)
                if dst_rows is None:
                    return None
                draft_dst_rows: list[int] | None = None
                if wants_draft:
                    assert self.draft_rows is not None
                    draft_dst_rows = self.draft_rows.take(draft_need)
                    if draft_dst_rows is None:
                        self.rows.give(dst_rows)
                        return None
                return dst_rows, draft_dst_rows

            eligible: list[tuple[int, str, int, bool, int, int, bool]] = []
            for fifo_idx, (req_id, req_meta, _) in enumerate(self.pending_loads):
                if req_id in skip_set:
                    continue
                if self._retry_not_before.get(req_id, 0.0) > now:
                    continue
                need = len(load_block_ids[req_id])
                draft_need = 0
                draft_offset = 0
                wants_draft = (
                    self.draft_rows is not None
                    and self.draft_sliding_window is not None
                    and req_meta.has_draft
                )
                if wants_draft:
                    assert self.draft_sliding_window is not None
                    from vllm_torchtpu.offload.draft_swa import (
                        draft_swa_stage3_transfer_plan,
                    )

                    plan = draft_swa_stage3_transfer_plan(
                        num_tokens=int(req_meta.num_tokens),
                        skip_tokens=int(req_meta.skip_tokens or 0),
                        sliding_window=self.draft_sliding_window,
                        logical_block_tokens=logical_block_tokens,
                    )
                    draft_need = plan.draft_block_count
                    draft_offset = plan.draft_local_offset
                if need > usable_capacity or (
                    wants_draft and draft_need > usable_draft_capacity
                ):
                    # Even after every active load retires, this request cannot
                    # fit while quarantined rows are held; fail pre-arm so the
                    # queue cannot wedge indefinitely.
                    unschedulable_list.append(req_id)
                    continue
                eligible.append(
                    (
                        fifo_idx,
                        req_id,
                        need,
                        wants_draft,
                        draft_need,
                        draft_offset,
                        req_id in self._retried_loads,
                    )
                )

            if self.load_srpt_credit_pages <= 0 and self.load_wire_cap_pages <= 0:
                for (
                    _,
                    req_id,
                    need,
                    wants_draft,
                    draft_need,
                    draft_offset,
                    _,
                ) in eligible:
                    alloc = _alloc_rows(need, wants_draft, draft_need, req_id)
                    if alloc is None:
                        break
                    dst_rows, draft_dst_rows = alloc
                    allocated_list.append(
                        (req_id, dst_rows, draft_dst_rows, draft_offset)
                    )
            else:
                # Count only wire-active pages (excluding loads all ranks have
                # finished or retired, plus stalled transfers past wire_stale_s
                # so one stuck large load cannot freeze the cap for the entire
                # pull timeout).
                wire_stale_s = max(self.load_srpt_max_wait_s * 8.0, 4.0)
                active_wire = [
                    rid
                    for rid in self.wire_active_loads(tp_rank)
                    if (now - self._load_dispatched_at.get(rid, now)) < wire_stale_s
                ]
                wire_inflight = sum(len(self.recv_rows[rid]) for rid in active_wire)
                active_wire_reqs = len(active_wire)
                small_wire_inflight = (
                    sum(
                        len(self.recv_rows[rid])
                        for rid in active_wire
                        if len(self.recv_rows[rid]) <= self.load_small_bypass_pages
                    )
                    if self.load_small_bypass_pages > 0
                    else 0
                )

                def _is_urgent(
                    entry: tuple[int, str, int, bool, int, int, bool],
                ) -> bool:
                    return (
                        now - self._load_enqueued_at.get(entry[1], now)
                        >= self.load_srpt_max_wait_s
                    ) or (
                        self.load_srpt_credit_pages > 0
                        and not entry[6]
                        and self._load_bypass_pages.get(entry[1], 0)
                        >= self.load_srpt_credit_pages
                    )

                def _fits_floor(
                    entry: tuple[int, str, int, bool, int, int, bool],
                ) -> bool:
                    return (
                        self.load_min_inflight_reqs > 0
                        and active_wire_reqs < self.load_min_inflight_reqs
                        and (
                            self.load_floor_max_pages <= 0
                            or wire_inflight + entry[2] <= self.load_floor_max_pages
                        )
                    )

                def _fits_small_bypass(
                    entry: tuple[int, str, int, bool, int, int, bool],
                ) -> bool:
                    return (
                        self.load_small_bypass_pages > 0
                        and self.load_small_bypass_headroom_pages > 0
                        and entry[2] <= self.load_small_bypass_pages
                        and small_wire_inflight + entry[2]
                        <= self.load_small_bypass_headroom_pages
                    )

                while eligible:
                    under_cap = (
                        self.load_wire_cap_pages <= 0
                        or wire_inflight < self.load_wire_cap_pages
                    )
                    if under_cap:
                        candidates = eligible
                    else:
                        urgent_head = next((e for e in eligible if _is_urgent(e)), None)
                        if urgent_head is not None:
                            # When an urgent load is waiting above the wire cap,
                            # pause non-urgent floor/small-bypass admissions so
                            # continuous smaller traffic cannot pin wire_inflight
                            # above floor_max / wire_cap and starve it.
                            if _fits_floor(urgent_head) or _fits_small_bypass(
                                urgent_head
                            ):
                                candidates = [urgent_head]
                            else:
                                break
                        else:
                            candidates = [e for e in eligible if _fits_floor(e)]
                            if not candidates:
                                candidates = [
                                    e for e in eligible if _fits_small_bypass(e)
                                ]
                            if not candidates:
                                break
                    if self.load_srpt_credit_pages > 0:
                        urgent = next(
                            (e for e in candidates if _is_urgent(e)),
                            None,
                        )
                        is_urgent = urgent is not None
                        if is_urgent:
                            assert urgent is not None
                            chosen = urgent
                        else:
                            chosen = min(candidates, key=lambda e: (e[2], e[0]))
                    else:
                        chosen = candidates[0]
                        is_urgent = True
                    (
                        chosen_fifo,
                        req_id,
                        need,
                        wants_draft,
                        draft_need,
                        draft_offset,
                        _,
                    ) = chosen
                    alloc = _alloc_rows(need, wants_draft, draft_need, req_id)
                    if alloc is None:
                        if is_urgent or self.rows.num_free < need:
                            break
                        eligible.remove(chosen)
                        continue
                    dst_rows, draft_dst_rows = alloc
                    allocated_list.append(
                        (req_id, dst_rows, draft_dst_rows, draft_offset)
                    )
                    eligible.remove(chosen)
                    wire_inflight += need
                    active_wire_reqs += 1
                    if (
                        self.load_small_bypass_pages > 0
                        and need <= self.load_small_bypass_pages
                    ):
                        small_wire_inflight += need
                    if self.load_srpt_credit_pages > 0:
                        for other in eligible:
                            if not other[6] and other[0] < chosen_fifo:
                                other_id = other[1]
                                self._load_bypass_pages[other_id] = (
                                    self._load_bypass_pages.get(other_id, 0) + need
                                )
            decisions = (aborted_list, unschedulable_list, expired_list, allocated_list)
        if tp_group is not None:
            decisions = tp_group.broadcast_object(decisions, src=0)
        assert decisions is not None
        aborted_list, unschedulable_list, expired_list, allocated_list = decisions

        drop_set = set(aborted_list) | set(unschedulable_list) | set(expired_list)
        if drop_set:
            aborted_set = set(aborted_list)
            expired_set = set(expired_list)
            kept: deque[tuple[str, Any, bool]] = deque()
            for entry in self.pending_loads:
                req_id, req_meta, synchronous = entry
                if req_id not in drop_set:
                    kept.append(entry)
                    continue
                self.clear_retry_tracking(req_id)
                if req_id in expired_set and on_expired is not None:
                    on_expired(req_id, req_meta, synchronous)
                else:
                    on_drop(req_id, req_meta, synchronous, req_id in aborted_set)
            self.pending_loads = kept

        matched_entries: dict[str, tuple[Any, bool]] = {}
        if allocated_list:
            allocated_ids = {req_id for req_id, _, _, _ in allocated_list}
            kept_after_alloc: deque[tuple[str, Any, bool]] = deque()
            for entry in self.pending_loads:
                entry_id, req_meta, synchronous = entry
                if entry_id in allocated_ids and entry_id not in matched_entries:
                    matched_entries[entry_id] = (req_meta, synchronous)
                else:
                    kept_after_alloc.append(entry)
            self.pending_loads = kept_after_alloc

        dispatched: set[str] = set()
        for req_id, dst_rows, draft_dst_rows, draft_offset in allocated_list:
            if req_id not in matched_entries:
                raise AssertionError(f"TP packed-load queue diverged: missing {req_id}")
            req_meta, synchronous = matched_entries[req_id]
            assert req_id not in self.recv_rows, (
                f"Duplicate active packed staging allocation for req_id={req_id}"
            )
            self.clear_retry_tracking(req_id)
            self.recv_rows[req_id] = list(dst_rows)
            self._load_dispatched_at[req_id] = time.time()
            if draft_dst_rows is not None:
                self.draft_recv_rows[req_id] = list(draft_dst_rows)
                self.draft_local_offsets[req_id] = int(draft_offset)
            if (
                self.dst_window_blocks > 0
                and len(dst_rows) > self.dst_window_blocks
                and (draft_dst_rows is None or set(dst_rows).isdisjoint(draft_dst_rows))
            ):
                self.windowed_reqs.add(req_id)
            on_dispatch(req_id, req_meta, list(dst_rows), synchronous)
            dispatched.add(req_id)
        return dispatched
