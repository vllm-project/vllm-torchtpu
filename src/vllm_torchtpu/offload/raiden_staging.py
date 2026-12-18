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
"""Block-major HBM staging for multi-shape KV offload.

A multi-shape KV cache (e.g. per layer a sparse-attention K/V array, an
index-key array and the drafter's K/V) is many separate device allocations. Raiden moves
one DMA per registered array per block, so a block of ~120 small pages costs
~120 DMAs of a few KB each, and the host<->HBM copies run at ~1 GB/s per rank,
bound by the per-DMA cost.

With staging, Raiden is handed one array instead: an HBM staging buffer of
`rows` block-major rows, each holding every page of one block back to back.
Every block then moves as one DMA of the whole row. The pages move between the
KV arrays and the staging rows on device:

- store: `pack` gathers the blocks' pages into staging rows; the save fence
  covers it; then Raiden saves the rows (device ids = staging rows).
- load: Raiden loads into staging rows; once the load lands, `unpack` scatters
  the rows into the destination blocks, in the step that releases the
  request, so the request's first forward runs after it.

Rows are owned by the scheduler (`StagedTransferScheduler`) and returned only
when nothing can still touch them: a load's rows once every rank reports its
unpack retired, a store's rows once its save finished, a cancelled store's
rows once every rank reports its pack retired.

The host block becomes one contiguous row, a layout different from the
per-array one, so the offload namespace is salted when staging is on.

The row layout and the pack/unpack bodies are `kernels/raiden_staging.py`,
their compiled ops `layers/adapter/custom_ops/raiden_staging_op.py`; this
module holds the config, the HBM reserve and the scheduling, which do not
change any compiled program.
"""

from __future__ import annotations

import time
from collections import Counter, deque
from collections.abc import Callable, Mapping, Sequence, Set
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from vllm_torchtpu.kernels.raiden_staging import (
    PoolGeometry,
    StagingLayout,
    padded_row_bytes,
)
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    import torch
    from vllm.v1.kv_offload.base import OffloadKey

logger = init_logger(__name__)

# kv_connector_extra_config key: staging rows per rank (0 or absent: off).
# TODO(https://github.com/vllm-project/vllm-torchtpu/issues/4169): derive the
# rows (HBM reserve) and the part size from the HBM budget and the transfer
# geometry instead of this key, as listed in the RFC with the other #3138
# follow-ups.
STAGING_BLOCKS_KEY = "staging_blocks"

# Pair counts of the compiled pack/unpack programs: 8, 32, 128, ...
_BUCKET_MIN = 8
_BUCKET_GROWTH = 4

# Internal ids of the staged parts handed to the manager; above any base job
# id (vLLM counts those from 0).
_PART_ID_BASE = 1 << 48


def parse_extra_config_int(value: Any, *, default: int, what: str) -> int:
    """An integer `kv_connector_extra_config` value of the Raiden offload
    connector: an int, or its decimal string as an env var would carry it.
    None or a blank string reads as `default`; anything else (a bool, a
    float, "1.5", "+3", "007") raises, naming the key as `what`. Range
    checks stay with the caller. Shared by every integer key of the
    connector (`staging_blocks` here, `raiden_store.HostStoreTuning`)."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return default
    text = str(value).strip()
    if not isinstance(value, bool):
        try:
            number = int(text)
        except ValueError:
            pass
        else:
            if str(number) == text:
                return number
    raise ValueError(
        f"TPURaidenOffloadingConnector: {what} must be an integer, got {value!r}"
    )


def parse_staging_blocks(extra_config: Mapping[str, Any]) -> int:
    """`kv_connector_extra_config["staging_blocks"]`: rows, 0 when off."""
    what = f"kv_connector_extra_config.{STAGING_BLOCKS_KEY}"
    rows = parse_extra_config_int(
        extra_config.get(STAGING_BLOCKS_KEY), default=0, what=what
    )
    if rows < 0:
        raise ValueError(
            f"TPURaidenOffloadingConnector: {what} must be >= 0, got {rows}"
        )
    return rows


_CONNECTOR_NAME = "TPURaidenOffloadingConnector"


def staging_extra_config(vllm_config: Any) -> Mapping[str, Any] | None:
    """The extra config of the Raiden offload connector, top level or a child
    of a multi-connector; None without one."""
    kv_tc = vllm_config.kv_transfer_config
    if kv_tc is None:
        return None
    extra = kv_tc.kv_connector_extra_config or {}
    if kv_tc.kv_connector == _CONNECTOR_NAME:
        return extra
    for child in extra.get("connectors", None) or ():
        if isinstance(child, Mapping) and child.get("kv_connector") == _CONNECTOR_NAME:
            return child.get("kv_connector_extra_config") or {}
    return None


def staged_layer_page_bytes(
    kv_cache_specs: Mapping[str, Any], skip_draft_kv: bool
) -> dict[str, int]:
    """Per offloaded layer, its page bytes: what one staging row holds.

    `kv_cache_specs` maps layer names to leaf specs. With `skip_draft_kv`,
    the drafter's window layers (`_is_draft_window_leaf`) are left out.
    """
    return {
        name: int(spec.page_size_bytes)
        for name, spec in kv_cache_specs.items()
        if not (skip_draft_kv and _is_draft_window_leaf(spec))
    }


def _is_draft_window_leaf(spec: Any) -> bool:
    """A drafter window leaf in the KV cache config (`is_draft_kv_leaf`) or
    in the runner's spec map, where it is still a non-MLA `SlidingWindowSpec`."""
    from vllm.v1.kv_cache_interface import SlidingWindowMLASpec, SlidingWindowSpec

    from vllm_torchtpu.offload.raiden_store import is_draft_kv_leaf

    if is_draft_kv_leaf(spec):
        return True
    return (
        isinstance(spec, SlidingWindowSpec)
        and not isinstance(spec, SlidingWindowMLASpec)
        and spec.is_draft
    )


def kv_cache_config_leaves(kv_cache_config: Any) -> dict[str, Any]:
    """Layer name -> leaf spec over every KV cache group."""
    from vllm_torchtpu.offload.raiden_store import iter_kv_cache_config_leaves

    return dict(iter_kv_cache_config_leaves(kv_cache_config))


def staging_hbm_reserve_bytes(
    vllm_config: Any, kv_cache_specs: Mapping[str, Any]
) -> int:
    """HBM the staging rows take on this worker: 0 when staging is off.

    The rows are allocated after the memory profile, so the KV cache budget
    must leave them free (`TPUModelRunner.post_profile_hbm_reserves`).
    `kv_cache_specs` is the runner's per-layer spec map; the worker checks
    the rows it allocates against the same figure.
    """
    extra = staging_extra_config(vllm_config)
    if extra is None:
        return 0
    rows = parse_staging_blocks(extra)
    if not rows:
        return 0
    from vllm_torchtpu.offload.raiden_store import parse_skip_draft_kv

    pages = staged_layer_page_bytes(kv_cache_specs, parse_skip_draft_kv(extra))
    return rows * padded_row_bytes(sum(pages.values()))


def runner_staging_hbm_reserve_bytes(
    vllm_config: Any, kv_cache_spec: Mapping[str, Any]
) -> int:
    """`staging_hbm_reserve_bytes` from the runner's `get_kv_cache_spec()`
    map, whose group specs are flattened to their per-layer leaves here."""
    if staging_extra_config(vllm_config) is None:
        return 0
    from vllm_torchtpu.offload.raiden_store import iter_named_kv_leaves

    leaves: dict[str, Any] = {}
    for name, spec in kv_cache_spec.items():
        leaves.update(iter_named_kv_leaves((name,), spec))
    return staging_hbm_reserve_bytes(vllm_config, leaves)


def bucket_len(n: int) -> int:
    """Smallest compiled pair count >= n."""
    assert n > 0
    size = _BUCKET_MIN
    while size < n:
        size *= _BUCKET_GROWTH
    return size


def bucket_lengths(max_pairs: int) -> list[int]:
    """Every compiled pair count a call of up to `max_pairs` pairs can use."""
    out = [_BUCKET_MIN]
    while out[-1] < max_pairs:
        out.append(out[-1] * _BUCKET_GROWTH)
    return out


def pad_pairs(src: Sequence[int], dst: Sequence[int]) -> tuple[list[int], list[int]]:
    """Pads index pairs to a bucket by repeating the first pair.

    A repeated pair writes the same bytes to the same place again, so the
    padded copy has exactly the effect of the unpadded one (no pad target
    such as the null block is ever written).
    """
    assert len(src) == len(dst) and src, (len(src), len(dst))
    n = bucket_len(len(src))
    pad = n - len(src)
    return list(src) + [src[0]] * pad, list(dst) + [dst[0]] * pad


# -- worker side: the staging buffer ------------------------------------------


def _torch_dtype_name(dtype: torch.dtype) -> str:
    """The JAX dtype name of a torch dtype (`torch.float8_e4m3fn` ->
    `float8_e4m3fn`)."""
    return str(dtype).removeprefix("torch.")


def layout_from_tensors(
    pools: Sequence[torch.Tensor], num_blocks: int, rows: int
) -> StagingLayout:
    return StagingLayout(
        num_blocks=num_blocks,
        rows=rows,
        pools=tuple(
            PoolGeometry(
                shape=tuple(int(d) for d in pool.shape),
                dtype=_torch_dtype_name(pool.dtype),
                itemsize=pool.element_size(),
            )
            for pool in pools
        ),
    )


class StagingBuffer:
    """Worker-side staging rows and the programs that fill and drain them.

    `pools` are the KV arrays in their native shape and dtype (one per
    storage, in registration order); the programs take them as arguments,
    never a reinterpreting view, so torch_tpu hands over the buffers
    themselves.
    """

    def __init__(
        self,
        pools: Sequence[torch.Tensor],
        *,
        num_blocks: int,
        rows: int,
        device: torch.device,
        programs: Callable[[StagingLayout], tuple[Callable, Callable]] | None = None,
    ):
        import torch

        self.layout = layout_from_tensors(pools, num_blocks, rows)
        self.pools = list(pools)
        self.device = device
        self.tensor = torch.zeros(
            self.layout.staging_shape, dtype=torch.int8, device=device
        )
        if programs is None:
            # torch_tpu only: imported here, so the scheduler side never
            # loads it.
            from vllm_torchtpu.layers.adapter.custom_ops.raiden_staging_op import (
                staging_programs as programs,
            )
        self._programs = programs
        # CPU sources of the index uploads enqueued since `take_host_indices`.
        self._host_indices: list[torch.Tensor] = []

    @property
    def row_bytes(self) -> int:
        return self.layout.row_bytes

    def _indices(self, values: list[int]) -> torch.Tensor:
        import torch

        # torch_tpu reads the CPU source of a non-blocking upload
        # asynchronously without holding a reference to it, so the source
        # stays alive until the caller's fence retires (`take_host_indices`).
        host = torch.tensor(values, dtype=torch.int32)
        self._host_indices.append(host)
        return host.to(self.device, non_blocking=True)

    def take_host_indices(self) -> list[torch.Tensor]:
        """The CPU index tensors of the packs and unpacks enqueued since the
        last call. The caller keeps them alive until an event recorded after
        those programs retires."""
        taken, self._host_indices = self._host_indices, []
        return taken

    def pack(self, blocks: Sequence[int], rows: Sequence[int]) -> None:
        """Staging row `rows[i]` <- every page of block `blocks[i]`."""
        if not blocks:
            return
        assert len(set(rows)) == len(rows), "a pack writes each row once"
        import torch

        blocks_p, rows_p = pad_pairs(blocks, rows)
        run_pack, _ = self._programs(self.layout)
        with torch.no_grad():
            run_pack(
                self.tensor, self.pools, self._indices(blocks_p), self._indices(rows_p)
            )

    def unpack(self, rows: Sequence[int], blocks: Sequence[int]) -> None:
        """Every page of block `blocks[i]` <- staging row `rows[i]`."""
        if not rows:
            return
        assert len(set(blocks)) == len(blocks), "an unpack writes each block once"
        self._run_unpack(*pad_pairs(rows, blocks))

    def _run_unpack(self, rows: list[int], blocks: list[int]) -> None:
        import torch

        _, run_unpack = self._programs(self.layout)
        with torch.no_grad():
            run_unpack(
                self.pools, self.tensor, self._indices(rows), self._indices(blocks)
            )

    def precompile(self) -> None:
        """Compiles every bucket while the caches are quiescent.

        Packs block 0 into rows `0..k-1`, then unpacks those rows into block
        0: the unpack writes back the bytes the pack just read, so no cache
        content changes.
        """
        for n in bucket_lengths(self.layout.rows):
            k = min(n, self.layout.rows)
            self.pack([0] * k, list(range(k)))
            rows, blocks = pad_pairs(list(range(k)), [0] * k)
            self._run_unpack(rows, blocks)


# -- scheduler side: rows, parts, acks -----------------------------------------


class StagingRows:
    """Free list of staging rows. Any rows will do; with `host_order_dma` a
    load takes its rows in id order, so a run of consecutive host blocks can
    land in consecutive rows."""

    def __init__(self, num_rows: int):
        assert num_rows > 0
        self.num_rows = num_rows
        self._free: list[int] = list(range(num_rows - 1, -1, -1))
        self._taken: set[int] = set()

    @property
    def num_free(self) -> int:
        return len(self._free)

    def take(self, n: int) -> list[int] | None:
        assert 0 < n <= self.num_rows, (n, self.num_rows)
        if n > len(self._free):
            return None
        rows = [self._free.pop() for _ in range(n)]
        self._taken.update(rows)
        return rows

    def give(self, rows: Sequence[int]) -> None:
        for row in rows:
            assert row in self._taken, f"staging row {row} returned twice"
            self._taken.remove(row)
            self._free.append(row)


@dataclass
class _Part:
    part_id: int
    base_job_id: int
    is_store: bool
    keys: list[OffloadKey]
    device_block_ids: list[int]
    rows: list[int] | None = None
    # Loads: the host block of each sub-hash of `keys` (expanded, in order),
    # as `RaidenLoadStoreSpec.host_block_ids`; None if unknown.
    host_block_ids: list[int] | None = None
    # Loads: time.monotonic() at launch (for the load rate in the stats).
    launched_at: float = 0.0
    # store: queued -> fencing -> launched; cancelled while fencing.
    # load: queued -> launched -> unpacking.
    state: str = "queued"
    acks: int = 0
    # Stores: `StagedTransferScheduler.steps` when the part was queued.
    queued_step: int = 0
    # Store packed before the step's forward (late store of blocks this step
    # reallocates): its rows already hold the data, so a flush never cancels it.
    urgent: bool = False


@dataclass
class _BaseJob:
    job_id: int
    is_store: bool
    req_id: str | None = None
    # Parts not resolved yet (queued, fencing, launched).
    outstanding: set[int] = field(default_factory=set)
    failed: bool = False


@dataclass
class StagedStepOutput:
    """What one scheduler step ships to the workers and echoes to vLLM."""

    # part id -> (device blocks, rows) to pack before the part's save fence.
    packs: dict[int, tuple[list[int], list[int]]] = field(default_factory=dict)
    # part id -> (device blocks, rows) to pack before this step's forward
    # (worker start_load_kv); fenced like `packs`.
    urgent_packs: dict[int, tuple[list[int], list[int]]] = field(default_factory=dict)
    # part id -> (rows, device blocks) to unpack; acked as `unpacked_jobs`.
    unpacks: dict[int, tuple[list[int], list[int]]] = field(default_factory=dict)
    finished_store_job_ids: list[int] = field(default_factory=list)
    finished_load_jobs: dict[int, str] = field(default_factory=dict)
    failed_load_req_ids: set[str] = field(default_factory=set)


class StagedTransferScheduler:
    """Scheduler-side owner of the staging rows.

    Splits vLLM's store and load jobs into parts of at most `max_part_rows`
    blocks, gives each part rows, drives the manager with the part's rows as
    the device block ids, and turns part completions back into base-job
    completions once all of a job's parts resolved.

    `manager` is the `RaidenOffloadingManager` (only `submit_load_job`,
    `submit_store_job`, `poll_finished_jobs`, `on_store_job_cancelled` and
    `abandon_load` are used).
    """

    def __init__(
        self,
        manager: Any,
        num_rows: int,
        num_workers: int,
        *,
        row_bytes: int = 0,
        log_interval_s: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
        host_order: bool = False,
        rescue_split: bool = False,
    ):
        self._manager = manager
        # `host_order_dma`: a load with host blocks takes its rows in
        # host-block order (`add_load_job`).
        self.host_order = host_order
        # Bytes of one row on one rank (stats only; 0 leaves bytes out).
        self.row_bytes = row_bytes
        self._log_interval_s = log_interval_s
        self._clock = clock
        self._last_log = clock()
        # Per interval, reset by `maybe_log`.
        self.stats: Counter[str] = Counter()
        self.rows = StagingRows(num_rows)
        self._num_workers = num_workers
        # Half the rows at most, so a load can always start while stores hold
        # the rest.
        self.max_part_rows = max(1, num_rows // 2)
        # `staged_rescue_split`: a flush rescue packs only the reallocated
        # blocks of a queued part (the rest stays queued), and with fewer free
        # rows than that packs what fits and cancels only the rest.
        self.rescue_split = rescue_split
        self._next_part_id = _PART_ID_BASE
        # Calls of `step` so far (tells a part that waited for rows from one
        # queued this step).
        self.steps = 0
        self._parts: dict[int, _Part] = {}
        self._jobs: dict[int, _BaseJob] = {}
        self._load_queue: deque[int] = deque()
        self._store_queue: deque[int] = deque()

    # -- intake ------------------------------------------------------------

    def _split(
        self,
        job_id: int,
        is_store: bool,
        keys: list[OffloadKey],
        device_block_ids: list[int],
        host_block_ids: list[int] | None = None,
    ) -> list[_Part]:
        assert len(keys) == len(device_block_ids), (len(keys), len(device_block_ids))
        # Sub-hashes per key (`host_block_ids` has one host block for each).
        per_key = len(host_block_ids) // len(keys) if host_block_ids else 0
        parts = []
        for start in range(0, len(keys), self.max_part_rows):
            end = start + self.max_part_rows
            part = _Part(
                part_id=self._next_part_id,
                base_job_id=job_id,
                is_store=is_store,
                keys=keys[start:end],
                device_block_ids=device_block_ids[start:end],
                host_block_ids=(
                    host_block_ids[start * per_key : end * per_key]
                    if host_block_ids
                    else None
                ),
            )
            self._next_part_id += 1
            self._parts[part.part_id] = part
            parts.append(part)
        return parts

    def add_store_job(
        self, job_id: int, keys: list[OffloadKey], device_block_ids: list[int]
    ) -> None:
        job = _BaseJob(job_id=job_id, is_store=True)
        self._jobs[job_id] = job
        for part in self._split(job_id, True, keys, device_block_ids):
            part.queued_step = self.steps
            job.outstanding.add(part.part_id)
            self._store_queue.append(part.part_id)

    def add_urgent_store_job(
        self,
        job_id: int,
        keys: list[OffloadKey],
        device_block_ids: list[int],
        out: StagedStepOutput,
    ) -> bool:
        """A store whose source blocks are reallocated this step: its parts
        take rows now, ahead of queued loads and stores, and pack before the
        step's forward overwrites the blocks (`out.urgent_packs`). False, with
        nothing queued, when the rows do not fit: the caller cancels it."""
        parts = self._split(job_id, True, keys, device_block_ids)
        need = sum(len(p.keys) for p in parts)
        if need > self.rows.num_free:
            for part in parts:
                del self._parts[part.part_id]
            self.stats["store_urgent_no_rows"] += 1
            return False
        job = _BaseJob(job_id=job_id, is_store=True)
        self._jobs[job_id] = job
        for part in parts:
            rows = self.rows.take(len(part.keys))
            assert rows is not None
            part.rows = rows
            part.state = "fencing"
            part.urgent = True
            job.outstanding.add(part.part_id)
            out.urgent_packs[part.part_id] = (list(part.device_block_ids), list(rows))
        self.stats["store_urgent_parts"] += len(parts)
        return True

    def add_load_job(
        self,
        job_id: int,
        keys: list[OffloadKey],
        device_block_ids: list[int],
        req_id: str,
        pinned: bool = True,
        host_block_ids: list[int] | None = None,
    ) -> None:
        """`host_block_ids`: the host block of each sub-hash of `keys`, as
        `RaidenLoadStoreSpec.host_block_ids`; each part hands its slice to
        `submit_load_job`. With `host_order`, the job's keys are split into
        parts in host-block order and each part takes its rows in id order,
        so the manager's `_dma_order` copies a run of consecutive host blocks
        into consecutive rows as one copy. Which key lands in which row is
        free: the unpack moves each row to its key's device block."""
        job = _BaseJob(job_id=job_id, is_store=False, req_id=req_id)
        self._jobs[job_id] = job
        if not pinned:
            # prepare_load holds nothing: one part, failed by the manager
            # without touching the store.
            part = _Part(
                part_id=self._next_part_id,
                base_job_id=job_id,
                is_store=False,
                keys=keys,
                device_block_ids=device_block_ids,
                state="launched",
            )
            self._next_part_id += 1
            self._parts[part.part_id] = part
            job.outstanding.add(part.part_id)
            self._manager.submit_load_job(
                part.part_id, keys, device_block_ids, req_id, pinned=False
            )
            return
        if self.host_order and host_block_ids and len(keys) > 1:
            assert len(host_block_ids) % len(keys) == 0, (
                len(host_block_ids),
                len(keys),
            )
            per_key = len(host_block_ids) // len(keys)
            order = sorted(range(len(keys)), key=lambda i: host_block_ids[i * per_key])
            keys = [keys[i] for i in order]
            device_block_ids = [device_block_ids[i] for i in order]
            host_block_ids = [
                host
                for i in order
                for host in host_block_ids[i * per_key : (i + 1) * per_key]
            ]
        for part in self._split(job_id, False, keys, device_block_ids, host_block_ids):
            job.outstanding.add(part.part_id)
            self._load_queue.append(part.part_id)

    # -- flush ---------------------------------------------------------------

    def flush(
        self,
        job_ids: set[int],
        out: StagedStepOutput,
        reallocated: set[int] | None = None,
        preempted: Set[int] = frozenset(),
        copied: Set[int] = frozenset(),
    ) -> None:
        """Source blocks of these store jobs are about to be reused.

        A part not yet packed is dropped. Only a part queued in an earlier
        step counts in `store_dropped_queued_parts`: it waited for rows, so a
        steady count means `staging_blocks` is too small. A part of a job
        created and flushed in the same step never waited, and more rows
        would not have saved it. A packed part (its pack was shipped in an
        earlier step) is cancelled too; its rows come back once every rank
        reports the pack retired. A launched part keeps going: its save reads
        the staging rows, not the reused blocks, so nothing waits.

        `reallocated` (`staged_rescue`: the block ids this step writes, local
        prefix hits left out) narrows this to the parts that lose data:
        - a queued part none of whose blocks is reallocated stays queued (a
          flush names whole jobs, and one job holds every chunk a holder
          stores this step, many parts deep; a prefix hit keeps contents);
        - a queued part with a reallocated block takes free rows now and packs
          before this step's forward (`out.urgent_packs`, as a late store);
          only without free rows is it cancelled;
        - a packed part is kept: its pack was enqueued in an earlier step,
          before this step's forward, so its rows already hold the data.

        `preempted` (with `reallocated`): jobs of requests preempted this
        step. Their queued parts are cancelled whatever this step's
        reallocated blocks: vLLM drops the request's transfer state and frees
        its blocks, so any later step can hand them to another request, and a pack then
        would store that request's KV under these keys. Their packed parts
        are kept as above.

        `copied` (with `reallocated`): blocks this step's
        `kv_cache_block_copies` write. The runner applies the copies before
        the workers' start_load_kv packs the urgent parts, so such a block no
        longer holds the keyed contents when a pack could read it: a queued
        part holding one is cancelled (with `rescue_split`, only those
        blocks), never packed or kept.
        """
        for job_id in job_ids:
            job = self._jobs.get(job_id)
            if job is None or not job.is_store:
                continue
            for part_id in list(job.outstanding):
                part = self._parts[part_id]
                if part.urgent:
                    continue
                if reallocated is not None and self._rescue(
                    part,
                    reallocated,
                    out,
                    preempted=job_id in preempted,
                    copied=copied,
                ):
                    continue
                if part.state == "queued":
                    self._store_queue.remove(part_id)
                    del self._parts[part_id]
                    if part.queued_step < self.steps:
                        self.stats["store_dropped_queued_parts"] += 1
                    if reallocated is not None:
                        self.stats["store_cancelled_queued_parts"] += 1
                        self.stats["store_cancelled_queued_blocks"] += len(part.keys)
                elif part.state == "fencing":
                    part.state = "cancelled"
                    self.stats["store_cancelled_parts"] += 1
                else:
                    continue
                self._manager.on_store_job_cancelled(part.keys)
                job.outstanding.discard(part_id)
            self._maybe_finish(job, out)

    def _rescue(
        self,
        part: _Part,
        reallocated: set[int],
        out: StagedStepOutput,
        *,
        preempted: bool = False,
        copied: Set[int] = frozenset(),
    ) -> bool:
        """`staged_rescue`: True if `part` survives this flush."""
        if part.state == "fencing":
            self.stats["store_rescued_packed_parts"] += 1
            return True
        if part.state != "queued" or preempted:
            return False
        overwritten = not copied.isdisjoint(part.device_block_ids)
        if overwritten and not self.rescue_split:
            return False
        if not overwritten and reallocated.isdisjoint(part.device_block_ids):
            self.stats["store_kept_queued_parts"] += 1
            return True
        if self.rescue_split:
            self._rescue_split(part, reallocated, out, copied)
            return True
        rows = self.rows.take(len(part.keys))
        if rows is None:
            return False
        self._store_queue.remove(part.part_id)
        part.rows = rows
        part.state = "fencing"
        part.urgent = True
        out.urgent_packs[part.part_id] = (list(part.device_block_ids), list(rows))
        self.stats["store_rescued_urgent_parts"] += 1
        self.stats["store_rescued_urgent_blocks"] += len(part.keys)
        return True

    def _rescue_split(
        self,
        part: _Part,
        reallocated: set[int],
        out: StagedStepOutput,
        copied: Set[int] = frozenset(),
    ) -> None:
        """`staged_rescue_split`: rescue a queued part block by block.

        Only the part's reallocated blocks lose data this step. They move to a
        new urgent part that takes free rows now and packs before the forward;
        the part's other blocks stay queued. A part of up to `max_part_rows`
        blocks usually has only a few blocks at the free-queue head, so this
        needs far fewer rows than packing the whole part. With fewer free rows
        than reallocated blocks, the first ones that fit are packed and only
        the rest are cancelled (not the whole part). Blocks in `copied` are
        overwritten before an urgent pack reads them: they are cancelled."""
        job = self._jobs[part.base_job_id]
        hit = [
            i
            for i, b in enumerate(part.device_block_ids)
            if b in reallocated or b in copied
        ]
        packable = [i for i in hit if part.device_block_ids[i] not in copied]
        n = min(len(packable), self.rows.num_free)
        take = packable[:n]
        lost = [i for i in hit if i not in take]
        if take:
            rows = self.rows.take(n)
            assert rows is not None
            urgent = _Part(
                part_id=self._next_part_id,
                base_job_id=part.base_job_id,
                is_store=True,
                keys=[part.keys[i] for i in take],
                device_block_ids=[part.device_block_ids[i] for i in take],
                rows=rows,
                state="fencing",
                urgent=True,
            )
            self._next_part_id += 1
            self._parts[urgent.part_id] = urgent
            job.outstanding.add(urgent.part_id)
            out.urgent_packs[urgent.part_id] = (
                list(urgent.device_block_ids),
                list(rows),
            )
            self.stats["store_rescued_urgent_parts"] += 1
            self.stats["store_rescued_urgent_blocks"] += n
        if lost:
            self._manager.on_store_job_cancelled([part.keys[i] for i in lost])
            self.stats["store_cancelled_queued_parts"] += 1
            self.stats["store_cancelled_queued_blocks"] += len(lost)
        moved = set(hit)
        if len(moved) < len(part.keys):
            self.stats["store_split_queued_parts"] += 1
        part.keys = [k for i, k in enumerate(part.keys) if i not in moved]
        part.device_block_ids = [
            b for i, b in enumerate(part.device_block_ids) if i not in moved
        ]
        if not part.keys:
            self._store_queue.remove(part.part_id)
            del self._parts[part.part_id]
            job.outstanding.discard(part.part_id)

    # -- per step ------------------------------------------------------------

    def step(self, out: StagedStepOutput) -> None:
        """Launch what fits, then collect what finished."""
        self._pump(out)
        for finished in self._manager.poll_finished_jobs():
            self._on_part_finished(finished, out)
        # Rows freed by failures above may let more start this step.
        self._pump(out)
        self.steps += 1
        self.maybe_log()

    def maybe_log(self) -> bool:
        """One INFO line per `log_interval_s` with transfers in it.

        The load rate is per rank, from launch to the step that saw it land,
        so it is a lower bound on the DMA rate (step-granular)."""
        now = self._clock()
        if now - self._last_log < self._log_interval_s:
            return False
        c = self.stats
        elapsed = now - self._last_log
        self._last_log = now
        if not (
            c["load_parts"]
            or c["store_parts"]
            or c["store_cancelled_parts"]
            or c["store_dropped_queued_parts"]
        ):
            return False
        mib = self.row_bytes / (1 << 20)
        rate = (
            c["load_landed_blocks"] * self.row_bytes / c["load_seconds"] / 1e9
            if c["load_seconds"] > 0 and self.row_bytes
            else 0.0
        )
        logger.info(
            "Raiden staged offload (%.0f s): loads %d parts, %d blocks "
            "(%.1f MiB/rank), %d failed parts, load %.2f GB/s/rank "
            "launch-to-landed; stores %d parts, %d blocks (%.1f MiB/rank), "
            "%d cancelled parts, %d queued parts dropped; %d/%d staging rows "
            "free",
            elapsed,
            c["load_parts"],
            c["load_blocks"],
            c["load_blocks"] * mib,
            c["load_failed_parts"],
            rate,
            c["store_parts"],
            c["store_blocks"],
            c["store_blocks"] * mib,
            c["store_cancelled_parts"],
            c["store_dropped_queued_parts"],
            self.rows.num_free,
            self.rows.num_rows,
        )
        if any(
            k.startswith(
                (
                    "store_urgent",
                    "store_rescued",
                    "store_kept",
                    "store_cancelled_queued",
                )
            )
            for k in c
        ):
            logger.info(
                "Raiden staged store flushes (%.0f s): urgent %d parts, "
                "urgent without rows %d jobs; rescue: %d queued parts kept "
                "(no reallocated block), %d parts (%d blocks) packed before the "
                "forward, %d packed parts kept, %d queued parts (%d blocks) "
                "cancelled (no rows), %d queued parts split",
                elapsed,
                c["store_urgent_parts"],
                c["store_urgent_no_rows"],
                c["store_kept_queued_parts"],
                c["store_rescued_urgent_parts"],
                c["store_rescued_urgent_blocks"],
                c["store_rescued_packed_parts"],
                c["store_cancelled_queued_parts"],
                c["store_cancelled_queued_blocks"],
                c["store_split_queued_parts"],
            )
        c.clear()
        return True

    def _pump(self, out: StagedStepOutput) -> None:
        while self._load_queue:
            part = self._parts[self._load_queue[0]]
            rows = self.rows.take(len(part.keys))
            if rows is None:
                # Loads first: stores wait until the head load fits.
                return
            self._load_queue.popleft()
            if self.host_order and part.host_block_ids:
                rows.sort()
            part.rows = rows
            part.state = "launched"
            part.launched_at = self._clock()
            self.stats["load_parts"] += 1
            self.stats["load_blocks"] += len(part.keys)
            job = self._jobs[part.base_job_id]
            self._manager.submit_load_job(
                part.part_id,
                part.keys,
                rows,
                job.req_id,
                host_block_ids=part.host_block_ids,
            )
        while self._store_queue:
            part = self._parts[self._store_queue[0]]
            rows = self.rows.take(len(part.keys))
            if rows is None:
                return
            self._store_queue.popleft()
            part.rows = rows
            part.state = "fencing"
            out.packs[part.part_id] = (list(part.device_block_ids), list(rows))

    def _on_part_finished(self, finished: Any, out: StagedStepOutput) -> None:
        part = self._parts.get(finished.job_id)
        assert part is not None, f"manager finished unknown job {finished.job_id}"
        job = self._jobs[part.base_job_id]
        job.outstanding.discard(part.part_id)
        if part.is_store:
            # The save no longer reads the rows, success or not.
            self._release(part)
        elif finished.success and not job.failed:
            self.stats["load_landed_blocks"] += len(part.keys)
            # Counter values are typed int; this one sums seconds.
            # pyrefly: ignore[unsupported-operation]
            self.stats["load_seconds"] += self._clock() - part.launched_at
            part.state = "unpacking"
            assert part.rows is not None
            out.unpacks[part.part_id] = (list(part.rows), list(part.device_block_ids))
        else:
            # Nothing reads a failed part's rows; every transfer into them
            # resolved before the manager reported it.
            self._release(part)
            if not finished.success:
                self.stats["load_failed_parts"] += 1
                job.failed = True
                self._abandon_queued(job)
        self._maybe_finish(job, out)

    def _abandon_queued(self, job: _BaseJob) -> None:
        """A failed load's parts that never launched: give back their pins."""
        for part_id in list(job.outstanding):
            part = self._parts[part_id]
            if part.state != "queued":
                continue
            self._load_queue.remove(part_id)
            job.outstanding.discard(part_id)
            del self._parts[part_id]
            self._manager.abandon_load(part.keys)

    def _maybe_finish(self, job: _BaseJob, out: StagedStepOutput) -> None:
        if job.outstanding:
            return
        del self._jobs[job.job_id]
        if job.is_store:
            out.finished_store_job_ids.append(job.job_id)
        else:
            assert job.req_id is not None
            out.finished_load_jobs[job.job_id] = job.req_id
            if job.failed:
                out.failed_load_req_ids.add(job.req_id)

    def _release(self, part: _Part) -> None:
        if part.rows is not None:
            self.rows.give(part.rows)
            part.rows = None
        self._parts.pop(part.part_id, None)

    # -- worker acks ---------------------------------------------------------

    def on_fenced(self, fenced: Mapping[int, int]) -> None:
        """Pack fences retired on `count` more ranks; launch the saves of the
        parts every rank has packed."""
        for part_id, count in fenced.items():
            part = self._parts.get(part_id)
            if part is None or part.state not in ("fencing", "cancelled"):
                continue
            part.acks += count
            assert part.acks <= self._num_workers
            if part.acks < self._num_workers:
                continue
            if part.state == "cancelled":
                self._release(part)
                continue
            part.state = "launched"
            part.acks = 0
            self.stats["store_parts"] += 1
            self.stats["store_blocks"] += len(part.keys)
            assert part.rows is not None
            self._manager.submit_store_job(part.part_id, part.keys, list(part.rows))

    def on_unpacked(self, unpacked: Mapping[int, int]) -> None:
        """Unpacks retired on `count` more ranks; free fully retired rows."""
        for part_id, count in unpacked.items():
            part = self._parts.get(part_id)
            if part is None or part.state != "unpacking":
                continue
            part.acks += count
            assert part.acks <= self._num_workers
            if part.acks == self._num_workers:
                self._release(part)

    def has_pending_work(self) -> bool:
        return bool(self._parts or self._jobs)
