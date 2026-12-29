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
"""

from __future__ import annotations

import collections
import functools
import hashlib
import math
import os
import time
from collections import Counter, deque
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import jax

from vllm_torchtpu.kernels.staging_dma import (
    DMA_HALF as _DMA_HALF,
    DMA_LANES as _DMA_LANES,
    DMA_QUARTER as _DMA_QUARTER,
    DMA_UNIT_BYTES as _DMA_UNIT_BYTES,
    DmaCopy,
    dma_page_form as _dma_page_form,
    make_dma_programs,
    plan_dma_copies,
)
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    import torch
    from vllm.v1.kv_offload.base import OffloadKey

logger = init_logger(__name__)

# kv_connector_extra_config key: staging rows per rank (0 or absent: off).
STAGING_BLOCKS_KEY = "staging_blocks"
# kv_connector_extra_config key: seconds between detailed load-rate lines
# (wall and busy GB/s, part latency / queue wait / unpack percentiles); 0 or
# absent: off, and the transfer stats stay at the default 60 s line.
LOAD_STATS_INTERVAL_KEY = "load_stats_interval_s"
# kv_connector_extra_config key: staging rows only loads may use (stores never
# take them; loads also use the shared rest). 0 or absent: off, one shared pool.
LOAD_ROWS_KEY = "load_rows"
# kv_connector_extra_config key: staging rows loads must leave free, so a
# store (normal, urgent or flush rescue pack) still finds rows while loads
# queue. 0 or absent: off (loads may take every row, as before).
STORE_RESERVE_ROWS_KEY = "staging_store_reserve_rows"
# kv_connector_extra_config key (needs load_rows): rows of the load
# reservation a store that loses data this step (urgent write-back or flush
# rescue pack) may borrow when the stores' share is full. The pack runs before
# the step's forward and its rows come back once the save lands, so a load
# waits at most that long. 0 or absent: off (such a store is cancelled).
URGENT_BORROW_LOAD_ROWS_KEY = "staging_urgent_borrow_load_rows"
# kv_connector_extra_config key: refill load rows as soon as rows come back
# and unpack landed loads before the step's forward (`StagedTransferScheduler`
# `eager_load_refill`). false or absent: off.
EAGER_LOAD_REFILL_KEY = "eager_load_refill"
# kv_connector_extra_config key (needs eager_load_refill): a worker acks a
# landed load's unpack in the same step's output when that step runs a
# forward, instead of after its event retires on a later step, so the rows
# come back one step earlier (the ordering argument is in
# `TPURaidenOffloadingConnector._run_staging`). false or absent: off.
SAME_STEP_ACK_KEY = "staging_same_step_ack"
# kv_connector_extra_config key: landed loads' unpacks reach the workers, and
# their acks the scheduler, through a shared-memory ring on the host
# (`staging_channel.StagingSideChannel`) instead of the step metadata and the
# aggregated step output. false or absent: off.
SIDE_CHANNEL_KEY = "staging_side_channel"
# kv_connector_extra_config key (also the MiniMax M3 model_plan knob of the
# same name, through `pp_validation.staging_sched_finish`): the scheduler
# reports a finished host load to vLLM itself, at the first step output after
# the step whose metadata shipped the load's last unpack (with the side
# channel: once every rank acked every unpack), instead of waiting for the
# workers to echo it back with that step's output; the late echo is dropped
# (`TPURaidenOffloadingScheduler._sf_report`, ordering argument there).
# Failed loads keep the echo. false or absent: off.
SCHED_FINISH_KEY = "staging_sched_finish"
# kv_connector_extra_config key (needs staging_side_channel): a landed load's
# side-channel record also carries `early_gate`, one past the latest step
# that used any of its destination blocks (scheduled a request holding one, or packed
# one for a store), and a rank may unpack it from that step on instead of
# from the step that allocated the blocks (`staging_channel` module doc).
# The last pipeline stages, which lag the scheduler by several steps, then
# return the rows (and let the request run) that many steps sooner. false or
# absent: off (`early_gate == gate`, byte-identical records' behavior).
GATE_LAST_USE_KEY = "staging_gate_last_use"

# A staging row is `(row_bytes // STAGING_LANES, STAGING_LANES)` int8. Rows
# are padded to a whole number of (32, 128) int8 tiles, so the row is exactly
# its physical bytes and dim 0 is the outermost physical dimension, as Raiden
# requires for block offsetting.
STAGING_LANES = 128
STAGING_ROW_ALIGN_BYTES = 32 * STAGING_LANES

# Pair counts of the compiled pack/unpack programs: 8, 32, 128, ...
_BUCKET_MIN = 8
_BUCKET_GROWTH = 4

# Cap per-call pack/unpack pair counts so precompile builds bounded buckets
# (at most [8, 32, 128]) and the gathered/concatenated int8 intermediate stays
# bounded in unreserved HBM and strictly within int32 byte/element limits.
STAGING_MAX_CHUNK_PAIRS = 128
STAGING_MAX_INTERMEDIATE_BYTES = 1 << 30
_INT32_MAX_BYTES = (1 << 31) - 1

# Internal ids of the staged parts handed to the manager; above any base job
# id (vLLM counts those from 0).
_PART_ID_BASE = 1 << 48


def parse_staging_blocks(extra_config: Mapping[str, Any]) -> int:
    """`kv_connector_extra_config["staging_blocks"]`: rows, 0 when off."""
    value = extra_config.get(STAGING_BLOCKS_KEY)
    if value is None or value == "":
        return 0
    if isinstance(value, bool):
        raise ValueError(f"{STAGING_BLOCKS_KEY} must be an integer, got {value!r}")
    try:
        rows = int(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"{STAGING_BLOCKS_KEY} must be an integer, got {value!r}"
        ) from None
    if rows < 0 or str(rows) != str(value).strip():
        raise ValueError(
            f"{STAGING_BLOCKS_KEY} must be a non-negative integer, got {value!r}"
        )
    return rows


def parse_load_stats_interval(extra_config: Mapping[str, Any]) -> float:
    """`kv_connector_extra_config["load_stats_interval_s"]`: seconds, 0 when off."""
    value = extra_config.get(LOAD_STATS_INTERVAL_KEY)
    if value is None or value == "":
        return 0.0
    if isinstance(value, bool):
        raise ValueError(f"{LOAD_STATS_INTERVAL_KEY} must be a number, got {value!r}")
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"{LOAD_STATS_INTERVAL_KEY} must be a number, got {value!r}"
        ) from None
    if not seconds >= 0 or seconds == float("inf"):
        raise ValueError(
            f"{LOAD_STATS_INTERVAL_KEY} must be a finite number >= 0, got {value!r}"
        )
    return seconds


def parse_load_rows(extra_config: Mapping[str, Any]) -> int:
    """`kv_connector_extra_config["load_rows"]`: rows reserved for loads, 0
    when off. Checked against the row count by `validate_load_rows`."""
    value = extra_config.get(LOAD_ROWS_KEY)
    if value is None or value == "":
        return 0
    if isinstance(value, bool):
        raise ValueError(f"{LOAD_ROWS_KEY} must be an integer, got {value!r}")
    try:
        rows = int(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{LOAD_ROWS_KEY} must be an integer, got {value!r}") from None
    if rows < 0 or str(rows) != str(value).strip():
        raise ValueError(
            f"{LOAD_ROWS_KEY} must be a non-negative integer, got {value!r}"
        )
    return rows


def validate_load_rows(load_rows: int, staging_blocks: int) -> None:
    """The reservation needs staging, and must leave stores at least one row
    (parts are then capped so a load part fits the reservation and a store
    part fits the rest)."""
    if not load_rows:
        return
    if not staging_blocks:
        raise ValueError(f"{LOAD_ROWS_KEY}={load_rows} needs {STAGING_BLOCKS_KEY} > 0")
    if load_rows >= staging_blocks:
        raise ValueError(
            f"{LOAD_ROWS_KEY}={load_rows} must be below {STAGING_BLOCKS_KEY}="
            f"{staging_blocks}: stores need at least one row"
        )


def parse_store_reserve_rows(extra_config: Mapping[str, Any]) -> int:
    """`kv_connector_extra_config["staging_store_reserve_rows"]`: rows loads
    leave free for stores, 0 when off. Checked against the row count by
    `validate_store_reserve_rows`."""
    value = extra_config.get(STORE_RESERVE_ROWS_KEY)
    if value is None or value == "":
        return 0
    if isinstance(value, bool):
        raise ValueError(f"{STORE_RESERVE_ROWS_KEY} must be an integer, got {value!r}")
    try:
        rows = int(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(
            f"{STORE_RESERVE_ROWS_KEY} must be an integer, got {value!r}"
        ) from None
    if rows < 0 or str(rows) != str(value).strip():
        raise ValueError(
            f"{STORE_RESERVE_ROWS_KEY} must be a non-negative integer, got {value!r}"
        )
    return rows


def parse_urgent_borrow_load_rows(extra_config: Mapping[str, Any]) -> int:
    """`kv_connector_extra_config["staging_urgent_borrow_load_rows"]`: load
    reservation rows urgent stores may borrow, 0 when off."""
    key = URGENT_BORROW_LOAD_ROWS_KEY
    value = extra_config.get(key)
    if value is None or value == "":
        return 0
    if isinstance(value, bool):
        raise ValueError(f"{key} must be an integer, got {value!r}")
    try:
        rows = int(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{key} must be an integer, got {value!r}") from None
    if rows < 0 or str(rows) != str(value).strip():
        raise ValueError(f"{key} must be a non-negative integer, got {value!r}")
    return rows


def validate_urgent_borrow_load_rows(borrow_rows: int, load_rows: int) -> None:
    """Borrowing needs a load reservation and cannot exceed it."""
    if not borrow_rows:
        return
    if not load_rows:
        raise ValueError(
            f"{URGENT_BORROW_LOAD_ROWS_KEY}={borrow_rows} needs {LOAD_ROWS_KEY} > 0"
        )
    if borrow_rows > load_rows:
        raise ValueError(
            f"{URGENT_BORROW_LOAD_ROWS_KEY}={borrow_rows} must be at most "
            f"{LOAD_ROWS_KEY}={load_rows}"
        )


def validate_store_reserve_rows(reserve_rows: int, staging_blocks: int) -> None:
    """The reserve needs staging and must leave loads at least one row (load
    parts are then capped to `staging_blocks - reserve_rows` rows, so a load
    part always fits an otherwise idle pool)."""
    if not reserve_rows:
        return
    if not staging_blocks:
        raise ValueError(
            f"{STORE_RESERVE_ROWS_KEY}={reserve_rows} needs {STAGING_BLOCKS_KEY} > 0"
        )
    if reserve_rows >= staging_blocks:
        raise ValueError(
            f"{STORE_RESERVE_ROWS_KEY}={reserve_rows} must be below "
            f"{STAGING_BLOCKS_KEY}={staging_blocks}: loads need at least one row"
        )


def _parse_bool_key(extra_config: Mapping[str, Any], key: str) -> bool:
    value = extra_config.get(key)
    if value is None or value == "":
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str) and value.strip().lower() in ("true", "false", "1", "0"):
        return value.strip().lower() in ("true", "1")
    raise ValueError(f"{key} must be true or false, got {value!r}")


def parse_eager_load_refill(extra_config: Mapping[str, Any]) -> bool:
    """`kv_connector_extra_config["eager_load_refill"]`: true/false (also
    1/0 and the strings "true"/"false"/"1"/"0"); false when absent."""
    return _parse_bool_key(extra_config, EAGER_LOAD_REFILL_KEY)


def parse_same_step_ack(extra_config: Mapping[str, Any]) -> bool:
    """`kv_connector_extra_config["staging_same_step_ack"]`: true/false, as
    `parse_eager_load_refill`; false when absent."""
    return _parse_bool_key(extra_config, SAME_STEP_ACK_KEY)


def parse_side_channel(extra_config: Mapping[str, Any]) -> bool:
    """`kv_connector_extra_config["staging_side_channel"]`: true/false, as
    `parse_eager_load_refill`; false when absent."""
    return _parse_bool_key(extra_config, SIDE_CHANNEL_KEY)


def parse_sched_finish(extra_config: Mapping[str, Any]) -> bool:
    """`kv_connector_extra_config["staging_sched_finish"]`: true/false, as
    `parse_eager_load_refill`; false when absent."""
    return _parse_bool_key(extra_config, SCHED_FINISH_KEY)


def parse_gate_last_use(extra_config: Mapping[str, Any]) -> bool:
    """`kv_connector_extra_config["staging_gate_last_use"]`: true/false, as
    `parse_eager_load_refill`; false when absent."""
    return _parse_bool_key(extra_config, GATE_LAST_USE_KEY)


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def padded_row_bytes(payload_bytes: int) -> int:
    """A staging row holding `payload_bytes` of pages, tile-padded."""
    return -(-payload_bytes // STAGING_ROW_ALIGN_BYTES) * STAGING_ROW_ALIGN_BYTES


_CONNECTOR_NAME = "TPURaidenOffloadingConnector"


def staging_extra_config(vllm_config: Any) -> Mapping[str, Any] | None:
    """The extra config of the Raiden offload connector, top level or a child
    of a multi-connector; None without one."""
    kv_tc = getattr(vllm_config, "kv_transfer_config", None)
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

    `kv_cache_specs` maps layer names to leaf specs. The drafter's layers
    (non-MLA attention with a sliding window next to MLA caches, see
    `raiden_store.draft_kv_layer_names`) are left out with `skip_draft_kv`.
    """
    from vllm.v1.kv_cache_interface import AttentionSpec, MLAAttentionSpec

    has_mla = any(isinstance(s, MLAAttentionSpec) for s in kv_cache_specs.values())
    out: dict[str, int] = {}
    for name, spec in kv_cache_specs.items():
        if (
            skip_draft_kv
            and has_mla
            and isinstance(spec, AttentionSpec)
            and not isinstance(spec, MLAAttentionSpec)
            and getattr(spec, "sliding_window", None) is not None
        ):
            continue
        out[name] = int(spec.page_size_bytes)
    return out


def kv_cache_config_leaves(kv_cache_config: Any) -> dict[str, Any]:
    """Layer name -> leaf spec over every KV cache group."""
    leaves: dict[str, Any] = {}
    for group in kv_cache_config.kv_cache_groups:
        nested = getattr(group.kv_cache_spec, "kv_cache_specs", None)
        leaves.update(nested or dict.fromkeys(group.layer_names, group.kv_cache_spec))
    return leaves


# Gathered offload staging row sizes under PP > 1 + global_registry_address:
# KVCacheStore publishes one KVTransferSpec across all workers, so every PP
# stage must register identical staging row geometry. Keyed by id(vllm_config).
_PIPELINE_OFFLOAD_ROW_BYTES: dict[int, int] = {}


def pipeline_offload_row_bytes(vllm_config: Any, row_bytes: int) -> int:
    """Uniform offload staging row size across PP stages when global registry
    (L3) is configured; otherwise this stage's own ``row_bytes``.

    When ``pipeline_parallel_size > 1`` and ``global_registry_address`` is set
    on ``TPURaidenOffloadingConnector``, ``KVCacheStore`` requires every worker
    shard to register identical KV block geometry so one ``KVTransferSpec``
    describes the deployment. Stages with fewer layers (e.g. PP7 in 8x7+4) pad
    their staging rows up to the largest stage row via ``StagingLayout.min_row_bytes``.
    """
    parallel = getattr(vllm_config, "parallel_config", None)
    pp_size = int(getattr(parallel, "pipeline_parallel_size", 1) or 1)
    if pp_size <= 1:
        return int(row_bytes)
    extra = staging_extra_config(vllm_config)
    if not extra or not str(extra.get("global_registry_address", "")).strip():
        return int(row_bytes)
    key = id(vllm_config)
    gathered = _PIPELINE_OFFLOAD_ROW_BYTES.get(key)
    if gathered is None:
        import torch.distributed as torch_dist

        if not (torch_dist.is_available() and torch_dist.is_initialized()):
            return int(row_bytes)
        from vllm.distributed.parallel_state import get_pp_group

        pp_group = get_pp_group()
        world = int(getattr(pp_group, "world_size", 1) or 1)
        if world <= 1:
            return int(row_bytes)
        rows: list[Any] = [None] * world
        torch_dist.all_gather_object(rows, int(row_bytes), group=pp_group.cpu_group)
        gathered = padded_row_bytes(max(int(r) for r in rows))
        logger.info(
            "Pipeline staged offload with global registry: stage rows %s B, "
            "every stage registers %d B",
            rows,
            gathered,
        )
        _PIPELINE_OFFLOAD_ROW_BYTES[key] = gathered
    return max(gathered, int(row_bytes))


def staging_hbm_reserve_bytes(
    vllm_config: Any,
    kv_cache_specs: Mapping[str, Any],
    full_layers: Collection[str] = (),
) -> int:
    """HBM the staging rows take on this worker: 0 when staging is off.

    The rows are allocated after the memory profile, so the KV cache budget
    must leave them free (`TPUModelRunner.post_profile_hbm_reserves`).
    `kv_cache_specs` is the runner's per-layer spec map; the worker checks
    the rows it allocates against the same figure.

    Partitioned offload with a drafter (`partitioned_manager`,
    `gathered_draft`): the target rows leave out `full_layers` (the
    drafter's layers, which keep every engine block), and a second set of
    rows holds every rank's share of those layers' pages (N slots per row),
    plus one exchange round's send and receive buffers. With R ranks per
    partition (`partitioned_manager.ranks_per_partition`) each rank still
    holds N slots of a row (its half of the owner's R * N), and the exchange
    buffers span all R * N ranks.
    """
    extra = staging_extra_config(vllm_config)
    if extra is None:
        return 0
    rows = parse_staging_blocks(extra)
    if not rows:
        return 0
    skip = str(extra.get("skip_draft_kv", "")).strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    pages = staged_layer_page_bytes(kv_cache_specs, skip)
    from vllm_torchtpu.offload.partitioned_manager import (
        gathered_draft_enabled,
        offload_partitions,
        offload_ranks_per_partition,
    )

    full = set(full_layers) & set(pages)
    if full and gathered_draft_enabled(vllm_config):
        from vllm_torchtpu.offload.gathered_draft import (
            slot_bytes_for,
            transient_bytes,
        )

        main = sum(b for name, b in pages.items() if name not in full)
        slot = slot_bytes_for(sum(pages[name] for name in full))
        parts = offload_partitions(vllm_config)
        world = parts * offload_ranks_per_partition(vllm_config)
        return (
            rows * padded_row_bytes(main)
            + rows * parts * slot
            + transient_bytes(world, slot, rows)
        )
    row_bytes = pipeline_offload_row_bytes(
        vllm_config, padded_row_bytes(sum(pages.values()))
    )
    return rows * row_bytes


def flatten_runner_kv_cache_specs(
    kv_cache_spec: Mapping[str, Any],
) -> dict[str, Any]:
    """Flatten the runner's `get_kv_cache_spec()` map to per-layer leaves."""
    from vllm_torchtpu.offload.raiden_store import iter_leaf_kv_cache_specs

    leaves: dict[str, Any] = {}
    for name, spec in kv_cache_spec.items():
        nested = getattr(spec, "kv_cache_specs", None)
        if nested:
            leaves.update(nested)
        else:
            leaves[name] = next(iter_leaf_kv_cache_specs(spec))
    return leaves


def runner_staging_hbm_reserve_bytes(
    vllm_config: Any,
    kv_cache_spec: Mapping[str, Any],
    full_layers: Collection[str] = (),
) -> int:
    """`staging_hbm_reserve_bytes` from the runner's `get_kv_cache_spec()`
    map, whose group specs are flattened to their per-layer leaves here."""
    if staging_extra_config(vllm_config) is None:
        return 0
    return staging_hbm_reserve_bytes(
        vllm_config, flatten_runner_kv_cache_specs(kv_cache_spec), full_layers
    )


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


def _require_positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def max_staging_chunk_pairs(row_bytes: int) -> int:
    """Max pairs per compiled pack/unpack call for a row of `row_bytes`.

    Bounds each call at `STAGING_MAX_CHUNK_PAIRS` and at the largest compiled
    bucket whose `int8` intermediate (`bucket * row_bytes`) fits within
    `STAGING_MAX_INTERMEDIATE_BYTES` (floored at `_BUCKET_MIN`, and never
    exceeding `INT32_MAX` bytes). Keeping each chunk at or below this bound
    ensures `bucket_len(len(chunk)) * row_bytes` never exceeds `INT32_MAX`, and
    stays within `STAGING_MAX_INTERMEDIATE_BYTES` whenever the minimum bucket
    fits.
    """
    row_bytes = _require_positive_int("row_bytes", row_bytes)
    if _BUCKET_MIN * row_bytes > _INT32_MAX_BYTES:
        raise ValueError(
            f"staging row_bytes={row_bytes} exceeds int32 intermediate tensor "
            f"limit ({_INT32_MAX_BYTES} bytes) even at minimum bucket size "
            f"{_BUCKET_MIN}"
        )
    max_rows_by_bytes = (
        min(STAGING_MAX_INTERMEDIATE_BYTES, _INT32_MAX_BYTES) // row_bytes
    )
    byte_bucket_cap = _BUCKET_MIN
    while byte_bucket_cap * _BUCKET_GROWTH <= max_rows_by_bytes:
        byte_bucket_cap *= _BUCKET_GROWTH
    return min(STAGING_MAX_CHUNK_PAIRS, byte_bucket_cap)


@dataclass(frozen=True)
class PoolGeometry:
    """One registered KV array: `num_blocks * split` rows of `shape[1:]`."""

    shape: tuple[int, ...]
    dtype: str
    itemsize: int
    # Partitioned offload: an array holding more blocks than the layout
    # (a request-owned draft pool keeps every engine block) is addressed at
    # `block_offset + block * block_stride` among its own `blocks`; 0 / 0 /
    # 0: the layout's. A request-owned DSpark draft cache is stored
    # owner-minor (`KVCacheManager._allocate_draft_slab`): owner p's local
    # block j is row `j * parts + p`, so offset p, stride parts.
    blocks: int = 0
    block_offset: int = 0
    block_stride: int = 0

    @property
    def stride(self) -> int:
        return self.block_stride or 1

    def block_ids(self, blocks):
        """Layout block ids -> this array's block ids."""
        if self.block_stride > 1:
            blocks = blocks * self.block_stride
        return blocks + self.block_offset if self.block_offset else blocks

    def split(self, num_blocks: int) -> int:
        n = self.blocks or num_blocks
        assert self.shape[0] % n == 0, (self.shape, n)
        return self.shape[0] // n

    def page_bytes(self, num_blocks: int) -> int:
        return self.split(num_blocks) * math.prod(self.shape[1:]) * self.itemsize


@dataclass(frozen=True)
class StagingLayout:
    """Where each array's page sits in a staging row."""

    num_blocks: int
    rows: int
    pools: tuple[PoolGeometry, ...]
    # TPU_RAIDEN_STAGING_DMA: rows of `[units, 4, 512]` int8 filled by page
    # DMAs (`dma_plan`); False: `(row_bytes // 128, 128)` by XLA programs.
    dma: bool = False
    # With `dma`: 1-byte `[A, 4, w]` pages wider than 512 lanes (w a multiple
    # of 512) get a DMA form too, one `[A, 4, 512]` window per 512 lanes
    # (`enable_wide_page_dma` or `TPU_RAIDEN_STAGING_WIDE_PAGE_DMA`). Off: such
    # a page has no DMA form and the layout falls back to XLA.
    wide_pages: bool = False
    # A row of at least this many bytes (tile-padded): the stages of a
    # pipeline producer that register one whole-row Raiden pool tag share
    # one row size (`tpu_connector.pipeline_packed_row_bytes`).
    min_row_bytes: int = 0
    # pp_draft_kv_window: these arrays (indices into `pools`) hold
    # `num_slot_pages` side slots, not `num_blocks` blocks; a pair's page
    # of them is its slot's (`core.draft_window`). Row layout unchanged.
    slot_pools: tuple[int, ...] = ()
    num_slot_pages: int = 0
    # Zero-copy split landing storage (stage3_target_packed decode): when
    # `row_split > 1`, the staging tensor stays at the native storage shape
    # `(staging_blocks, (row_bytes // row_split) // 128, 128)` instead of
    # slicing+viewing `landing[:rows * split]`, avoiding a full-buffer XLA
    # slice copy (2.36 GiB on MiniMax-M3) on every unpack.
    row_split: int = 1
    staging_blocks: int = 0

    def __post_init__(self) -> None:
        if self.rows <= 0:
            raise ValueError(f"staging needs at least one row, got {self.rows}")
        if self.row_split <= 0:
            raise ValueError(f"staging row_split must be >= 1, got {self.row_split}")
        if self.row_split > 1:
            if self.dma:
                raise ValueError("staging row_split > 1 is unsupported with dma=True")
            if self.row_bytes % (self.row_split * STAGING_LANES):
                raise ValueError(
                    f"row_bytes={self.row_bytes} not divisible by "
                    f"row_split * {STAGING_LANES} ({self.row_split * STAGING_LANES})"
                )
            blocks = self.staging_blocks or (self.rows * self.row_split)
            if blocks < self.rows * self.row_split:
                raise ValueError(
                    f"staging_blocks={blocks} < rows * row_split "
                    f"({self.rows * self.row_split})"
                )
        if not self.pools:
            raise ValueError("staging needs at least one KV array")
        if self.slot_pools and self.num_slot_pages <= 0:
            raise ValueError("slot-indexed KV arrays need num_slot_pages")
        for i, pool in enumerate(self.pools):
            blocks = pool.blocks or self.pool_blocks(i)
            if pool.shape[0] % blocks:
                raise ValueError(
                    f"KV array of shape {pool.shape} does not hold whole "
                    f"blocks of {blocks}"
                )
            if i in self.slot_pools:
                continue
            if pool.block_stride < 0:
                raise ValueError(f"KV array block stride {pool.block_stride} < 0")
            last = pool.block_offset + (self.num_blocks - 1) * pool.stride
            if pool.block_offset < 0 or last >= blocks:
                raise ValueError(
                    f"KV array block range [{pool.block_offset}, {last + 1}) "
                    f"(stride {pool.stride}) outside its {blocks} blocks"
                )

    def pool_blocks(self, index: int) -> int:
        """Pages (blocks or side slots) array `index` holds."""
        return self.num_slot_pages if index in self.slot_pools else self.num_blocks

    @functools.cached_property
    def page_bytes(self) -> tuple[int, ...]:
        return tuple(
            pool.page_bytes(self.pool_blocks(i)) for i, pool in enumerate(self.pools)
        )

    @functools.cached_property
    def offsets(self) -> tuple[int, ...]:
        out, acc = [], 0
        for page in self.page_bytes:
            out.append(acc)
            acc += page
        return tuple(out)

    @property
    def payload_bytes(self) -> int:
        return sum(self.page_bytes)

    @property
    def row_bytes(self) -> int:
        """Bytes of one staging row: the pages plus tile padding, at least
        `min_row_bytes`."""
        return padded_row_bytes(max(self.payload_bytes, self.min_row_bytes))

    @property
    def staging_shape(self) -> tuple[int, ...]:
        if self.dma:
            return (self.rows, self.row_bytes // _DMA_UNIT_BYTES, 4, _DMA_LANES)
        if self.row_split > 1:
            blocks = self.staging_blocks or (self.rows * self.row_split)
            return (
                blocks,
                (self.row_bytes // self.row_split) // STAGING_LANES,
                STAGING_LANES,
            )
        return (self.rows, self.row_bytes // STAGING_LANES, STAGING_LANES)

    def signature(self) -> str:
        """Short stable digest of the geometry (op names, logs)."""
        fields = (self.num_blocks, self.rows, [(p.shape, p.dtype) for p in self.pools])
        if self.min_row_bytes > self.payload_bytes:
            fields += (("row", self.row_bytes),)
        if self.row_split > 1:
            fields += (("split", self.row_split, self.staging_blocks),)
        if self.slot_pools:
            fields += (("slots", self.slot_pools, self.num_slot_pages),)
        if any(p.blocks or p.block_offset for p in self.pools):
            if any(p.block_stride > 1 for p in self.pools):
                fields += (
                    [(p.blocks, p.block_offset, p.stride) for p in self.pools],
                )
            else:
                fields += ([(p.blocks, p.block_offset) for p in self.pools],)
        if self.dma:
            fields += ("dma",)
            if self.wide_pages:
                fields += ("wide",)
        material = repr(fields)
        return hashlib.sha256(material.encode()).hexdigest()[:12]

    @functools.cached_property
    def dma_plan(self) -> tuple[DmaCopy, ...] | None:
        """Where each array's page goes in a row of `[units, 4, 512]` int8
        (`plan_dma_copies`); None when some array has no placement or the
        placed pages overflow the row."""
        return plan_dma_copies(
            self.pools,
            tuple(self.pool_blocks(i) for i in range(len(self.pools)))
            if self.slot_pools
            else self.num_blocks,
            self.row_bytes,
            wide=self.wide_pages,
        )


# -- device programs (pure JAX, CPU-testable) ----------------------------------


def _expand(blocks, split: int):
    """Block ids -> the `split` consecutive array rows of each block."""
    import jax.numpy as jnp

    if split == 1:
        return blocks
    offsets = jnp.arange(split, dtype=blocks.dtype)
    return (blocks[:, None] * split + offsets).reshape(-1)


def _to_bytes(x, n: int):
    """`(n * split, *page)` of any dtype -> `(n, page_bytes)` int8."""
    import jax
    import jax.numpy as jnp

    # A 1-byte dtype bitcasts in place; a wider one gains a trailing dim of
    # its bytes (little-endian), which the reshape folds into the row.
    return jax.lax.bitcast_convert_type(x, jnp.int8).reshape(n, -1)


def _from_bytes(b, n: int, pool: PoolGeometry, split: int):
    """`(n, page_bytes)` int8 -> `(n * split, *page)` in the array's dtype."""
    import jax
    import jax.numpy as jnp

    dtype = jnp.dtype(pool.dtype)
    shape = (n * split,) + tuple(pool.shape[1:])
    if pool.itemsize > 1:
        shape += (pool.itemsize,)
    return jax.lax.bitcast_convert_type(b.reshape(shape), dtype)


def make_pack_fn(layout: StagingLayout) -> Callable:
    """`(staging, pools, blocks, rows[, slots]) -> staging'`: row `rows[i]`
    of the staging buffer gets every page of block `blocks[i]` (of slot
    `slots[i]` for `layout.slot_pools`), in layout order."""
    import jax.numpy as jnp

    def pack(staging, pools, blocks, rows, slots=None):
        n = blocks.shape[0]
        parts = []
        for i, (pool, geom) in enumerate(zip(pools, layout.pools)):
            split = geom.split(layout.pool_blocks(i))
            if i in layout.slot_pools:
                index = slots
            else:
                index = geom.block_ids(blocks)
            parts.append(_to_bytes(pool[_expand(index, split)], n))
        pad = layout.row_bytes - layout.payload_bytes
        if pad:
            parts.append(jnp.zeros((n, pad), jnp.int8))
        if layout.row_split > 1:
            k = layout.row_split
            block_idx = rows[:, None] * k + jnp.arange(k, dtype=rows.dtype)[None, :]
            data = jnp.concatenate(parts, axis=1).reshape(
                (n, k) + layout.staging_shape[1:]
            )
            return staging.at[block_idx].set(data)
        data = jnp.concatenate(parts, axis=1).reshape((n,) + layout.staging_shape[1:])
        return staging.at[rows].set(data)

    return pack


def make_unpack_fn(layout: StagingLayout) -> Callable:
    """`(pools, staging, rows, blocks[, slots]) -> pools'`: block
    `blocks[i]` of every array (slot `slots[i]` of `layout.slot_pools`) gets
    its page back from staging row `rows[i]`."""
    import jax.numpy as jnp

    def unpack(pools, staging, rows, blocks, slots=None):
        n = rows.shape[0]
        if layout.row_split > 1:
            k = layout.row_split
            block_idx = rows[:, None] * k + jnp.arange(k, dtype=rows.dtype)[None, :]
            data = staging[block_idx].reshape(n, layout.row_bytes)
        else:
            data = staging[rows].reshape(n, layout.row_bytes)
        out = []
        for i, (pool, geom, off, page) in enumerate(
            zip(pools, layout.pools, layout.offsets, layout.page_bytes)
        ):
            split = geom.split(layout.pool_blocks(i))
            index = slots if i in layout.slot_pools else blocks
            vals = _from_bytes(data[:, off : off + page], n, geom, split)
            if i not in layout.slot_pools:
                index = geom.block_ids(blocks)
            idx = _expand(index, split)
            out.append(pool.at[idx].set(vals))
        return out

    return unpack


# -- worker side: the staging buffer and its torch_tpu programs ----------------


def _torch_dtype_name(dtype: torch.dtype) -> str:
    """The JAX dtype name of a torch dtype (`torch.float8_e4m3fn` ->
    `float8_e4m3fn`)."""
    return str(dtype).removeprefix("torch.")


def _geometry_kind_list(geoms, num_blocks, wide: bool = False) -> list[str]:
    """Per array: its page shape/dtype and DMA form (or 'no DMA form');
    `num_blocks` one count or one per array."""
    counts = [num_blocks] * len(geoms) if isinstance(num_blocks, int) else num_blocks
    out = []
    for g, n in zip(geoms, counts, strict=True):
        form = _dma_page_form(g, n, wide)
        tag = f"{form[0]}/w{form[2]}" if form else "no DMA form"
        out.append(f"{tuple(g.shape[1:])} {g.dtype} {tag}")
    return out


def _geometry_kinds(geoms, num_blocks, wide: bool = False) -> str:
    """'count x kind' per distinct array geometry, for the init log line."""
    c = collections.Counter(_geometry_kind_list(geoms, num_blocks, wide))
    return ", ".join(f"{n} x {k}" for k, n in c.items())


def stage3_wire_dma() -> bool:
    """Whether `TPU_RAIDEN_STAGE3_WIRE_DMA` is enabled."""
    from vllm_torchtpu import envs

    return envs.TPU_RAIDEN_STAGE3_WIRE_DMA


_WIDE_PAGE_DMA = False


def enable_wide_page_dma() -> None:
    """Opt-in for models whose 1-byte KV pages are wider than 512 lanes
    (MiniMax M3's model_plan knob `raiden_wide_page_dma`): staging layouts
    built after this call give such pages a DMA form (`StagingLayout.
    wide_pages`) instead of falling back to the XLA pack/unpack. Same bytes
    land in the KV arrays; only the staging row's internal order differs,
    and only this process's unpack reads it."""
    global _WIDE_PAGE_DMA
    _WIDE_PAGE_DMA = True


def layout_from_tensors(
    pools: Sequence[torch.Tensor],
    num_blocks: int,
    rows: int,
    dma: bool | None = None,
    wide: bool | None = None,
    slot_pools: Sequence[int] = (),
    num_slot_pages: int = 0,
    pool_blocks: Sequence[tuple[int, ...]] | None = None,
) -> StagingLayout:
    """The staging layout of `pools`; `dma` (default TPU_RAIDEN_STAGING_DMA)
    falls back to the XLA layout when the arrays have no DMA placement.
    `wide` (default: `enable_wide_page_dma` was called, or
    TPU_RAIDEN_STAGING_WIDE_PAGE_DMA) lets 1-byte pages
    wider than 512 lanes take the DMA path. `slot_pools` / `num_slot_pages`:
    pp_draft_kv_window side caches (`StagingLayout.slot_pools`).
    `pool_blocks` (partitioned offload): per array, (its blocks, the offset
    of block 0[, the block stride]), (0, 0) for the layout's own."""
    slots = {"slot_pools": tuple(slot_pools), "num_slot_pages": int(num_slot_pages)}
    if not slot_pools:
        slots = {}
    ranges = list(pool_blocks) if pool_blocks is not None else [(0, 0)] * len(pools)
    if len(ranges) != len(pools):
        raise ValueError(f"pool_blocks has {len(ranges)} entries for {len(pools)} arrays")
    geoms = tuple(
        PoolGeometry(
            shape=tuple(int(d) for d in pool.shape),
            dtype=_torch_dtype_name(pool.dtype),
            itemsize=pool.element_size(),
            blocks=int(r[0]),
            block_offset=int(r[1]),
            block_stride=int(r[2]) if len(r) > 2 else 0,
        )
        for pool, r in zip(pools, ranges)
    )
    if dma is None:
        from vllm_torchtpu import envs

        dma = envs.TPU_RAIDEN_STAGING_DMA
    if wide is None:
        from vllm_torchtpu import envs

        wide = _WIDE_PAGE_DMA or envs.TPU_RAIDEN_STAGING_WIDE_PAGE_DMA
    per_pool = (
        [num_slot_pages if i in slot_pools else num_blocks for i in range(len(geoms))]
        if slot_pools
        else None
    )
    kinds = _geometry_kinds(geoms, per_pool or num_blocks, wide)
    if not dma:
        logger.info(
            "Raiden staging path: XLA (TPU_RAIDEN_STAGING_DMA off); %d KV arrays: %s",
            len(geoms), kinds,
        )
    else:
        layout = StagingLayout(
            num_blocks=num_blocks,
            rows=rows,
            pools=geoms,
            dma=True,
            wide_pages=wide,
            **slots,
        )
        plan = layout.dma_plan
        if plan is not None:
            units = max(c.unit + c.units for c in plan)
            logger.info(
                "Raiden staging path: DMA (TPU_RAIDEN_STAGING_DMA=1), %d page DMAs "
                "per block, %d of %d row units; %d KV arrays: %s",
                len(plan), units, layout.row_bytes // _DMA_UNIT_BYTES, len(geoms), kinds,
            )
            return layout
        bad = sorted(
            {
                k
                for k in _geometry_kind_list(geoms, per_pool or num_blocks, wide)
                if "no DMA form" in k
            }
        )
        reason = (
            f"no DMA form for {bad}" if bad
            else f"pages overflow the {layout.row_bytes}-byte row"
        )
        logger.warning(
            "Raiden staging path: XLA FALLBACK although TPU_RAIDEN_STAGING_DMA=1 "
            "(%s); %d KV arrays: %s",
            reason, len(geoms), kinds,
        )
    return StagingLayout(num_blocks=num_blocks, rows=rows, pools=geoms, **slots)


# `set_staging_fused_unpack` (MiniMax M3 model_plan `staging_fused_unpack`):
# unpack XLA-layout rows with one Pallas kernel. Set at model load, before the
# first `_device_programs` call; default off.
_STAGING_FUSED_UNPACK = False


def set_staging_fused_unpack(enabled: bool) -> None:
    """Model opt-in: the fused Pallas unpack of XLA-layout rows."""
    global _STAGING_FUSED_UNPACK
    _STAGING_FUSED_UNPACK = bool(enabled)


def staging_fused_unpack() -> bool:
    """Whether the fused unpack is on (`set_staging_fused_unpack` or
    `TPU_RAIDEN_STAGING_FUSED_UNPACK=1`)."""
    if _STAGING_FUSED_UNPACK:
        return True
    raw = os.environ.get("TPU_RAIDEN_STAGING_FUSED_UNPACK", "").strip().lower()
    return raw in ("1", "true", "yes", "on")


def _fused_unpack_fn(layout: StagingLayout) -> Callable | None:
    """The one-kernel unpack of an XLA-layout row (`kernels.staging_unpack`)
    when `staging_fused_unpack`; None when off or when the layout has no
    fused form. pp_draft_kv_window layouts (`StagingLayout.slot_pools`) and
    partitioned-offload layouts with per-array block ranges keep the XLA
    unpack: the fused kernel indexes every array by its own block."""
    if (
        not staging_fused_unpack()
        or layout.slot_pools
        or any(p.blocks or p.block_offset or p.block_stride for p in layout.pools)
    ):
        return None
    from vllm_torchtpu.kernels.staging_unpack import make_fused_unpack

    fn = make_fused_unpack(layout)
    logger.info(
        "Raiden staging unpack: %s (staging_fused_unpack on, layout %s)",
        "fused Pallas kernel" if fn is not None else "XLA, no fused form",
        layout.signature(),
    )
    return fn


# `set_staging_fused_pack` (MiniMax M3 model_plan `staging_fused_pack`): pack
# XLA-layout rows with one Pallas kernel; the rows are the XLA pack's, byte for
# byte. Set at model load, before the first `_device_programs` call; default
# off.
_STAGING_FUSED_PACK = False


def set_staging_fused_pack(enabled: bool) -> None:
    """Model opt-in: the fused Pallas pack of XLA-layout rows."""
    global _STAGING_FUSED_PACK
    _STAGING_FUSED_PACK = bool(enabled)


def _fused_pack_fn(layout: StagingLayout) -> Callable | None:
    """The one-kernel pack of an XLA-layout row (`kernels.staging_pack`)
    when `set_staging_fused_pack` is on; None when off or when the layout has
    no fused form. Slot-indexed arrays (pp_draft_kv_window) are read at their
    slots; per-array block-range layouts keep the XLA pack, as they keep the
    XLA unpack (`_fused_unpack_fn`)."""
    if not _STAGING_FUSED_PACK or any(
        p.blocks or p.block_offset or p.block_stride for p in layout.pools
    ):
        return None
    from vllm_torchtpu.kernels.staging_pack import make_fused_pack

    fn = make_fused_pack(layout)
    logger.info(
        "Raiden staging pack: %s (staging_fused_pack on, layout %s)",
        "fused Pallas kernel" if fn is not None else "XLA, no fused form",
        layout.signature(),
    )
    return fn


@functools.cache
def _device_programs(layout: StagingLayout):
    """The compiled pack and unpack of one layout (torch_tpu only)."""
    import torch
    from torch_tpu._internal import pallas

    tag = layout.signature()
    if layout.dma:
        pack_fn, unpack_fn = make_dma_programs(layout)
    else:
        pack_fn = _fused_pack_fn(layout)
        if pack_fn is None:
            pack_fn = make_pack_fn(layout)
        else:
            tag += "_fpack"
        unpack_fn = _fused_unpack_fn(layout)
        if unpack_fn is None:
            unpack_fn = make_unpack_fn(layout)
        else:
            tag += "_fused"

    if layout.slot_pools:
        # pp_draft_kv_window: side caches indexed by a third operand.
        def _pack(
            staging: jax.Array,
            pools: list[jax.Array],
            blocks: jax.Array,
            rows: jax.Array,
            slots: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            return pack_fn(staging, pools, blocks, rows, slots), rows[0]

        def _unpack(
            pools: list[jax.Array],
            staging: jax.Array,
            rows: jax.Array,
            blocks: jax.Array,
            slots: jax.Array,
        ) -> tuple[list[jax.Array], jax.Array]:
            return unpack_fn(pools, staging, rows, blocks, slots), blocks[0]

    else:

        def _pack(
            staging: jax.Array,
            pools: list[jax.Array],
            blocks: jax.Array,
            rows: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            return pack_fn(staging, pools, blocks, rows), rows[0]

        def _unpack(
            pools: list[jax.Array],
            staging: jax.Array,
            rows: jax.Array,
            blocks: jax.Array,
        ) -> tuple[list[jax.Array], jax.Array]:
            return unpack_fn(pools, staging, rows, blocks), blocks[0]

    pack_op = pallas.jax_op(
        f"pallas::raiden_staging_pack_{tag}", _pack, donate_argnums=(0,)
    )
    unpack_op = pallas.jax_op(
        f"pallas::raiden_staging_unpack_{tag}", _unpack, donate_argnums=(0,)
    )

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def run_pack(staging, pools, blocks, rows, *slots):
        # Donation + copy_ writeback, aliased in place (as `copy_pool_blocks`).
        new_staging, marker = pack_op(staging, pools, blocks, rows, *slots)
        staging.copy_(new_staging)
        return marker

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def run_unpack(pools, staging, rows, blocks, *slots):
        new_pools, marker = unpack_op(pools, staging, rows, blocks, *slots)
        for pool, new_pool in zip(pools, new_pools):
            pool.copy_(new_pool)
        return marker

    return run_pack, run_unpack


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
        dma: bool | None = None,
        tensor: torch.Tensor | None = None,
        wide: bool | None = None,
        min_row_bytes: int = 0,
        draft_window: Any = None,
        slot_pools: Sequence[int] | None = None,
        pool_blocks: Sequence[tuple[int, ...]] | None = None,
        row_split: int = 1,
        staging_blocks: int = 0,
    ):
        import torch

        # pp_draft_kv_window: the side caches among `pools` (`slot_pools`, by
        # default the window's own tensors) take the slot of each block
        # (`WorkerDraftWindow.pack_slots` / `unpack_slots`).
        self.draft_window = None
        if draft_window is None:
            slot_pools = ()
        elif slot_pools is None:
            slot_pools = tuple(
                i for i, p in enumerate(pools) if draft_window.is_draft_tensor(p)
            )
        slot_pools = tuple(slot_pools)
        if slot_pools:
            self.draft_window = draft_window
        # `dma`: None follows TPU_RAIDEN_STAGING_DMA, `wide`: None follows
        # TPU_RAIDEN_STAGING_WIDE_PAGE_DMA (`layout_from_tensors`).
        self.layout = layout_from_tensors(
            pools,
            num_blocks,
            rows,
            dma=dma,
            wide=wide,
            slot_pools=slot_pools,
            num_slot_pages=draft_window.geom.num_pages if slot_pools else 0,
            pool_blocks=pool_blocks,
        )
        if min_row_bytes > self.layout.row_bytes:
            self.layout = replace(self.layout, min_row_bytes=min_row_bytes)
        if row_split > 1:
            self.layout = replace(
                self.layout,
                row_split=int(row_split),
                staging_blocks=int(staging_blocks),
            )
        self.max_chunk_pairs = max_staging_chunk_pairs(self.layout.row_bytes)
        self.pools = list(pools)
        self.device = device
        if tensor is not None:
            # Rows allocated ahead (before the KV caches, so they never have
            # to fit a fragmented heap): they must be exactly this layout.
            if (
                tuple(int(d) for d in tensor.shape) != tuple(self.layout.staging_shape)
                or tensor.dtype != torch.int8
            ):
                raise ValueError(
                    f"preallocated staging tensor {tuple(tensor.shape)} "
                    f"{tensor.dtype} != int8 {self.layout.staging_shape}"
                )
            self.tensor = tensor
        else:
            self.tensor = torch.zeros(
                self.layout.staging_shape, dtype=torch.int8, device=device
            )
        self._programs = programs or _device_programs

    @property
    def row_bytes(self) -> int:
        return self.layout.row_bytes

    def _indices(self, values: list[int]) -> torch.Tensor:
        import torch

        return torch.tensor(values, dtype=torch.int32).to(
            self.device, non_blocking=True
        )

    def pack(self, blocks: Sequence[int], rows: Sequence[int]) -> None:
        """Staging row `rows[i]` <- every page of block `blocks[i]`."""
        if len(blocks) != len(rows):
            raise ValueError(
                f"blocks and rows length mismatch: {len(blocks)} vs {len(rows)}"
            )
        if not blocks:
            return
        if len(set(rows)) != len(rows):
            raise ValueError("a pack writes each row once")
        import torch

        from vllm_torchtpu.runner.host_path import call_with_skip_guard_fallback

        run_pack, _ = self._programs(self.layout)
        chunk = self.max_chunk_pairs
        with torch.no_grad():
            for start in range(0, len(blocks), chunk):
                blocks_p, rows_p = pad_pairs(
                    blocks[start : start + chunk],
                    rows[start : start + chunk],
                )
                call_with_skip_guard_fallback(
                    "raiden_staging.pack",
                    run_pack,
                    self.tensor,
                    self.pools,
                    self._indices(blocks_p),
                    self._indices(rows_p),
                    *self._slot_indices(blocks_p, pack=True),
                )

    def unpack(self, rows: Sequence[int], blocks: Sequence[int]) -> None:
        """Every page of block `blocks[i]` <- staging row `rows[i]`."""
        if len(rows) != len(blocks):
            raise ValueError(
                f"rows and blocks length mismatch: {len(rows)} vs {len(blocks)}"
            )
        if not rows:
            return
        if len(set(blocks)) != len(blocks):
            raise ValueError("an unpack writes each block once")
        chunk = self.max_chunk_pairs
        for start in range(0, len(rows), chunk):
            self._run_unpack(
                *pad_pairs(rows[start : start + chunk], blocks[start : start + chunk])
            )

    def _slot_indices(self, blocks: list[int], *, pack: bool) -> tuple:
        """pp_draft_kv_window: the side slot of each block (a zero page for
        packs, the dump page for unpacks of blocks without one)."""
        window = self.draft_window
        if window is None:
            return ()
        slots = window.pack_slots(blocks) if pack else window.unpack_slots(blocks)
        return (self._indices(slots),)

    def _run_unpack(self, rows: list[int], blocks: list[int]) -> None:
        import torch
        from vllm_torchtpu.runner.host_path import call_with_skip_guard_fallback

        _, run_unpack = self._programs(self.layout)
        with torch.no_grad():
            call_with_skip_guard_fallback(
                "raiden_staging.unpack",
                run_unpack,
                self.pools,
                self.tensor,
                self._indices(rows),
                self._indices(blocks),
                *self._slot_indices(blocks, pack=False),
            )

    def precompile(
        self, *, max_pairs: int | None = None, pack: bool = True
    ) -> None:
        """Compiles every bucket while the caches are quiescent.

        Packs block 0 into rows `0..k-1`, then unpacks those rows into block
        0: the unpack writes back the bytes the pack just read, so no cache
        content changes. Caps compiled buckets at
        `min(self.layout.rows, self.max_chunk_pairs)` (and `max_pairs` when
        given) so precompile matches the chunked `pack`/`unpack` bucket set.

        `pack=False` compiles only the unpack (it writes the staging rows'
        bytes into the null block 0) and never writes the staging tensor:
        for a staging tensor that is a reshaped view of a buffer the native
        transfer engine wraps, an in-place program on the view can leave the
        buffer at the view's shape.
        """
        cap = min(self.layout.rows, self.max_chunk_pairs)
        if max_pairs is not None:
            cap = min(cap, _require_positive_int("max_pairs", max_pairs))
        for n in bucket_lengths(cap):
            k = min(n, cap)
            if pack:
                self.pack([0] * k, list(range(k)))
            rows, blocks = pad_pairs(list(range(k)), [0] * k)
            self._run_unpack(rows, blocks)


# -- scheduler side: rows, parts, acks -----------------------------------------


class StagingRows:
    """Free list of staging rows (any rows will do; contiguity buys nothing,
    the host slots are scattered anyway)."""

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
    # Loads: time.monotonic() at launch (for the load rate in the stats).
    launched_at: float = 0.0
    # Loads, detailed stats only: when queued, and when seen landed.
    queued_at: float = 0.0
    landed_at: float = 0.0
    # store: queued -> fencing -> launched; cancelled while fencing.
    # load: queued -> launched -> unpacking.
    state: str = "queued"
    acks: int = 0
    # Store packed before the step's forward (late store of blocks this step
    # reallocates): its rows already hold the data, so a flush never cancels it.
    urgent: bool = False
    # staging_side_channel, loads: the step that added the load job (the
    # record's gate, `staging_channel`), and the record's seq once posted.
    gate: int = 0
    channel_seq: int = 0


@dataclass
class _BaseJob:
    job_id: int
    is_store: bool
    req_id: str | None = None
    # Parts not resolved yet (queued, fencing, launched).
    outstanding: set[int] = field(default_factory=set)
    failed: bool = False
    # Load parts the manager finished (landed or failed): resolved for
    # exclusive restore when the job ends.
    finished_parts: list[int] = field(default_factory=list)
    # Selective exclusive restore: when True, keep this load's host entries
    # resident in DRAM instead of evicting them upon completion.
    skip_excl_restore: bool = False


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
    # Partitioned offload (`partitioned_manager`): part id -> the partition
    # (rank) whose staging rows it uses; empty otherwise (every rank packs).
    partitions: dict[int, int] = field(default_factory=dict)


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
        store_reserve: int = 0,
        rescue_split: bool = False,
        load_stats_interval_s: float = 0.0,
        load_rows: int = 0,
        eager_load_refill: bool = False,
        store_reserve_rows: int = 0,
        urgent_partial_head_first: bool = False,
        urgent_borrow_load_rows: int = 0,
    ):
        validate_load_rows(load_rows, num_rows)
        validate_urgent_borrow_load_rows(urgent_borrow_load_rows, load_rows)
        validate_store_reserve_rows(store_reserve_rows, num_rows)
        self._manager = manager
        # load_stats_interval_s > 0: a detailed load line at that interval
        # (it also becomes the interval of the transfer-stats line).
        self._load_detail = load_stats_interval_s > 0
        if self._load_detail:
            log_interval_s = load_stats_interval_s
        self._lat_s: list[float] = []
        self._qwait_s: list[float] = []
        self._unpack_s: list[float] = []
        self._step_s: list[float] = []
        self._loads_launched = 0
        self._busy_s = 0.0
        self._last_step = clock()
        self._min_free = num_rows
        self._min_load_free = load_rows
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
        # load_rows > 0: that many rows only loads may take; stores hold at
        # most `num_rows - load_rows`. Parts are capped so a load part fits
        # the reservation alone and a store part fits the stores' share.
        self.load_rows = load_rows
        if load_rows:
            self.max_part_rows = max(
                1, min(self.max_part_rows, load_rows, num_rows - load_rows)
            )
        # store_reserve_rows > 0 (`staging_store_reserve_rows`): loads leave
        # that many rows free for stores. Parts are capped at
        # `num_rows - store_reserve_rows` rows so a load part always fits an
        # idle pool: a load waiting on the reserve only waits for rows held
        # by other parts, which always come back (no deadlock).
        if store_reserve_rows:
            self.max_part_rows = max(
                1, min(self.max_part_rows, num_rows - store_reserve_rows)
            )
            store_reserve = max(store_reserve, store_reserve_rows)
        # Rows held by store parts and by load parts (scheduler takes only).
        self._store_held = 0
        self._load_held = 0
        # eager_load_refill: `refill` polls and launches queued loads between
        # steps; what it produces for the workers waits here for `step`.
        self.eager_load_refill = eager_load_refill
        self._carry = StagedStepOutput()
        # Rows loads leave free for stores (TPU_RAIDEN_STAGING_STORE_RESERVE,
        # or `staging_store_reserve_rows`, kept whole by the part cap above):
        # a write-back store whose blocks are about to be reallocated needs
        # rows at once. Never so many that a full load part cannot start.
        self.store_reserve = max(0, min(store_reserve, num_rows - self.max_part_rows))
        # TPU_RAIDEN_STAGED_RESCUE_SPLIT: a flush rescue packs only the
        # reallocated blocks of a queued part (the rest stays queued), and with
        # fewer free rows than that packs what fits and cancels only the rest.
        self.rescue_split = rescue_split
        self.urgent_partial_head_first = bool(urgent_partial_head_first)
        # staging_urgent_borrow_load_rows: load reservation rows a store that
        # loses data this step may take when the stores' share is full.
        self.urgent_borrow_load_rows = urgent_borrow_load_rows
        self._next_part_id = _PART_ID_BASE
        self._parts: dict[int, _Part] = {}
        self._jobs: dict[int, _BaseJob] = {}
        self._load_queue: deque[int] = deque()
        self._store_queue: deque[int] = deque()
        # Unpinned loads: failed by the manager at once, no rows needed.
        self._unpinned: list[_Part] = []
        # staging_side_channel (`attach_channel`): unpacks posted to the
        # workers' ring, in seq order, until every worker acked them; and the
        # index of the step being built (the gate of loads added in it).
        self._channel: Any = None
        self._channel_parts: deque[_Part] = deque()
        self._step_idx = 0
        # staging_gate_last_use (`enable_gate_last_use`): block id -> the
        # latest step index that used the block (0: never seen), and a veto
        # that keeps a part on its allocation gate (draft window slots).
        self._last_use: Any = None
        self._gate_veto: Callable[[Sequence[int]], bool] | None = None
        # No early gate below this step: a use that went unseen (a request
        # whose earlier blocks were never reported) happened at or before it.
        self._gate_floor = 0

    def attach_channel(self, channel: Any) -> None:
        """staging_side_channel: post landed loads' unpacks to `channel`
        (`staging_channel.StagingSideChannel`). A load part then stays
        outstanding, so its job is echoed finished, only once every worker
        acked its unpack; unpacks the ring has no room for ship in the step
        metadata as before and are acked through `on_unpacked`."""
        self._channel = channel

    def enable_gate_last_use(
        self, veto: Callable[[Sequence[int]], bool] | None = None
    ) -> None:
        """staging_gate_last_use: post each landed part with the latest step
        that used its destination blocks as its `early_gate`. The caller
        reports block uses through `note_block_use` (every step's scheduled
        requests); store packs are noted here. `veto(blocks)` true keeps the
        part on its allocation gate."""
        import numpy as np

        self._last_use = np.zeros(0, dtype=np.int64)
        self._gate_veto = veto

    @property
    def gate_last_use(self) -> bool:
        return self._last_use is not None

    def note_block_use(self, blocks: Any, step: int | None = None) -> None:
        """staging_gate_last_use: `blocks` (ids) are used by step `step`
        (default: the step being built). No-op when off."""
        if self._last_use is None:
            return
        import numpy as np

        ids = np.asarray(blocks, dtype=np.int64).reshape(-1)
        if ids.size == 0:
            return
        need = int(ids.max()) + 1
        if need > self._last_use.size:
            grown = np.zeros(max(need, 2 * self._last_use.size), dtype=np.int64)
            grown[: self._last_use.size] = self._last_use
            self._last_use = grown
        stamp = self._step_idx if step is None else int(step)
        np.maximum.at(self._last_use, ids, stamp)

    def _note_out_packs(self, out: StagedStepOutput) -> None:
        """staging_gate_last_use: this step's store packs read their blocks
        on every rank at this step."""
        if self._last_use is None:
            return
        for packs in (out.packs, out.urgent_packs):
            for blocks, _rows in packs.values():
                self.note_block_use(blocks)

    def raise_gate_floor(self, step: int | None = None) -> None:
        """staging_gate_last_use: some block use of step `step` (default: the
        step being built) was not reported; no early gate goes below it."""
        stamp = self._step_idx if step is None else int(step)
        self._gate_floor = max(self._gate_floor, stamp)
        self.stats["channel_gate_floor_raises"] += 1

    def last_use_of(self, blocks: Sequence[int]) -> int:
        """The latest step that used any of `blocks`, at least the gate floor
        (0 if none seen or off)."""
        if self._last_use is None or not len(blocks):
            return self._gate_floor
        import numpy as np

        ids = np.asarray(blocks, dtype=np.int64)
        ids = ids[ids < self._last_use.size]
        seen = int(self._last_use[ids].max()) if ids.size else 0
        return max(seen, self._gate_floor)

    def _early_gate(self, part: _Part) -> int:
        """The part's `early_gate` (its `gate` when off or vetoed)."""
        if self._last_use is None:
            return part.gate
        blocks = list(part.device_block_ids)
        if self._gate_veto is not None and self._gate_veto(blocks):
            self.stats["channel_gate_vetoed_parts"] += 1
            return part.gate
        # A rank drains records at the top of a step's device work, before
        # that step's forward and packs: a use by step s is ordered ahead of
        # the unpack only from step s + 1 on.
        early = min(part.gate, self.last_use_of(blocks) + 1)
        if early < part.gate:
            self.stats["channel_early_gate_parts"] += 1
            self.stats["channel_early_gate_steps"] += part.gate - early
        return early

    def begin_step(self, step_idx: int) -> None:
        """staging_side_channel: the index of the step being built; loads
        added from now on are gated on it."""
        self._step_idx = step_idx

    # -- intake ------------------------------------------------------------

    def is_part(self, job_id: int) -> bool:
        return job_id in self._parts

    def owns_job(self, job_id: int) -> bool:
        return job_id in self._jobs

    def _split(
        self,
        job_id: int,
        is_store: bool,
        keys: list[OffloadKey],
        device_block_ids: list[int],
    ) -> list[_Part]:
        assert len(keys) == len(device_block_ids), (len(keys), len(device_block_ids))
        parts = []
        for start in range(0, len(keys), self.max_part_rows):
            part = _Part(
                part_id=self._next_part_id,
                base_job_id=job_id,
                is_store=is_store,
                keys=keys[start : start + self.max_part_rows],
                device_block_ids=device_block_ids[start : start + self.max_part_rows],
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
        nothing queued, when the rows do not fit: the caller cancels it.

        When ``urgent_partial_head_first`` is enabled and some store rows are
        free (``0 < avail < need``), packs the leading prefix-head ``avail``
        blocks urgently and cancels only the tail ``need - avail`` blocks,
        avoiding all-or-nothing prefix-chain amputation."""
        need = len(keys)
        avail = self._store_room(urgent=True)
        if need > avail:
            if not self.urgent_partial_head_first or avail <= 0:
                self.stats["store_urgent_no_rows"] += 1
                return False
            drop_keys = keys[avail:]
            keys = keys[:avail]
            device_block_ids = device_block_ids[:avail]
            self._manager.on_store_job_cancelled(drop_keys)
            self.stats["store_urgent_partial_jobs"] += 1
            self.stats["store_urgent_partial_dropped_blocks"] += len(drop_keys)
        parts = self._split(job_id, True, keys, device_block_ids)
        job = _BaseJob(job_id=job_id, is_store=True)
        self._jobs[job_id] = job
        for part in parts:
            rows = self._take(len(part.keys), is_store=True, urgent=True)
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
        skip_excl_restore: bool = False,
    ) -> None:
        job = _BaseJob(
            job_id=job_id,
            is_store=False,
            req_id=req_id,
            skip_excl_restore=skip_excl_restore,
        )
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
        now = self._clock() if self._load_detail else 0.0
        for part in self._split(job_id, False, keys, device_block_ids):
            part.queued_at = now
            part.gate = self._step_idx
            job.outstanding.add(part.part_id)
            self._load_queue.append(part.part_id)

    # -- flush ---------------------------------------------------------------

    def flush(
        self,
        job_ids: set[int],
        out: StagedStepOutput,
        reallocated: set[int] | None = None,
    ) -> None:
        """Source blocks of these store jobs are about to be reused.

        A part not yet packed is cancelled. A packed part (its pack was
        shipped in an earlier step) is cancelled too; its rows come back once
        every rank reports the pack retired. A launched part keeps going: its
        save reads the staging rows, not the reused blocks, so nothing waits.

        `reallocated` (TPU_RAIDEN_STAGED_RESCUE: the block ids the pool hands
        out fresh this step) narrows this to the parts that lose data:
        - a queued part none of whose blocks is reallocated stays queued (a
          flush names whole jobs, and one job holds every chunk a holder
          stores this step, many parts deep; a prefix hit keeps contents);
        - a queued part with a reallocated block takes free rows now and packs
          before this step's forward (`out.urgent_packs`, as a late store);
          only without free rows is it cancelled;
        - a packed part is kept: its pack was enqueued in an earlier step,
          before this step's forward, so its rows already hold the data.
        """
        for job_id in job_ids:
            job = self._jobs.get(job_id)
            if job is None or not job.is_store:
                continue
            for part_id in list(job.outstanding):
                part = self._parts[part_id]
                if part.urgent:
                    continue
                if reallocated is not None and self._rescue(part, reallocated, out):
                    continue
                if part.state == "queued":
                    self._store_queue.remove(part_id)
                    del self._parts[part_id]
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
        self, part: _Part, reallocated: set[int], out: StagedStepOutput
    ) -> bool:
        """TPU_RAIDEN_STAGED_RESCUE: True if `part` survives this flush."""
        if part.state == "fencing":
            self.stats["store_rescued_packed_parts"] += 1
            return True
        if part.state != "queued":
            return False
        if reallocated.isdisjoint(part.device_block_ids):
            self.stats["store_kept_queued_parts"] += 1
            return True
        if self.rescue_split:
            self._rescue_split(part, reallocated, out)
            return True
        rows = self._take(len(part.keys), is_store=True, urgent=True)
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
        self, part: _Part, reallocated: set[int], out: StagedStepOutput
    ) -> None:
        """TPU_RAIDEN_STAGED_RESCUE_SPLIT: rescue a queued part block by block.

        Only the part's reallocated blocks lose data this step. They move to a
        new urgent part that takes free rows now and packs before the forward;
        the part's other blocks stay queued. A part of up to `max_part_rows`
        blocks usually has only a few blocks at the free-queue head, so this
        needs far fewer rows than packing the whole part. With fewer free rows
        than reallocated blocks, the first ones that fit are packed and only
        the rest are cancelled (not the whole part)."""
        job = self._jobs[part.base_job_id]
        hit = [i for i, b in enumerate(part.device_block_ids) if b in reallocated]
        n = min(len(hit), self._store_room(urgent=True))
        take, lost = hit[:n], hit[n:]
        if take:
            rows = self._take(n, is_store=True, urgent=True)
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
        self.step_launch(out)
        self.step_collect(out)

    def step_launch(self, out: StagedStepOutput) -> None:
        """The first half of `step`: ship the carry, launch what fits. A
        caller driving several schedulers may start their managers' polls
        between the two halves (out-of-process stores)."""
        self._ship_carry(out)
        if self._channel is not None:
            self.poll_channel(out)
        if self._load_detail:
            now = self._clock()
            dt = now - self._last_step
            self._last_step = now
            self._step_s.append(dt)
            if self._loads_launched > 0:
                self._busy_s += dt
            self._min_free = min(self._min_free, self.rows.num_free)
            self._min_load_free = min(self._min_load_free, self._load_reserved_free())
        self._pump(out)
        self._note_out_packs(out)

    def step_collect(self, out: StagedStepOutput) -> None:
        """The second half of `step`: collect what finished, launch again."""
        for finished in self._manager.poll_finished_jobs():
            self._on_part_finished(finished, out)
        # Rows freed by failures above may let more start this step.
        self._pump(out)
        self._note_out_packs(out)
        self.maybe_log()

    def refill(self) -> None:
        """`eager_load_refill`: between two steps' metadata (the connector
        calls this right after the workers' acks gave rows back), collect
        finished transfers and launch the queued loads that now fit.

        Only loads launch here: a load goes straight to the manager, while a
        store's pack must ship in a step's metadata, and `flush` takes a
        fencing part's pack as already shipped. Unpacks and finished jobs
        found here wait in `_carry` for the next `step`, the next point the
        workers can be told anything. Off: a no-op.

        staging_side_channel (with or without eager_load_refill): first frees
        the rows of unpacks every worker acked through the ring."""
        if self._channel is not None:
            self.poll_channel(self._carry)
        if not self.eager_load_refill:
            return
        self.stats["eager_refills"] += 1
        for finished in self._manager.poll_finished_jobs():
            self._on_part_finished(finished, self._carry)
        launched = self.stats["load_parts"]
        if self._pump_loads():
            self.stats["eager_row_blocked"] += 1
        self.stats["eager_load_parts"] += self.stats["load_parts"] - launched

    def _ship_carry(self, out: StagedStepOutput) -> None:
        c = self._carry
        if not (
            c.unpacks
            or c.finished_store_job_ids
            or c.finished_load_jobs
            or c.failed_load_req_ids
        ):
            return
        assert not (c.packs or c.urgent_packs), "refill never packs"
        out.unpacks.update(c.unpacks)
        out.finished_store_job_ids.extend(c.finished_store_job_ids)
        out.finished_load_jobs.update(c.finished_load_jobs)
        out.failed_load_req_ids |= c.failed_load_req_ids
        self._carry = StagedStepOutput()

    def _load_reserved_free(self) -> int:
        """Free rows of the load reservation (stores never hold them)."""
        return max(0, self.load_rows - self._load_held)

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
        if not (c["load_parts"] or c["store_parts"] or c["store_cancelled_parts"]):
            for k in ("eager_refills", "eager_load_parts", "eager_row_blocked"):
                c.pop(k, None)
            if self._load_detail:
                self._reset_load_detail()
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
            "%d cancelled parts; %d/%d staging rows free%s",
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
            self.rows.num_free,
            self.rows.num_rows,
            (
                f"; loads held by store reserve {c['load_reserve_held']} "
                f"(reserve {self.store_reserve} rows)"
                if self.store_reserve
                else ""
            ),
        )
        if self._load_detail:
            self._log_load_detail(elapsed)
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
                "cancelled (no rows), %d queued parts split, %d rows borrowed "
                "from the load reservation",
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
                c["store_urgent_borrowed_rows"],
            )
        c.clear()
        return True

    def _reset_load_detail(self) -> None:
        self._lat_s.clear()
        self._qwait_s.clear()
        self._unpack_s.clear()
        self._step_s.clear()
        self._busy_s = 0.0
        self._min_free = self.rows.num_free
        self._min_load_free = self._load_reserved_free()

    def _log_load_detail(self, elapsed: float) -> None:
        """Wall rate = landed bytes / interval; busy rate = landed bytes /
        time with >= 1 load part between launch and landed (step-granular)."""
        c = self.stats
        landed = c["load_landed_blocks"] * self.row_bytes
        ms = 1e3
        logger.info(
            "Raiden load stats (%.0f s): landed %.1f MiB/rank, wall %.3f GB/s/rank, "
            "busy %.3f GB/s/rank (loads in flight %.0f%% of the time); part "
            "launch-to-landed p50/p90/max %.0f/%.0f/%.0f ms (%d parts), queue "
            "wait p50/p90 %.0f/%.0f ms, unpack p50/p90 %.0f/%.0f ms; steps %d, "
            "period p50/p90 %.0f/%.0f ms; row-blocked pumps %d, min rows free %d/%d; "
            "rows held now by loads %d, by stores %d; load-reserved rows %d, "
            "min free %d; eager refills %d (launched %d parts, %d row-blocked)",
            elapsed,
            landed / (1 << 20),
            landed / elapsed / 1e9 if elapsed > 0 else 0.0,
            landed / self._busy_s / 1e9 if self._busy_s > 0 else 0.0,
            100.0 * self._busy_s / elapsed if elapsed > 0 else 0.0,
            _pct(self._lat_s, 0.5) * ms,
            _pct(self._lat_s, 0.9) * ms,
            max(self._lat_s, default=0.0) * ms,
            len(self._lat_s),
            _pct(self._qwait_s, 0.5) * ms,
            _pct(self._qwait_s, 0.9) * ms,
            _pct(self._unpack_s, 0.5) * ms,
            _pct(self._unpack_s, 0.9) * ms,
            len(self._step_s),
            _pct(self._step_s, 0.5) * ms,
            _pct(self._step_s, 0.9) * ms,
            c["load_row_blocked"],
            self._min_free,
            self.rows.num_rows,
            self._load_held,
            self._store_held,
            self.load_rows,
            self._min_load_free,
            c["eager_refills"],
            c["eager_load_parts"],
            c["eager_row_blocked"],
        )
        self._reset_load_detail()

    def _pump(self, out: StagedStepOutput) -> None:
        if self._pump_loads():
            # Loads first: stores wait until the head load fits.
            self.stats["load_row_blocked"] += 1
            return
        while self._store_queue:
            part = self._parts[self._store_queue[0]]
            rows = self._take(len(part.keys), is_store=True)
            if rows is None:
                return
            self._store_queue.popleft()
            part.rows = rows
            part.state = "fencing"
            out.packs[part.part_id] = (list(part.device_block_ids), list(rows))

    def _load_fits(self, n: int) -> bool:
        """A load part of `n` rows may start: inside the load reservation,
        or in the shared rows leaving `store_reserve` free for stores."""
        if self.load_rows and self._load_held + n <= self.load_rows:
            return True
        return n + self.store_reserve <= self.rows.num_free

    def _pump_loads(self) -> bool:
        """Launch queued loads in order while they fit; True if the head
        load is left waiting for rows."""
        while self._load_queue:
            part = self._parts[self._load_queue[0]]
            n = len(part.keys)
            rows = self._take(n, is_store=False) if self._load_fits(n) else None
            if rows is None:
                if self.store_reserve and n <= self.rows.num_free:
                    # Rows were free, but taking them breaks the store reserve.
                    self.stats["load_reserve_held"] += 1
                return True
            self._load_queue.popleft()
            part.rows = rows
            part.state = "launched"
            part.launched_at = self._clock()
            if self._load_detail:
                self._loads_launched += 1
                self._qwait_s.append(part.launched_at - part.queued_at)
            self.stats["load_parts"] += 1
            self.stats["load_blocks"] += len(part.keys)
            job = self._jobs[part.base_job_id]
            self._manager.submit_load_job(part.part_id, part.keys, rows, job.req_id)
        return False

    def _on_part_finished(self, finished: Any, out: StagedStepOutput) -> None:
        part = self._parts.get(finished.job_id)
        assert part is not None, f"manager finished unknown job {finished.job_id}"
        job = self._jobs[part.base_job_id]
        job.outstanding.discard(part.part_id)
        if not part.is_store:
            job.finished_parts.append(part.part_id)
        if part.is_store:
            # The save no longer reads the rows, success or not.
            self._release(part)
        elif finished.success and not job.failed:
            self.stats["load_landed_blocks"] += len(part.keys)
            self.stats["load_seconds"] += self._clock() - part.launched_at
            if self._load_detail:
                part.landed_at = self._clock()
                self._loads_launched -= 1
                self._lat_s.append(part.landed_at - part.launched_at)
            part.state = "unpacking"
            assert part.rows is not None
            if self._channel is not None:
                # The job finishes only once every rank's unpack retired.
                job.outstanding.add(part.part_id)
                # Packs this step shipped so far use their blocks now.
                self._note_out_packs(out)
                seq = self._channel.post(
                    part.part_id,
                    part.gate,
                    part.rows,
                    part.device_block_ids,
                    early_gate=self._early_gate(part),
                )
                if seq is not None:
                    part.channel_seq = seq
                    self._channel_parts.append(part)
                    self.stats["channel_unpack_parts"] += 1
                    return
                self.stats["channel_fallback_parts"] += 1
            out.unpacks[part.part_id] = (list(part.rows), list(part.device_block_ids))
        else:
            # Nothing reads a failed part's rows; every transfer into them
            # resolved before the manager reported it.
            if self._load_detail and not part.is_store and part.launched_at:
                self._loads_launched -= 1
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
            # Exclusive restore: every rank's unpack retired (or the job
            # failed), so the host copy of a landed part only duplicates HBM.
            # With selective exclusive restore, DLF-marked loads keep their
            # host copy in DRAM (`excl_keep`).
            resolve = getattr(self._manager, "excl_resolve", None)
            if resolve is not None:
                keep_fn = (
                    getattr(self._manager, "excl_keep", None)
                    if job.skip_excl_restore and not job.failed
                    else None
                )
                for part_id in job.finished_parts:
                    if keep_fn is not None:
                        keep_fn(part_id)
                    else:
                        resolve(part_id, not job.failed)

    def _store_room(self, urgent: bool = False) -> int:
        """Rows a store may take now: the free rows, capped so stores never
        hold more than `num_rows - load_rows`. An urgent or rescue pack
        (`urgent`) may go `urgent_borrow_load_rows` past that cap."""
        free = self.rows.num_free
        if not self.load_rows:
            return free
        cap = self.rows.num_rows - self.load_rows - self._store_held
        if urgent:
            cap += self.urgent_borrow_load_rows
        return max(0, min(free, cap))

    def _take(
        self, n: int, *, is_store: bool, urgent: bool = False
    ) -> list[int] | None:
        if is_store and n > self._store_room(urgent=urgent):
            return None
        if is_store and urgent and self.urgent_borrow_load_rows:
            over = n - max(0, self._store_room())
            if over > 0:
                self.stats["store_urgent_borrowed_rows"] += over
        rows = self.rows.take(n)
        if rows is not None:
            if is_store:
                self._store_held += n
            else:
                self._load_held += n
        return rows

    def _release(self, part: _Part) -> None:
        if part.rows is not None:
            self.rows.give(part.rows)
            if part.is_store:
                self._store_held -= len(part.rows)
            else:
                self._load_held -= len(part.rows)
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
        """Unpacks retired on `count` more ranks; free fully retired rows.

        With `staging_same_step_ack` a rank acks in the output of the step
        whose forward its unpack precedes; that output reaches this point only
        once every stage has finished that forward, so the unpack has executed
        on every rank (`TPURaidenOffloadingConnector._run_staging`)."""
        for part_id, count in unpacked.items():
            part = self._parts.get(part_id)
            if part is None or part.state != "unpacking":
                continue
            part.acks += count
            assert part.acks <= self._num_workers
            if part.acks == self._num_workers:
                self._release_unpacked(part, self._carry)

    def _release_unpacked(self, part: _Part, out: StagedStepOutput) -> None:
        """Every rank's unpack of `part` retired: free its rows; with the side
        channel the part was kept outstanding, so its job may finish now."""
        if self._load_detail and part.landed_at:
            self._unpack_s.append(self._clock() - part.landed_at)
        self._release(part)
        if self._channel is not None:
            job = self._jobs[part.base_job_id]
            job.outstanding.discard(part.part_id)
            self._maybe_finish(job, out)

    def poll_channel(self, out: StagedStepOutput) -> int:
        """staging_side_channel: release the posted parts every worker acked
        (in seq order); finished jobs go to `out`. Returns parts released."""
        parts = self._channel_parts
        if not parts:
            return 0
        acked = self._channel.min_acked()
        released = 0
        while parts and parts[0].channel_seq <= acked:
            self._release_unpacked(parts.popleft(), out)
            released += 1
        return released

    def has_pending_work(self) -> bool:
        c = self._carry
        return bool(
            self._parts
            or self._jobs
            or c.unpacks
            or c.finished_store_job_ids
            or c.finished_load_jobs
        )
