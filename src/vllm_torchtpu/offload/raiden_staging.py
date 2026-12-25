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
import time
from collections import Counter, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import jax

from vllm_torchtpu.kernels.staging_dma import (
    DMA_LANES as _DMA_LANES,
)
from vllm_torchtpu.kernels.staging_dma import (
    DMA_UNIT_BYTES as _DMA_UNIT_BYTES,
)
from vllm_torchtpu.kernels.staging_dma import (
    DmaCopy,
    make_dma_programs,
    plan_dma_copies,
)
from vllm_torchtpu.kernels.staging_dma import (
    dma_page_form as _dma_page_form,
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
# kv_connector_extra_config key: refill load rows as soon as rows come back
# and unpack landed loads before the step's forward (`StagedTransferScheduler`
# `eager_load_refill`). false or absent: off.
EAGER_LOAD_REFILL_KEY = "eager_load_refill"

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


def parse_eager_load_refill(extra_config: Mapping[str, Any]) -> bool:
    """`kv_connector_extra_config["eager_load_refill"]`: true/false (also
    1/0 and the strings "true"/"false"/"1"/"0"); false when absent."""
    value = extra_config.get(EAGER_LOAD_REFILL_KEY)
    if value is None or value == "":
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str) and value.strip().lower() in ("true", "false", "1", "0"):
        return value.strip().lower() in ("true", "1")
    raise ValueError(f"{EAGER_LOAD_REFILL_KEY} must be true or false, got {value!r}")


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


def draft_layer_page_bytes(kv_cache_specs: Mapping[str, Any]) -> dict[str, int]:
    """Per promoted sliding-window drafter layer, its page bytes."""
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        MLAAttentionSpec,
        SlidingWindowSpec,
    )

    has_mla = any(isinstance(s, MLAAttentionSpec) for s in kv_cache_specs.values())
    if not has_mla:
        return {}
    out: dict[str, int] = {}
    for name, spec in kv_cache_specs.items():
        if (
            isinstance(spec, (FullAttentionSpec, SlidingWindowSpec))
            and not isinstance(spec, MLAAttentionSpec)
            and spec.sliding_window is not None
        ):
            out[name] = int(spec.page_size_bytes)
    return out


def staging_hbm_reserve_bytes(
    vllm_config: Any, kv_cache_specs: Mapping[str, Any]
) -> int:
    """HBM the staging rows take on this worker: 0 when staging is off.

    The rows are allocated after the memory profile, so the KV cache budget
    must leave them free (`TPUModelRunner.post_profile_hbm_reserves`).
    `kv_cache_specs` is the runner's per-layer spec map; the worker checks
    the rows it allocates against the same figure.
    """
    from vllm_torchtpu.offload.draft_swa import (
        DRAFT_OFFLOAD_STAGING_BUFFERS,
        DRAFT_OFFLOAD_STAGING_ROWS,
        parse_draft_kv_swa_cap,
    )

    extra = staging_extra_config(vllm_config)
    if extra is None:
        return 0
    rows = parse_staging_blocks(extra)
    draft_swa_cap = parse_draft_kv_swa_cap(extra)
    if not rows and not draft_swa_cap:
        return 0
    skip = draft_swa_cap or str(extra.get("skip_draft_kv", "")).strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    total = 0
    if rows:
        pages = staged_layer_page_bytes(kv_cache_specs, skip)
        if pages:
            total += rows * padded_row_bytes(sum(pages.values()))
    if draft_swa_cap:
        draft_pages = draft_layer_page_bytes(kv_cache_specs)
        if draft_pages:
            total += (
                2
                * DRAFT_OFFLOAD_STAGING_BUFFERS
                * DRAFT_OFFLOAD_STAGING_ROWS
                * padded_row_bytes(sum(draft_pages.values()))
            )
    return total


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
    vllm_config: Any, kv_cache_spec: Mapping[str, Any]
) -> int:
    """`staging_hbm_reserve_bytes` from the runner's `get_kv_cache_spec()`
    map, whose group specs are flattened to their per-layer leaves here."""
    if staging_extra_config(vllm_config) is None:
        return 0
    return staging_hbm_reserve_bytes(
        vllm_config, flatten_runner_kv_cache_specs(kv_cache_spec)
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

    def split(self, num_blocks: int) -> int:
        assert self.shape[0] % num_blocks == 0, (self.shape, num_blocks)
        return self.shape[0] // num_blocks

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
    # (`TPU_RAIDEN_STAGING_WIDE_PAGE_DMA`). Off: such a page has no DMA form
    # and the layout falls back to XLA.
    wide_pages: bool = False
    # With `dma`: slice each leftover narrow page into `512 // width`
    # contiguous strips instead of one-unit rows
    # (`TPU_RAIDEN_STAGING_CONTIGUOUS_LEFTOVER_DMA`).
    contiguous_leftover: bool = False

    def __post_init__(self) -> None:
        if self.rows <= 0:
            raise ValueError(f"staging needs at least one row, got {self.rows}")
        if not self.pools:
            raise ValueError("staging needs at least one KV array")
        for pool in self.pools:
            if pool.shape[0] % self.num_blocks:
                raise ValueError(
                    f"KV array of shape {pool.shape} does not hold whole "
                    f"blocks of {self.num_blocks}"
                )

    @functools.cached_property
    def page_bytes(self) -> tuple[int, ...]:
        return tuple(pool.page_bytes(self.num_blocks) for pool in self.pools)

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
        """Bytes of one staging row: the pages plus tile padding."""
        return padded_row_bytes(self.payload_bytes)

    @property
    def staging_shape(self) -> tuple[int, ...]:
        if self.dma:
            return (self.rows, self.row_bytes // _DMA_UNIT_BYTES, 4, _DMA_LANES)
        return (self.rows, self.row_bytes // STAGING_LANES, STAGING_LANES)

    def signature(self) -> str:
        """Short stable digest of the geometry (op names, logs)."""
        fields = (self.num_blocks, self.rows, [(p.shape, p.dtype) for p in self.pools])
        if self.dma:
            fields += ("dma",)
            if self.wide_pages:
                fields += ("wide",)
            if self.contiguous_leftover:
                fields += ("contig_leftover",)
        material = repr(fields)
        return hashlib.sha256(material.encode()).hexdigest()[:12]

    @functools.cached_property
    def dma_plan(self) -> tuple[DmaCopy, ...] | None:
        """Where each array's page goes in a row of `[units, 4, 512]` int8
        (`plan_dma_copies`); None when some array has no placement or the
        placed pages overflow the row."""
        return plan_dma_copies(
            self.pools,
            self.num_blocks,
            self.row_bytes,
            wide=self.wide_pages,
            contiguous_leftover=self.contiguous_leftover,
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
    """`(staging, pools, blocks, rows) -> staging'`: row `rows[i]` of the
    staging buffer gets every page of block `blocks[i]`, in layout order."""
    import jax.numpy as jnp

    def pack(staging, pools, blocks, rows):
        n = blocks.shape[0]
        parts = []
        for pool, geom in zip(pools, layout.pools):
            split = geom.split(layout.num_blocks)
            parts.append(_to_bytes(pool[_expand(blocks, split)], n))
        pad = layout.row_bytes - layout.payload_bytes
        if pad:
            parts.append(jnp.zeros((n, pad), jnp.int8))
        data = jnp.concatenate(parts, axis=1).reshape((n,) + layout.staging_shape[1:])
        return staging.at[rows].set(data)

    return pack


def make_unpack_fn(layout: StagingLayout) -> Callable:
    """`(pools, staging, rows, blocks) -> pools'`: block `blocks[i]` of every
    array gets its page back from staging row `rows[i]`."""

    def unpack(pools, staging, rows, blocks):
        n = rows.shape[0]
        data = staging[rows].reshape(n, layout.row_bytes)
        out = []
        for pool, geom, off, page in zip(
            pools, layout.pools, layout.offsets, layout.page_bytes
        ):
            split = geom.split(layout.num_blocks)
            vals = _from_bytes(data[:, off : off + page], n, geom, split)
            idx = _expand(blocks, split)
            out.append(pool.at[idx].set(vals))
        return out

    return unpack


# -- worker side: the staging buffer and its torch_tpu programs ----------------


def _torch_dtype_name(dtype: torch.dtype) -> str:
    """The JAX dtype name of a torch dtype (`torch.float8_e4m3fn` ->
    `float8_e4m3fn`)."""
    return str(dtype).removeprefix("torch.")


def _geometry_kind_list(geoms, num_blocks: int, wide: bool = False) -> list[str]:
    """Per array: its page shape/dtype and DMA form (or 'no DMA form')."""
    out = []
    for g in geoms:
        form = _dma_page_form(g, num_blocks, wide)
        tag = f"{form[0]}/w{form[2]}" if form else "no DMA form"
        out.append(f"{tuple(g.shape[1:])} {g.dtype} {tag}")
    return out


def _geometry_kinds(geoms, num_blocks: int, wide: bool = False) -> str:
    """'count x kind' per distinct array geometry, for the init log line."""
    c = collections.Counter(_geometry_kind_list(geoms, num_blocks, wide))
    return ", ".join(f"{n} x {k}" for k, n in c.items())


def stage3_wire_dma() -> bool:
    """Whether `TPU_RAIDEN_STAGE3_WIRE_DMA` is enabled."""
    from vllm_torchtpu import envs

    return envs.TPU_RAIDEN_STAGE3_WIRE_DMA


def layout_from_tensors(
    pools: Sequence[torch.Tensor],
    num_blocks: int,
    rows: int,
    dma: bool | None = None,
    wide: bool | None = None,
    contiguous_leftover: bool | None = None,
) -> StagingLayout:
    """The staging layout of `pools`; `dma` (default TPU_RAIDEN_STAGING_DMA)
    falls back to the XLA layout when the arrays have no DMA placement.
    `wide` (default TPU_RAIDEN_STAGING_WIDE_PAGE_DMA) lets 1-byte pages
    wider than 512 lanes take the DMA path. `contiguous_leftover` (default
    TPU_RAIDEN_STAGING_CONTIGUOUS_LEFTOVER_DMA) emits leftover narrow pages
    as contiguous lane strips."""
    geoms = tuple(
        PoolGeometry(
            shape=tuple(int(d) for d in pool.shape),
            dtype=_torch_dtype_name(pool.dtype),
            itemsize=pool.element_size(),
        )
        for pool in pools
    )
    if dma is None:
        from vllm_torchtpu import envs

        dma = envs.TPU_RAIDEN_STAGING_DMA
    if wide is None:
        from vllm_torchtpu import envs

        wide = envs.TPU_RAIDEN_STAGING_WIDE_PAGE_DMA
    if contiguous_leftover is None:
        from vllm_torchtpu import envs

        contiguous_leftover = envs.TPU_RAIDEN_STAGING_CONTIGUOUS_LEFTOVER_DMA
    kinds = _geometry_kinds(geoms, num_blocks, wide)
    if not dma:
        logger.info(
            "Raiden staging path: XLA (TPU_RAIDEN_STAGING_DMA off); %d KV arrays: %s",
            len(geoms),
            kinds,
        )
    else:
        layout = StagingLayout(
            num_blocks=num_blocks,
            rows=rows,
            pools=geoms,
            dma=True,
            wide_pages=wide,
            contiguous_leftover=contiguous_leftover,
        )
        plan = layout.dma_plan
        if plan is not None:
            units = max(c.unit + c.units for c in plan)
            logger.info(
                "Raiden staging path: DMA (TPU_RAIDEN_STAGING_DMA=1), %d page DMAs "
                "per block, %d of %d row units; %d KV arrays: %s",
                len(plan),
                units,
                layout.row_bytes // _DMA_UNIT_BYTES,
                len(geoms),
                kinds,
            )
            return layout
        bad = sorted(
            {
                k
                for k in _geometry_kind_list(geoms, num_blocks, wide)
                if "no DMA form" in k
            }
        )
        reason = (
            f"no DMA form for {bad}"
            if bad
            else f"pages overflow the {layout.row_bytes}-byte row"
        )
        logger.warning(
            "Raiden staging path: XLA FALLBACK although TPU_RAIDEN_STAGING_DMA=1 "
            "(%s); %d KV arrays: %s",
            reason,
            len(geoms),
            kinds,
        )
    return StagingLayout(num_blocks=num_blocks, rows=rows, pools=geoms)


def _build_staging_fx(
    op_target: Any,
    *,
    num_pools: int,
    is_pack: bool,
    has_num_valid: bool,
) -> Any:
    """Build a 1-op FX GraphModule invoking a staging jax_op OpOverload."""
    import operator

    import torch.fx

    graph = torch.fx.Graph()
    if is_pack:
        staging = graph.placeholder("staging")
        pools = [graph.placeholder(f"pool_{i}") for i in range(num_pools)]
        blocks = graph.placeholder("blocks")
        rows = graph.placeholder("rows")
        op_args = (
            (staging, pools, blocks, rows, graph.placeholder("num_valid"))
            if has_num_valid
            else (staging, pools, blocks, rows)
        )
        res = graph.call_function(op_target, op_args)
        new_staging = graph.call_function(operator.getitem, (res, 0))
        marker = graph.call_function(operator.getitem, (res, 1))
        graph.output((new_staging, marker))
    else:
        pools = [graph.placeholder(f"pool_{i}") for i in range(num_pools)]
        staging = graph.placeholder("staging")
        rows = graph.placeholder("rows")
        blocks = graph.placeholder("blocks")
        op_args = (
            (pools, staging, rows, blocks, graph.placeholder("num_valid"))
            if has_num_valid
            else (pools, staging, rows, blocks)
        )
        res = graph.call_function(op_target, op_args)
        new_pools = graph.call_function(operator.getitem, (res, 0))
        pool_outs = [
            graph.call_function(operator.getitem, (new_pools, i))
            for i in range(num_pools)
        ]
        marker = graph.call_function(operator.getitem, (res, 1))
        graph.output((*pool_outs, marker))
    graph.lint()
    return torch.fx.GraphModule({}, graph)


def _make_static_runners(
    pack_op: Any,
    unpack_op: Any,
    *,
    tag: str,
    num_pools: int,
    has_num_valid: bool,
) -> tuple[Callable[..., Any], Callable[..., Any]]:
    """Compile staging pack/unpack directly via StaticCompiler per bucket.

    Bypasses per-call TorchDynamo pool-list and storage-offset guards plus
    AOTAutograd wrapper overhead while preserving the jax_op donation and
    per-tensor ``copy_`` writeback contract.
    """
    from torch_tpu._internal.compile.compiler import StaticCompiler

    compiler = StaticCompiler()
    pack_execs: dict[int, Any] = {}
    unpack_execs: dict[int, Any] = {}

    def run_pack(staging, pools, blocks, rows, num_valid=None):
        if len(pools) != num_pools:
            raise ValueError(f"expected {num_pools} staging pools, got {len(pools)}")
        if has_num_valid != (num_valid is not None):
            raise TypeError("num_valid must be provided iff layout.dma is enabled")
        bucket = int(blocks.shape[0])
        flat_args = (
            (staging, *pools, blocks, rows, num_valid)
            if has_num_valid
            else (staging, *pools, blocks, rows)
        )
        exe = pack_execs.get(bucket)
        first_compile = exe is None
        if first_compile:
            gm = _build_staging_fx(
                pack_op._opoverload,
                num_pools=num_pools,
                is_pack=True,
                has_num_valid=has_num_valid,
            )
            exe = compiler(
                gm,
                flat_args,
                is_fwd=True,
                module_name=f"raiden_staging_pack_{tag}_n{bucket}",
            )
        outs = exe(*flat_args)
        if first_compile:
            if len(outs) != 2:
                raise RuntimeError(
                    f"raiden staging pack expected 2 outputs, got {len(outs)}"
                )
            pack_execs[bucket] = exe
        new_staging, marker = outs
        staging.copy_(new_staging)
        return marker

    def run_unpack(pools, staging, rows, blocks, num_valid=None):
        if len(pools) != num_pools:
            raise ValueError(f"expected {num_pools} staging pools, got {len(pools)}")
        if has_num_valid != (num_valid is not None):
            raise TypeError("num_valid must be provided iff layout.dma is enabled")
        bucket = int(rows.shape[0])
        flat_args = (
            (*pools, staging, rows, blocks, num_valid)
            if has_num_valid
            else (*pools, staging, rows, blocks)
        )
        exe = unpack_execs.get(bucket)
        first_compile = exe is None
        if first_compile:
            gm = _build_staging_fx(
                unpack_op._opoverload,
                num_pools=num_pools,
                is_pack=False,
                has_num_valid=has_num_valid,
            )
            exe = compiler(
                gm,
                flat_args,
                is_fwd=True,
                module_name=f"raiden_staging_unpack_{tag}_n{bucket}",
            )
        outs = exe(*flat_args)
        if first_compile:
            if len(outs) != num_pools + 1:
                raise RuntimeError(
                    f"raiden staging unpack expected {num_pools + 1} outputs, "
                    f"got {len(outs)}"
                )
            unpack_execs[bucket] = exe
        for pool, new_pool in zip(pools, outs[:-1]):
            pool.copy_(new_pool)
        return outs[-1]

    return run_pack, run_unpack


def _require_full_contiguous_storage(name: str, tensor: torch.Tensor) -> None:
    storage_bytes = tensor.untyped_storage().nbytes()
    if (
        not tensor.is_contiguous()
        or tensor.storage_offset() != 0
        or tensor.numel() * tensor.element_size() != storage_bytes
    ):
        raise ValueError(
            f"{name} must be contiguous with storage_offset 0 and own its "
            f"storage; got shape {tuple(tensor.shape)}, "
            f"offset {tensor.storage_offset()}, storage {storage_bytes} bytes"
        )


@functools.cache
def _device_programs(
    layout: StagingLayout,
) -> tuple[Callable[..., Any], Callable[..., Any]]:
    """The compiled pack and unpack of one layout (torch_tpu only)."""
    from torch_tpu._internal import pallas

    num_pools = len(layout.pools)
    if layout.dma:
        pack_fn, unpack_fn = make_dma_programs(layout)
        tag = layout.signature()

        def _pack_dma(
            staging: jax.Array,
            pools: list[jax.Array],
            blocks: jax.Array,
            rows: jax.Array,
            num_valid: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            return pack_fn(staging, pools, blocks, rows, num_valid), rows[0]

        def _unpack_dma(
            pools: list[jax.Array],
            staging: jax.Array,
            rows: jax.Array,
            blocks: jax.Array,
            num_valid: jax.Array,
        ) -> tuple[list[jax.Array], jax.Array]:
            return unpack_fn(pools, staging, rows, blocks, num_valid), blocks[0]

        pack_op = pallas.jax_op(
            f"pallas::raiden_staging_pack_{tag}", _pack_dma, donate_argnums=(0,)
        )
        unpack_op = pallas.jax_op(
            f"pallas::raiden_staging_unpack_{tag}", _unpack_dma, donate_argnums=(0,)
        )
        return _make_static_runners(
            pack_op,
            unpack_op,
            tag=tag,
            num_pools=num_pools,
            has_num_valid=True,
        )

    pack_fn = make_pack_fn(layout)
    unpack_fn = make_unpack_fn(layout)
    tag = layout.signature()

    def _pack(
        staging: jax.Array, pools: list[jax.Array], blocks: jax.Array, rows: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return pack_fn(staging, pools, blocks, rows), rows[0]

    def _unpack(
        pools: list[jax.Array], staging: jax.Array, rows: jax.Array, blocks: jax.Array
    ) -> tuple[list[jax.Array], jax.Array]:
        return unpack_fn(pools, staging, rows, blocks), blocks[0]

    pack_op = pallas.jax_op(
        f"pallas::raiden_staging_pack_{tag}", _pack, donate_argnums=(0,)
    )
    unpack_op = pallas.jax_op(
        f"pallas::raiden_staging_unpack_{tag}", _unpack, donate_argnums=(0,)
    )
    return _make_static_runners(
        pack_op,
        unpack_op,
        tag=tag,
        num_pools=num_pools,
        has_num_valid=False,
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
        dma: bool | None = None,
        tensor: torch.Tensor | None = None,
        wide: bool | None = None,
        contiguous_leftover: bool | None = None,
    ):
        import torch

        # `dma`: None follows TPU_RAIDEN_STAGING_DMA, `wide`: None follows
        # TPU_RAIDEN_STAGING_WIDE_PAGE_DMA (`layout_from_tensors`).
        self.layout = layout_from_tensors(
            pools,
            num_blocks,
            rows,
            dma=dma,
            wide=wide,
            contiguous_leftover=contiguous_leftover,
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
        if device.type != "cpu" and programs is None:
            _require_full_contiguous_storage("staging tensor", self.tensor)
            for idx, pool in enumerate(self.pools):
                _require_full_contiguous_storage(f"staging pool[{idx}]", pool)
        self._programs = programs or _device_programs
        # Cached device scalar tensors `[count]` (int32) for DMA `num_valid`,
        # uploaded once with a blocking copy so no temporary CPU buffer is ever
        # read asynchronously after returning.
        self._valid_count_tensors: dict[int, torch.Tensor] = {}

    @property
    def row_bytes(self) -> int:
        return self.layout.row_bytes

    def _indices(self, values: list[int]) -> torch.Tensor:
        import torch

        return torch.tensor(values, dtype=torch.int32).to(
            self.device, non_blocking=True
        )

    def _valid_count_tensor(self, count: int) -> torch.Tensor:
        t = self._valid_count_tensors.get(count)
        if t is None:
            import torch

            t = torch.tensor([count], dtype=torch.int32).to(self.device)
            self._valid_count_tensors[count] = t
        return t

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

        run_pack, _ = self._programs(self.layout)
        chunk = self.max_chunk_pairs
        with torch.no_grad():
            for start in range(0, len(blocks), chunk):
                chunk_blocks = blocks[start : start + chunk]
                chunk_rows = rows[start : start + chunk]
                blocks_p, rows_p = pad_pairs(chunk_blocks, chunk_rows)
                if self.layout.dma:
                    run_pack(
                        self.tensor,
                        self.pools,
                        self._indices(blocks_p),
                        self._indices(rows_p),
                        self._valid_count_tensor(len(chunk_blocks)),
                    )
                else:
                    run_pack(
                        self.tensor,
                        self.pools,
                        self._indices(blocks_p),
                        self._indices(rows_p),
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
            chunk_rows = rows[start : start + chunk]
            chunk_blocks = blocks[start : start + chunk]
            rows_p, blocks_p = pad_pairs(chunk_rows, chunk_blocks)
            self._run_unpack(rows_p, blocks_p, num_valid=len(chunk_rows))

    def _run_unpack(
        self, rows: list[int], blocks: list[int], *, num_valid: int | None = None
    ) -> None:
        import torch

        _, run_unpack = self._programs(self.layout)
        with torch.no_grad():
            if self.layout.dma:
                valid = len(rows) if num_valid is None else num_valid
                run_unpack(
                    self.pools,
                    self.tensor,
                    self._indices(rows),
                    self._indices(blocks),
                    self._valid_count_tensor(valid),
                )
            else:
                run_unpack(
                    self.pools,
                    self.tensor,
                    self._indices(rows),
                    self._indices(blocks),
                )

    def precompile(self, *, max_pairs: int | None = None) -> None:
        """Compiles every bucket while the caches are quiescent.

        Packs block 0 into rows `0..k-1`, then unpacks those rows into block
        0: the unpack writes back the bytes the pack just read, so no cache
        content changes. Caps compiled buckets at
        `min(self.layout.rows, self.max_chunk_pairs)` (and `max_pairs` when
        given) so precompile matches the chunked `pack`/`unpack` bucket set.
        """
        cap = min(self.layout.rows, self.max_chunk_pairs)
        if max_pairs is not None:
            cap = min(cap, _require_positive_int("max_pairs", max_pairs))
        if self.layout.dma:
            for count in range(1, cap + 1):
                self._valid_count_tensor(count)
        for n in bucket_lengths(cap):
            k = min(n, cap)
            self.pack([0] * k, list(range(k)))
            rows, blocks = pad_pairs(list(range(k)), [0] * k)
            self._run_unpack(rows, blocks, num_valid=k)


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
    # Loads only: peer/storage slices owned by this part's keys (None for legacy
    # callers omitting `remote_slices`).
    remote_slices: dict[OffloadKey, Mapping[bytes, object]] | None = None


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
        store_reserve: int = 0,
        rescue_split: bool = False,
        load_stats_interval_s: float = 0.0,
        load_rows: int = 0,
        eager_load_refill: bool = False,
    ):
        validate_load_rows(load_rows, num_rows)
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
        # Rows held by store parts and by load parts (scheduler takes only).
        self._store_held = 0
        self._load_held = 0
        # eager_load_refill: `refill` polls and launches queued loads between
        # steps; what it produces for the workers waits here for `step`.
        self.eager_load_refill = eager_load_refill
        self._carry = StagedStepOutput()
        # Rows loads leave free for stores (TPU_RAIDEN_STAGING_STORE_RESERVE):
        # a write-back store whose blocks are about to be reallocated needs
        # rows at once. Never so many that a full load part cannot start.
        self.store_reserve = max(0, min(store_reserve, num_rows - self.max_part_rows))
        # TPU_RAIDEN_STAGED_RESCUE_SPLIT: a flush rescue packs only the
        # reallocated blocks of a queued part (the rest stays queued), and with
        # fewer free rows than that packs what fits and cancels only the rest.
        self.rescue_split = rescue_split
        self._next_part_id = _PART_ID_BASE
        self._parts: dict[int, _Part] = {}
        self._jobs: dict[int, _BaseJob] = {}
        self._load_queue: deque[int] = deque()
        self._store_queue: deque[int] = deque()
        # Refcount of remote/storage sub-hashes currently waiting in `_load_queue`.
        self._queued_remote_counts: Counter[bytes] = Counter()
        # Unpinned loads: failed by the manager at once, no rows needed.
        self._unpinned: list[_Part] = []

    def is_remote_sub_hash_queued(self, sub_hash: bytes) -> bool:
        """Whether `sub_hash` belongs to a queued remote/storage load part."""
        return self._queued_remote_counts.get(sub_hash, 0) > 0

    def _track_queued_remote(self, part: _Part) -> None:
        if not part.remote_slices:
            return
        for sub_map in part.remote_slices.values():
            for sub_hash in sub_map:
                self._queued_remote_counts[sub_hash] += 1

    def _untrack_queued_remote(self, part: _Part) -> None:
        if not part.remote_slices:
            return
        for sub_map in part.remote_slices.values():
            for sub_hash in sub_map:
                remaining = self._queued_remote_counts.get(sub_hash, 0) - 1
                if remaining > 0:
                    self._queued_remote_counts[sub_hash] = remaining
                else:
                    self._queued_remote_counts.pop(sub_hash, None)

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
        nothing queued, when the rows do not fit: the caller cancels it."""
        parts = self._split(job_id, True, keys, device_block_ids)
        need = sum(len(p.keys) for p in parts)
        if need > self._store_room():
            for part in parts:
                del self._parts[part.part_id]
            self.stats["store_urgent_no_rows"] += 1
            return False
        job = _BaseJob(job_id=job_id, is_store=True)
        self._jobs[job_id] = job
        for part in parts:
            rows = self._take(len(part.keys), is_store=True)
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
        remote_slices: Mapping[OffloadKey, Mapping[bytes, object]] | None = None,
    ) -> None:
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
        now = self._clock() if self._load_detail else 0.0
        for part in self._split(job_id, False, keys, device_block_ids):
            part.queued_at = now
            if remote_slices is not None:
                part.remote_slices = {
                    k: remote_slices[k] for k in part.keys if k in remote_slices
                }
            self._track_queued_remote(part)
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
        rows = self._take(len(part.keys), is_store=True)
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
        n = min(len(hit), self._store_room())
        take, lost = hit[:n], hit[n:]
        if take:
            rows = self._take(n, is_store=True)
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
        self._ship_carry(out)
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
        for finished in self._manager.poll_finished_jobs():
            self._on_part_finished(finished, out)
        # Rows freed by failures above may let more start this step.
        self._pump(out)
        self.maybe_log()

    def refill(self) -> None:
        """`eager_load_refill`: between two steps' metadata (the connector
        calls this right after the workers' acks gave rows back), collect
        finished transfers and launch the queued loads that now fit.

        Only loads launch here: a load goes straight to the manager, while a
        store's pack must ship in a step's metadata, and `flush` takes a
        fencing part's pack as already shipped. Unpacks and finished jobs
        found here wait in `_carry` for the next `step`, the next point the
        workers can be told anything. Off: a no-op."""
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
            "%d cancelled parts; %d/%d staging rows free",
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
                return True
            self._load_queue.popleft()
            self._untrack_queued_remote(part)
            part.rows = rows
            part.state = "launched"
            part.launched_at = self._clock()
            if self._load_detail:
                self._loads_launched += 1
                self._qwait_s.append(part.launched_at - part.queued_at)
            self.stats["load_parts"] += 1
            self.stats["load_blocks"] += len(part.keys)
            job = self._jobs[part.base_job_id]
            if part.remote_slices is not None:
                self._manager.submit_load_job(
                    part.part_id,
                    part.keys,
                    rows,
                    job.req_id,
                    remote_slices=part.remote_slices,
                )
            else:
                self._manager.submit_load_job(part.part_id, part.keys, rows, job.req_id)
        return False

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
            self.stats["load_seconds"] += self._clock() - part.launched_at
            if self._load_detail:
                part.landed_at = self._clock()
                self._loads_launched -= 1
                self._lat_s.append(part.landed_at - part.launched_at)
            part.state = "unpacking"
            assert part.rows is not None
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
            self._untrack_queued_remote(part)
            job.outstanding.discard(part_id)
            del self._parts[part_id]
            if part.remote_slices is not None:
                self._manager.abandon_load(part.keys, remote_slices=part.remote_slices)
            else:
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

    def _store_room(self) -> int:
        """Rows a store may take now: the free rows, capped so stores never
        hold more than `num_rows - load_rows` (urgent and rescue packs too)."""
        free = self.rows.num_free
        if not self.load_rows:
            return free
        return max(0, min(free, self.rows.num_rows - self.load_rows - self._store_held))

    def _take(self, n: int, *, is_store: bool) -> list[int] | None:
        if is_store and n > self._store_room():
            return None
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
        """Unpacks retired on `count` more ranks; free fully retired rows."""
        for part_id, count in unpacked.items():
            part = self._parts.get(part_id)
            if part is None or part.state != "unpacking":
                continue
            part.acks += count
            assert part.acks <= self._num_workers
            if part.acks == self._num_workers:
                if self._load_detail and part.landed_at:
                    self._unpack_s.append(self._clock() - part.landed_at)
                self._release(part)

    def has_pending_work(self) -> bool:
        c = self._carry
        return bool(
            self._parts
            or self._jobs
            or c.unpacks
            or c.finished_store_job_ids
            or c.finished_load_jobs
        )
