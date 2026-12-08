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

from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    import torch
    from vllm.v1.kv_offload.base import OffloadKey

logger = init_logger(__name__)

# kv_connector_extra_config key: staging rows per rank (0 or absent: off).
STAGING_BLOCKS_KEY = "staging_blocks"

# A staging row is `(row_bytes // _LANES, _LANES)` int8. Rows are padded to a
# whole number of (32, 128) int8 tiles, so the row is exactly its physical
# bytes and dim 0 is the outermost physical dimension, as Raiden requires
# for block offsetting.
_LANES = 128
_ROW_ALIGN_BYTES = 32 * _LANES

# Pair counts of the compiled pack/unpack programs: 8, 32, 128, ...
_BUCKET_MIN = 8
_BUCKET_GROWTH = 4

# Internal ids of the staged parts handed to the manager; above any base job
# id (vLLM counts those from 0).
_PART_ID_BASE = 1 << 48


def parse_staging_blocks(extra_config: Mapping[str, Any]) -> int:
    """`kv_connector_extra_config["staging_blocks"]`: rows, 0 when off.
    Absent from the config: TPU_RAIDEN_STAGING_BLOCKS."""
    value = extra_config.get(STAGING_BLOCKS_KEY)
    if value is None or value == "":
        from vllm_torchtpu import envs

        value = envs.TPU_RAIDEN_STAGING_BLOCKS
        if not value:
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


def padded_row_bytes(payload_bytes: int) -> int:
    """A staging row holding `payload_bytes` of pages, tile-padded."""
    return -(-payload_bytes // _ROW_ALIGN_BYTES) * _ROW_ALIGN_BYTES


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
    skip = str(extra.get("skip_draft_kv", "")).strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    pages = staged_layer_page_bytes(kv_cache_specs, skip)
    return rows * padded_row_bytes(sum(pages.values()))


def runner_staging_hbm_reserve_bytes(
    vllm_config: Any, kv_cache_spec: Mapping[str, Any]
) -> int:
    """`staging_hbm_reserve_bytes` from the runner's `get_kv_cache_spec()`
    map, whose group specs are flattened to their per-layer leaves here."""
    if staging_extra_config(vllm_config) is None:
        return 0
    from vllm_torchtpu.offload.raiden_store import iter_leaf_kv_cache_specs

    leaves: dict[str, Any] = {}
    for name, spec in kv_cache_spec.items():
        nested = getattr(spec, "kv_cache_specs", None)
        if nested:
            leaves.update(nested)
        else:
            leaves[name] = next(iter_leaf_kv_cache_specs(spec))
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
    # Where each entry of `pools` lives: (base array index, row), row -1 = the
    # base itself. Empty: every pool is its own base. A row of a layer-major
    # stack [L, NB, ...] (TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK) is a member
    # whose geometry is the row's [NB, ...]; the programs take the bases.
    members: tuple[tuple[int, int], ...] = ()
    bases: tuple[PoolGeometry, ...] = ()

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
        if bool(self.members) != bool(self.bases) or (
            self.members and len(self.members) != len(self.pools)
        ):
            raise ValueError(
                "staging members and bases go together, one member per pool"
            )
        for geom, (b, r) in zip(self.pools, self.members):
            base = self.bases[b]
            want = base.shape if r < 0 else base.shape[1:]
            if (
                r >= base.shape[0]
                or tuple(want) != tuple(geom.shape)
                or base.dtype != geom.dtype
            ):
                raise ValueError(
                    f"staging member {(b, r)} {geom} is not in base {base}"
                )

    @property
    def member_list(self) -> tuple[tuple[int, int], ...]:
        """(base, row) per pool; row -1 = the whole base."""
        return self.members or tuple((i, -1) for i in range(len(self.pools)))

    @property
    def base_list(self) -> tuple[PoolGeometry, ...]:
        return self.bases or self.pools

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
        return (self.rows, self.row_bytes // _LANES, _LANES)

    def signature(self) -> str:
        """Short stable digest of the geometry (op names, logs)."""
        fields = (self.num_blocks, self.rows, [(p.shape, p.dtype) for p in self.pools])
        if self.dma:
            fields += ("dma",)
        if self.members:
            fields += (self.members, [(p.shape, p.dtype) for p in self.bases])
        material = repr(fields)
        return hashlib.sha256(material.encode()).hexdigest()[:12]

    @functools.cached_property
    def dma_plan(self) -> tuple[DmaCopy, ...] | None:
        """Where each array's page goes in a row of `[units, 4, 512]` int8
        (`plan_dma_copies`); None when some array has no placement or the
        placed pages overflow the row."""
        return plan_dma_copies(self.pools, self.num_blocks, self.row_bytes)


# -- DMA staging (TPU_RAIDEN_STAGING_DMA) ---------------------------------------
#
# A row is `[units, 4, 512]` int8: a unit (4 x 512 bytes) is one sublane tile
# row of the 1-byte KV pages (`[A, 4, 512]` -> A units, `[A, 4, 128]` -> A
# units over a quarter of the lanes) and one 512-lane row of the row's f32
# view (`[S, 128]` 32-bit pages -> S units over a quarter of the lanes). Each
# page then moves by DMAs between equal-shaped windows of the KV array and of
# a VMEM image of the row, and the image by one DMA to/from the staging row
# (no gather, scatter or byte relayout); the row holds the pages' physical
# bytes in its own order, which only the unpack reads back.

_DMA_LANES = 512
_DMA_UNIT_BYTES = 4 * _DMA_LANES
_DMA_QUARTER = 128
_DMA_HALF = 256


@dataclass(frozen=True)
class DmaCopy:
    """One DMA of a page window: rows `[src_row, src_row + units)` of array
    `pool`'s page (`view` "b1": its `[A, 4, w]` 1-byte form; "w4": its
    `[S, 128]` 32-bit form) <-> units `[unit, unit + units)`, lanes
    `[lane, lane + width)` of a staging row (int8, or its f32 view)."""

    pool: int
    view: str
    src_row: int
    units: int
    unit: int
    lane: int
    width: int


def _dma_page_form(geom: PoolGeometry, num_blocks: int) -> tuple[str, int, int] | None:
    """(view, units, width) of one array's page, None without a DMA form."""
    if geom.split(num_blocks) != 1:
        return None
    rest = tuple(geom.shape[1:])
    if geom.itemsize == 1 and len(rest) >= 3 and rest[-2] == 4:
        width = rest[-1]
        if width in (_DMA_LANES, _DMA_HALF, _DMA_QUARTER):
            return "b1", math.prod(rest[:-2]), width
    if geom.itemsize == 4 and len(rest) == 2 and rest[1] == _DMA_QUARTER:
        return "w4", rest[0], _DMA_QUARTER
    return None


def plan_dma_copies(
    pools: Sequence[PoolGeometry], num_blocks: int, row_bytes: int
) -> tuple[DmaCopy, ...] | None:
    """Places every array's page in a row: full-lane pages first, then the
    narrower pages (half-lane: two to a region, quarter-lane: four to a
    region; same view, height and width), then the leftovers of each width
    (fewer than a full region) as one-unit rows, 512 // width to a unit."""
    forms = [_dma_page_form(g, num_blocks) for g in pools]
    if any(f is None for f in forms):
        return None
    copies: list[DmaCopy] = []
    unit = 0
    parts: dict[tuple[str, int, int], list[int]] = {}
    for i, (view, units, width) in enumerate(forms):
        if width == _DMA_LANES:
            copies.append(DmaCopy(i, view, 0, units, unit, 0, width))
            unit += units
        else:
            parts.setdefault((view, units, width), []).append(i)
    # Leftovers (fewer than a full region of a kind): one-unit rows, grouped
    # by width, 512 // width to a unit.
    chunks: dict[int, list[tuple[int, str, int]]] = {}
    for (view, units, width), members in parts.items():
        per = _DMA_LANES // width
        for i in members[len(members) - len(members) % per :]:
            for r in range(units):
                chunks.setdefault(width, []).append((i, view, r))
    for (view, units, width), members in parts.items():
        per = _DMA_LANES // width
        full = len(members) - len(members) % per
        for g in range(0, full, per):
            for lane, i in enumerate(members[g : g + per]):
                copies.append(DmaCopy(i, view, 0, units, unit, lane * width, width))
            unit += units
    for width, items in chunks.items():
        per = _DMA_LANES // width
        for g in range(0, len(items), per):
            for lane, (i, view, r) in enumerate(items[g : g + per]):
                copies.append(DmaCopy(i, view, r, 1, unit, lane * width, width))
            unit += 1
    if unit * _DMA_UNIT_BYTES > row_bytes or row_bytes % _DMA_UNIT_BYTES:
        return None
    return tuple(copies)


def _dma_windows(plan, pool_refs, staging_ref, block, row, members=None, num_blocks=0):
    """(page window, row window) ref pairs of one block / row; `row` None:
    `staging_ref` is one row image `[units, 4, 512]`. `pool_refs` are the base
    arrays; `members[c.pool]` = (base, stack row or -1) (None: pool i is base i)."""
    import jax.numpy as jnp
    from jax.experimental import pallas as pl

    out = []
    stg_f32 = None
    for c in plan:
        b, r = members[c.pool] if members else (c.pool, -1)
        pool = pool_refs[b]
        if c.view == "b1":
            if pool.dtype != jnp.int8:
                pool = pool.bitcast(jnp.int8)
            shape = pool_refs[b].shape if r < 0 else pool_refs[b].shape[1:]
            page_rows = math.prod(shape[1:-2])
            if pool.ndim != 3:
                pool = pool.reshape(-1, 4, pool.shape[-1])
            first = block if r < 0 else r * num_blocks + block
            src = pool.at[pl.ds(first * page_rows + c.src_row, c.units)]
            idx = (pl.ds(c.unit, c.units), slice(None), pl.ds(c.lane, c.width))
            dst = staging_ref.at[idx if row is None else (row, *idx)]
        else:
            if pool.dtype != jnp.float32:
                pool = pool.bitcast(jnp.float32)
            if stg_f32 is None:
                stg_f32 = staging_ref.bitcast(jnp.float32)
            src = (pool.at[block, pl.ds(c.src_row, c.units)] if r < 0
                   else pool.at[r, block, pl.ds(c.src_row, c.units)])
            idx = (pl.ds(c.unit, c.units), 0, pl.ds(c.lane, c.width))
            dst = stg_f32.at[idx if row is None else (row, *idx)]
        out.append((src, dst))
    return out


def make_dma_programs(layout: StagingLayout, interpret: bool = False):
    """`(pack, unpack)` with the signatures of `make_pack_fn` /
    `make_unpack_fn`, as one Pallas kernel each. Pages go through a VMEM image
    of the row: HBM->HBM DMAs of these small-tiled pages run at ~30 GB/s (c64
    b128 pack 10.1 ms), HBM<->VMEM ones near the HBM rate (0.37 ms)."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    plan = layout.dma_plan
    assert plan is not None, "no DMA placement for this staging layout"
    # The kernels take the base arrays (a stack once, not one slice per row).
    members = layout.members or None
    num_pools = len(layout.base_list)

    units = layout.row_bytes // _DMA_UNIT_BYTES

    def body(pack: bool):
        """Pages <-> a VMEM row image (page DMAs), image <-> the staging row
        (one DMA). Step i: free slot i % 2 (pair i - 2's row/page DMAs), fill
        it for pair i, and finish pair i - 1 from the other slot."""

        def kernel(blocks_ref, rows_ref, *refs):
            if pack:
                pools, staging = refs[:num_pools], refs[num_pools + 1]
            else:
                staging, pools = refs[0], refs[num_pools + 1 : 2 * num_pools + 1]
            image, sem_a, sem_b = refs[-3], refs[-2], refs[-1]
            i = pl.program_id(0)
            n = pl.num_programs(0)

            def pages(j):  # page <-> image DMAs of pair j (slot j % 2)
                slot = j % 2
                pairs = _dma_windows(
                    plan, pools, image.at[slot], blocks_ref[j], None, members,
                    layout.num_blocks,
                )
                sem = sem_a.at[slot] if pack else sem_b.at[slot]
                return [
                    pltpu.make_async_copy(*((s, d) if pack else (d, s)), sem)
                    for s, d in pairs
                ]

            def whole(j):  # image <-> staging row DMA of pair j
                slot = j % 2
                img, stg = image.at[slot], staging.at[rows_ref[j]]
                sem = sem_b.at[slot] if pack else sem_a.at[slot]
                return pltpu.make_async_copy(*((img, stg) if pack else (stg, img)), sem)

            first = pages if pack else (lambda j: [whole(j)])
            second = (lambda j: [whole(j)]) if pack else pages

            @pl.when(i >= 2)
            def _():
                for c in second(i - 2):
                    c.wait()

            for c in first(i):
                c.start()

            @pl.when(i >= 1)
            def _():
                for c in first(i - 1):
                    c.wait()
                for c in second(i - 1):
                    c.start()

            @pl.when(i == n - 1)
            def _():
                for c in first(i):
                    c.wait()
                for c in second(i):
                    c.start()

                @pl.when(i >= 1)
                def _():
                    for c in second(i - 1):
                        c.wait()

                for c in second(i):
                    c.wait()

        return kernel

    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    params = pltpu.CompilerParams(
        dimension_semantics=("arbitrary",),
        vmem_limit_bytes=2 * layout.row_bytes + (16 << 20),
    )
    scratch = [
        pltpu.VMEM((2, units, 4, _DMA_LANES), jnp.int8),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((2,)),
    ]

    def pack(staging, pools, blocks, rows):
        n = blocks.shape[0]
        return pl.pallas_call(
            body(True),
            out_shape=jax.ShapeDtypeStruct(staging.shape, staging.dtype),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=2,
                grid=(n,),
                in_specs=[any_spec] * (num_pools + 1),
                out_specs=any_spec,
                scratch_shapes=scratch,
            ),
            input_output_aliases={2 + num_pools: 0},
            compiler_params=params,
            interpret=interpret,
        )(blocks, rows, *pools, staging)

    def unpack(pools, staging, rows, blocks):
        n = rows.shape[0]
        return list(
            pl.pallas_call(
                body(False),
                out_shape=[jax.ShapeDtypeStruct(p.shape, p.dtype) for p in pools],
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=2,
                    grid=(n,),
                    in_specs=[any_spec] * (num_pools + 1),
                    out_specs=[any_spec] * num_pools,
                    scratch_shapes=scratch,
                ),
                input_output_aliases={3 + k: k for k in range(num_pools)},
                compiler_params=params,
                interpret=interpret,
            )(blocks, rows, staging, *pools)
        )

    return pack, unpack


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

    members = layout.member_list

    def pack(staging, pools, blocks, rows):
        n = blocks.shape[0]
        parts = []
        for (b, r), geom in zip(members, layout.pools):
            pool = pools[b] if r < 0 else pools[b][r]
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

    members = layout.member_list

    def unpack(pools, staging, rows, blocks):
        n = rows.shape[0]
        data = staging[rows].reshape(n, layout.row_bytes)
        out = list(pools)
        for (b, r), geom, off, page in zip(
            members, layout.pools, layout.offsets, layout.page_bytes
        ):
            split = geom.split(layout.num_blocks)
            vals = _from_bytes(data[:, off : off + page], n, geom, split)
            idx = _expand(blocks, split)
            out[b] = out[b].at[idx].set(vals) if r < 0 else out[b].at[r, idx].set(vals)
        return out

    return unpack


# -- worker side: the staging buffer and its torch_tpu programs ----------------


def _torch_dtype_name(dtype: torch.dtype) -> str:
    """The JAX dtype name of a torch dtype (`torch.float8_e4m3fn` ->
    `float8_e4m3fn`)."""
    return str(dtype).removeprefix("torch.")


def _geometry_kind_list(geoms, num_blocks: int) -> list[str]:
    """Per array: its page shape/dtype and DMA form (or 'no DMA form')."""
    out = []
    for g in geoms:
        form = _dma_page_form(g, num_blocks)
        tag = f"{form[0]}/w{form[2]}" if form else "no DMA form"
        out.append(f"{tuple(g.shape[1:])} {g.dtype} {tag}")
    return out


def _geometry_kinds(geoms, num_blocks: int) -> str:
    """'count x kind' per distinct array geometry, for the init log line."""
    c = collections.Counter(_geometry_kind_list(geoms, num_blocks))
    return ", ".join(f"{n} x {k}" for k, n in c.items())


class StackRow:
    """Row `row` of a layer-major KV stack `[L, NB, ...]` registered as one KV
    array (TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK): the staging programs take the
    stack itself and address the row inside it."""

    __slots__ = ("stack", "row")

    def __init__(self, stack: torch.Tensor, row: int):
        assert 0 <= row < stack.shape[0], (row, tuple(stack.shape))
        self.stack = stack
        self.row = row

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.stack.shape[1:])

    @property
    def dtype(self) -> torch.dtype:
        return self.stack.dtype

    def element_size(self) -> int:
        return self.stack.element_size()


def _geometry(t) -> PoolGeometry:
    return PoolGeometry(
        shape=tuple(int(d) for d in t.shape),
        dtype=_torch_dtype_name(t.dtype),
        itemsize=t.element_size(),
    )


def resolve_pools(pools: Sequence[Any]):
    """(member geometries, members, base geometries, base tensors) of `pools`
    (tensors and `StackRow`s). Without stack rows, members / bases are empty
    and the base tensors are `pools` (the original one-array-per-pool form)."""
    geoms = tuple(_geometry(p) for p in pools)
    if not any(isinstance(p, StackRow) for p in pools):
        return geoms, (), (), list(pools)
    index: dict[int, int] = {}
    bases: list = []
    members = []
    for p in pools:
        base, row = (p.stack, p.row) if isinstance(p, StackRow) else (p, -1)
        b = index.get(id(base))
        if b is None:
            b = index[id(base)] = len(bases)
            bases.append(base)
        members.append((b, row))
    return geoms, tuple(members), tuple(_geometry(b) for b in bases), bases


def layout_from_tensors(
    pools: Sequence[Any],
    num_blocks: int,
    rows: int,
    dma: bool | None = None,
) -> StagingLayout:
    """The staging layout of `pools` (tensors, or `StackRow`s of KV stacks);
    `dma` (default TPU_RAIDEN_STAGING_DMA) falls back to the XLA layout when
    the arrays have no DMA placement."""
    geoms, members, bases, _ = resolve_pools(pools)
    if dma is None:
        from vllm_torchtpu import envs

        dma = envs.TPU_RAIDEN_STAGING_DMA
    kinds = _geometry_kinds(geoms, num_blocks)
    if not dma:
        logger.info(
            "Raiden staging path: XLA (TPU_RAIDEN_STAGING_DMA off); %d KV arrays: %s",
            len(geoms), kinds,
        )
    else:
        layout = StagingLayout(
            num_blocks=num_blocks, rows=rows, pools=geoms, dma=True,
            members=members, bases=bases,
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
        bad = sorted({k for g, k in zip(geoms, _geometry_kind_list(geoms, num_blocks)) if "no DMA form" in k})
        reason = (
            f"no DMA form for {bad}" if bad
            else f"pages overflow the {layout.row_bytes}-byte row"
        )
        logger.warning(
            "Raiden staging path: XLA FALLBACK although TPU_RAIDEN_STAGING_DMA=1 "
            "(%s); %d KV arrays: %s",
            reason, len(geoms), kinds,
        )
    return StagingLayout(
        num_blocks=num_blocks, rows=rows, pools=geoms, members=members, bases=bases
    )


@functools.cache
def _device_programs(layout: StagingLayout):
    """The compiled pack and unpack of one layout (torch_tpu only)."""
    import torch
    from torch_tpu._internal import pallas

    if layout.dma:
        pack_fn, unpack_fn = make_dma_programs(layout)
    else:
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

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def run_pack(staging, pools, blocks, rows):
        # Donation + copy_ writeback, aliased in place (as `copy_pool_blocks`).
        new_staging, marker = pack_op(staging, pools, blocks, rows)
        staging.copy_(new_staging)
        return marker

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def run_unpack(pools, staging, rows, blocks):
        new_pools, marker = unpack_op(pools, staging, rows, blocks)
        for pool, new_pool in zip(pools, new_pools):
            pool.copy_(new_pool)
        return marker

    return run_pack, run_unpack


class StagingBuffer:
    """Worker-side staging rows and the programs that fill and drain them.

    `pools` are the KV arrays in their native shape and dtype (one per
    storage, in registration order), or `StackRow`s of layer-major KV stacks;
    the programs take the base arrays (each array, each stack once) as
    arguments, never a reinterpreting view or a row slice, so torch_tpu hands
    over the buffers themselves. `self.pools` are those base arrays.
    """

    def __init__(
        self,
        pools: Sequence[Any],
        *,
        num_blocks: int,
        rows: int,
        device: torch.device,
        programs: Callable[[StagingLayout], tuple[Callable, Callable]] | None = None,
    ):
        import torch

        self.layout = layout_from_tensors(pools, num_blocks, rows)
        self.pools = list(resolve_pools(pools)[3])
        self.device = device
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


def _pack_helpers() -> tuple[Callable, Callable]:
    """(pack_host_runs, load_copies), imported late: raiden_store imports this
    module."""
    from vllm_torchtpu.offload.raiden_store import load_copies, pack_host_runs

    return pack_host_runs, load_copies


class StagingRows:
    """Allocator of staging rows.

    Default: a LIFO free list (any rows will do).

    `contiguous` (TPU_RAIDEN_STAGING_CONTIG_ROWS): hand out ascending runs of
    consecutive rows, best fit first. The rows are the device block ids Raiden
    sees, and it moves a run consecutive on both host and device as one copy:
    - stores: Raiden admits a batch in device-id order, so ascending rows keep
      the prompt order and tend to get consecutive host blocks;
    - loads: consecutive rows let a run of consecutive host blocks land as one
      large H2D DMA instead of one copy per block.
    Which rows a part gets never changes what lands where: every pack, save,
    load and unpack pairs a block with its own row.
    """

    def __init__(self, num_rows: int, contiguous: bool = False):
        assert num_rows > 0
        self.num_rows = num_rows
        self.contiguous = contiguous
        self._free: list[int] = list(range(num_rows - 1, -1, -1))
        self._taken: set[int] = set()

    @property
    def num_free(self) -> int:
        return len(self._free)

    def _free_runs(self) -> list[tuple[int, int]]:
        """Maximal runs of consecutive free rows as (start, length), ascending."""
        runs: list[tuple[int, int]] = []
        for row in sorted(self._free):
            if runs and row == runs[-1][0] + runs[-1][1]:
                runs[-1] = (runs[-1][0], runs[-1][1] + 1)
            else:
                runs.append((row, 1))
        return runs

    def _take_contiguous(self, n: int) -> list[int]:
        runs = self._free_runs()
        # Best fit: the shortest run that holds all n (lowest start on ties),
        # which leaves the longer runs whole for later parts.
        best: tuple[int, int] | None = None
        for start, length in runs:
            if length >= n and (best is None or length < best[1]):
                best = (start, length)
        if best is not None:
            return list(range(best[0], best[0] + n))
        # Fragmented: longest runs first (fewest runs), returned ascending.
        rows: list[int] = []
        for start, length in sorted(runs, key=lambda r: (-r[1], r[0])):
            k = min(n - len(rows), length)
            rows.extend(range(start, start + k))
            if len(rows) == n:
                break
        rows.sort()
        return rows

    def take(self, n: int) -> list[int] | None:
        assert 0 < n <= self.num_rows, (n, self.num_rows)
        if n > len(self._free):
            return None
        if self.contiguous:
            rows = self._take_contiguous(n)
            taken = set(rows)
            self._free = [row for row in self._free if row not in taken]
        else:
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
    # Loads (TPU_RAIDEN_STAGING_CONTIG_ROWS): the host block of every sub-hash
    # of `keys`, index-aligned with their expansion; None when unknown.
    host_block_ids: list[int] | None = None
    rows: list[int] | None = None
    # Loads: time.monotonic() at launch (for the load rate in the stats).
    launched_at: float = 0.0
    # store: queued -> fencing -> launched; cancelled while fencing.
    # load: queued -> launched -> unpacking.
    state: str = "queued"
    acks: int = 0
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
        store_reserve: int = 0,
        rescue_split: bool = False,
        contig_rows: bool = False,
    ):
        self._manager = manager
        # Bytes of one row on one rank (stats only; 0 leaves bytes out).
        self.row_bytes = row_bytes
        self._log_interval_s = log_interval_s
        self._clock = clock
        self._last_log = clock()
        # Per interval, reset by `maybe_log`.
        self.stats: Counter[str] = Counter()
        # TPU_RAIDEN_STAGING_CONTIG_ROWS: contiguous ascending rows, loads
        # split in host-block order, and a load part's rows assigned by
        # `pack_host_runs` when that takes fewer copies.
        self.contig_rows = contig_rows
        self.rows = StagingRows(num_rows, contiguous=contig_rows)
        self._num_workers = num_workers
        # Half the rows at most, so a load can always start while stores hold
        # the rest.
        self.max_part_rows = max(1, num_rows // 2)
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
        # Unpinned loads: failed by the manager at once, no rows needed.
        self._unpinned: list[_Part] = []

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
        host_block_ids: list[int] | None = None,
    ) -> list[_Part]:
        assert len(keys) == len(device_block_ids), (len(keys), len(device_block_ids))
        step = len(host_block_ids) // len(keys) if host_block_ids and keys else 0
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
                    host_block_ids[start * step : end * step] if step else None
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
        host_block_ids: Sequence[int] | None = None,
    ) -> None:
        """`host_block_ids` (TPU_RAIDEN_STAGING_CONTIG_ROWS; the spec's, one per
        sub-hash) orders the split: the keys go to parts in host-block order,
        so a run of consecutive host blocks stays in one part and can land as
        one copy. Each key keeps its own destination block."""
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
        part_host_ids: list[int] | None = None
        n = len(keys)
        if (
            self.contig_rows
            and host_block_ids is not None
            and n > 0
            and len(host_block_ids) >= n
            and len(host_block_ids) % n == 0
        ):
            step = len(host_block_ids) // n
            host_list = [int(h) for h in host_block_ids]
            order = sorted(range(n), key=host_list[::step].__getitem__)
            keys = [keys[i] for i in order]
            device_block_ids = [device_block_ids[i] for i in order]
            part_host_ids = [
                h for i in order for h in host_list[i * step : (i + 1) * step]
            ]
        for part in self._split(
            job_id, False, keys, device_block_ids, host_block_ids=part_host_ids
        ):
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
        n = min(len(hit), self.rows.num_free)
        take, lost = hit[:n], hit[n:]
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
        if not (c["load_parts"] or c["store_parts"] or c["store_cancelled_parts"]):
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
            rows = (
                self.rows.take(len(part.keys))
                if len(part.keys) + self.store_reserve <= self.rows.num_free
                else None
            )
            if rows is None:
                # Loads first: stores wait until the head load fits.
                return
            self._load_queue.popleft()
            if part.host_block_ids is not None:
                rows = self._pack_load_rows(part, rows)
            part.rows = rows
            part.state = "launched"
            part.launched_at = self._clock()
            self.stats["load_parts"] += 1
            self.stats["load_blocks"] += len(part.keys)
            job = self._jobs[part.base_job_id]
            if part.host_block_ids is not None:
                self._manager.submit_load_job(
                    part.part_id,
                    part.keys,
                    rows,
                    job.req_id,
                    host_block_ids=part.host_block_ids,
                )
            else:
                self._manager.submit_load_job(
                    part.part_id, part.keys, rows, job.req_id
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

    def _pack_load_rows(self, part: _Part, rows: list[int]) -> list[int]:
        """The part's `rows` (one per key, ascending as taken, keys in
        host-block order), reassigned by `pack_host_runs` when that takes
        fewer Raiden copies. Any one-to-one assignment is correct: the unpack
        moves row `rows[i]` to block `device_block_ids[i]`."""
        assert part.host_block_ids is not None
        n = len(part.keys)
        if n < 2:
            return rows
        step = len(part.host_block_ids) // n
        key_host_ids = [int(h) for h in part.host_block_ids[::step]]
        if min(key_host_ids) < 0:
            return rows  # some bytes come from a peer or the storage tier
        pack_host_runs, load_copies = _pack_helpers()
        packed = pack_host_runs(key_host_ids, rows, step)
        sorted_copies = load_copies(key_host_ids, rows, step)
        packed_copies = load_copies(key_host_ids, packed, step)
        note = getattr(self._manager, "note_load_packing", None)
        if note is not None:
            note(sorted_copies, min(packed_copies, sorted_copies))
        return packed if packed_copies < sorted_copies else rows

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
