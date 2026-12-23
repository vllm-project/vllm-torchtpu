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
"""Pure JAX/Pallas DMA pack, unpack, and block-copy kernels for KV pools.

A DMA staging row is `[units, 4, 512]` int8: one unit (4 x 512 bytes) holds
one sublane-tile row of 1-byte KV pages (`[A, 4, 512]` -> A units,
`[A, 4, 128]` -> A units over a quarter of the lanes) or one 512-lane row of
the row's f32 view (`[S, 128]` 32-bit pages -> S units over a quarter of the
lanes). Pack/unpack kernels move each page by async DMAs between equal-shaped
windows of the KV array and a double-buffered VMEM row image, and move the row
image to/from the staging row — zero gather, scatter, or byte relayout.
`make_copy_dma_program` reuses the same page plan to copy blocks in-place
across all KV pools inside a single fused Pallas call.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

DMA_LANES = 512
DMA_UNIT_BYTES = 4 * DMA_LANES
DMA_QUARTER = 128
DMA_HALF = 256
DMA_VMEM_OVERHEAD_BYTES = 16 << 20


class _PoolGeometryLike(Protocol):
    @property
    def shape(self) -> tuple[int, ...]: ...

    @property
    def itemsize(self) -> int: ...

    def split(self, num_blocks: int) -> int: ...


class _StagingLayoutLike(Protocol):
    @property
    def pools(self) -> Sequence[_PoolGeometryLike]: ...

    @property
    def row_bytes(self) -> int: ...

    @property
    def dma_plan(self) -> tuple[DmaCopy, ...] | None: ...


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
    # First lane of the window in the page's `[A, 4, w]` form; nonzero only
    # for the second and later 512-lane windows of a wide page.
    src_lane: int = 0


def dma_page_form(
    geom: _PoolGeometryLike, num_blocks: int, wide: bool = False
) -> tuple[str, int, int] | None:
    """(view, units, width) of one array's page, None without a DMA form.

    With `wide`, a 1-byte page wider than 512 lanes (a multiple of 512)
    returns its full width; `plan_dma_copies` splits it into 512-lane
    windows of `units` units each.
    """
    if geom.split(num_blocks) != 1:
        return None
    rest = tuple(geom.shape[1:])
    if geom.itemsize == 1 and len(rest) >= 3 and rest[-2] == 4:
        width = rest[-1]
        if width in (DMA_LANES, DMA_HALF, DMA_QUARTER):
            return "b1", math.prod(rest[:-2]), width
        if wide and width > DMA_LANES and width % DMA_LANES == 0:
            return "b1", math.prod(rest[:-2]), width
    if geom.itemsize == 4 and len(rest) == 2 and rest[1] == DMA_QUARTER:
        return "w4", rest[0], DMA_QUARTER
    return None


def plan_dma_copies(
    pools: Sequence[_PoolGeometryLike],
    num_blocks: int,
    row_bytes: int,
    wide: bool = False,
    contiguous_leftover: bool = False,
) -> tuple[DmaCopy, ...] | None:
    """Places every array's page in a row: full-lane pages first, then the
    narrower pages (half-lane: two to a region, quarter-lane: four to a
    region; same view, height and width), then the leftovers of each width.
    When `contiguous_leftover` is True, each leftover page with at least
    `512 // width` units is sliced into `512 // width` contiguous strips
    instead of one-unit rows (cutting 256 DMAs -> 4 for a leftover draft
    page without increasing row units); any remainder rows fall back to
    one-unit rows."""
    forms = [dma_page_form(g, num_blocks, wide) for g in pools]
    if any(f is None for f in forms):
        return None
    copies: list[DmaCopy] = []
    unit = 0
    parts: dict[tuple[str, int, int], list[int]] = {}
    for i, form in enumerate(forms):
        assert form is not None
        view, units, width = form
        if width >= DMA_LANES:
            for src_lane in range(0, width, DMA_LANES):
                copies.append(DmaCopy(i, view, 0, units, unit, 0, DMA_LANES, src_lane))
                unit += units
        else:
            parts.setdefault((view, units, width), []).append(i)
    chunks: dict[int, list[tuple[int, str, int]]] = {}
    for (view, units, width), members in parts.items():
        per = DMA_LANES // width
        full = len(members) - len(members) % per
        for g in range(0, full, per):
            for lane, i in enumerate(members[g : g + per]):
                copies.append(DmaCopy(i, view, 0, units, unit, lane * width, width))
            unit += units
        for i in members[full:]:
            start_row = 0
            if contiguous_leftover and units >= per:
                strip = units // per
                for lane in range(per):
                    copies.append(
                        DmaCopy(i, view, lane * strip, strip, unit, lane * width, width)
                    )
                unit += strip
                start_row = strip * per
            for r in range(start_row, units):
                chunks.setdefault(width, []).append((i, view, r))
    for width, items in chunks.items():
        per = DMA_LANES // width
        for g in range(0, len(items), per):
            for lane, (i, view, r) in enumerate(items[g : g + per]):
                copies.append(DmaCopy(i, view, r, 1, unit, lane * width, width))
            unit += 1
    if unit * DMA_UNIT_BYTES > row_bytes or row_bytes % DMA_UNIT_BYTES:
        return None
    return tuple(copies)


def _dma_windows(plan, pool_refs, staging_ref, block, row):
    """(page window, row window) ref pairs of one block / row; `row` None:
    `staging_ref` is one row image `[units, 4, 512]`."""
    import jax.numpy as jnp
    from jax.experimental import pallas as pl

    out = []
    stg_f32 = None
    for c in plan:
        pool = pool_refs[c.pool]
        if c.view == "b1":
            if pool.dtype != jnp.int8:
                pool = pool.bitcast(jnp.int8)
            if pool.ndim != 3:
                pool = pool.reshape(-1, 4, pool.shape[-1])
            page_rows = math.prod(pool_refs[c.pool].shape[1:-2])
            rows_win = pl.ds(block * page_rows + c.src_row, c.units)
            if pool.shape[-1] > c.width:
                src = pool.at[rows_win, slice(None), pl.ds(c.src_lane, c.width)]
            else:
                src = pool.at[rows_win]
            idx = (pl.ds(c.unit, c.units), slice(None), pl.ds(c.lane, c.width))
            dst = staging_ref.at[idx if row is None else (row, *idx)]
        else:
            if pool.dtype != jnp.float32:
                pool = pool.bitcast(jnp.float32)
            if stg_f32 is None:
                stg_f32 = staging_ref.bitcast(jnp.float32)
            src = pool.at[block, pl.ds(c.src_row, c.units)]
            idx = (pl.ds(c.unit, c.units), 0, pl.ds(c.lane, c.width))
            dst = stg_f32.at[idx if row is None else (row, *idx)]
        out.append((src, dst))
    return out


def make_dma_programs(
    layout: _StagingLayoutLike, interpret: bool = False
) -> tuple[Callable, Callable]:
    """`(pack, unpack)` Pallas DMA kernels for one staging layout.

    Pages move through a double-buffered VMEM row image (`[2, units, 4, 512]`)
    so small-tiled page transfers run at HBM<->VMEM bandwidth instead of
    slow HBM->HBM transfers.
    """
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    plan = layout.dma_plan
    assert plan is not None, "no DMA placement for this staging layout"
    num_pools = len(layout.pools)
    units = layout.row_bytes // DMA_UNIT_BYTES

    def body(pack: bool):
        def kernel(blocks_ref, rows_ref, num_valid_ref, *refs):
            if pack:
                pools, staging = refs[:num_pools], refs[num_pools + 1]
            else:
                staging, pools = refs[0], refs[num_pools + 1 : 2 * num_pools + 1]
            image, sem_a, sem_b = refs[-3], refs[-2], refs[-1]
            i = pl.program_id(0)
            n = pl.num_programs(0)
            m = jnp.minimum(jnp.maximum(num_valid_ref[0], jnp.int32(0)), jnp.int32(n))

            def pages(j):
                slot = j % 2
                pairs = _dma_windows(plan, pools, image.at[slot], blocks_ref[j], None)
                sem = sem_a.at[slot] if pack else sem_b.at[slot]
                return [
                    pltpu.make_async_copy(*((s, d) if pack else (d, s)), sem)
                    for s, d in pairs
                ]

            def whole(j):
                slot = j % 2
                img, stg = image.at[slot], staging.at[rows_ref[j]]
                sem = sem_b.at[slot] if pack else sem_a.at[slot]
                return pltpu.make_async_copy(*((img, stg) if pack else (stg, img)), sem)

            first = pages if pack else (lambda j: [whole(j)])
            second = (lambda j: [whole(j)]) if pack else pages

            @pl.when(i < m)
            def _active():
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

                @pl.when(i == m - 1)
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
        vmem_limit_bytes=2 * layout.row_bytes + DMA_VMEM_OVERHEAD_BYTES,
    )
    scratch = [
        pltpu.VMEM((2, units, 4, DMA_LANES), jnp.int8),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((2,)),
    ]

    def pack(staging, pools, blocks, rows, num_valid=None):
        n = blocks.shape[0]
        valid = (
            jnp.array([n], dtype=jnp.int32)
            if num_valid is None
            else jnp.asarray(num_valid, dtype=jnp.int32).reshape((1,))
        )
        return pl.pallas_call(
            body(True),
            out_shape=jax.ShapeDtypeStruct(staging.shape, staging.dtype),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=3,
                grid=(n,),
                in_specs=[any_spec] * (num_pools + 1),
                out_specs=any_spec,
                scratch_shapes=scratch,
            ),
            input_output_aliases={3 + num_pools: 0},
            compiler_params=params,
            interpret=interpret,
        )(blocks, rows, valid, *pools, staging)

    def unpack(pools, staging, rows, blocks, num_valid=None):
        n = rows.shape[0]
        valid = (
            jnp.array([n], dtype=jnp.int32)
            if num_valid is None
            else jnp.asarray(num_valid, dtype=jnp.int32).reshape((1,))
        )
        return list(
            pl.pallas_call(
                body(False),
                out_shape=[jax.ShapeDtypeStruct(p.shape, p.dtype) for p in pools],
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=3,
                    grid=(n,),
                    in_specs=[any_spec] * (num_pools + 1),
                    out_specs=[any_spec] * num_pools,
                    scratch_shapes=scratch,
                ),
                input_output_aliases={4 + k: k for k in range(num_pools)},
                compiler_params=params,
                interpret=interpret,
            )(blocks, rows, valid, staging, *pools)
        )

    return pack, unpack


def make_copy_dma_program(
    layout: _StagingLayoutLike, interpret: bool = False
) -> Callable:
    """Fused multi-pool Pallas DMA block copy: ``pools[k][dst[i]] = pools[k][src[i]]``.

    Copies all arrays in ``layout`` inside a single ``pallas_call`` through a
    double-buffered VMEM row image (``[2, units, 4, 512]``), overlapping the
    HBM->VMEM read of pair ``i`` with the VMEM->HBM write of pair ``i - 1``.
    When ``src[i] == dst[i - 1]`` (chained copy), pair ``i - 1`` is drained to
    HBM before reading ``src[i]`` so execution stays sequentially consistent
    with ``for i in range(num_valid): pool[dst[i]] = pool[src[i]]``.
    """
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    plan = layout.dma_plan
    assert plan is not None, "no DMA placement for this copy layout"
    num_pools = len(layout.pools)
    units = layout.row_bytes // DMA_UNIT_BYTES

    def kernel(src_ref, dst_ref, num_valid_ref, *refs):
        # Aliased output refs hold the live in-place buffers for both reads
        # and writes (matching Mosaic aliasing and CPU interpret=True semantics).
        pools = refs[num_pools : 2 * num_pools]
        image, sem_a, sem_b = refs[-3], refs[-2], refs[-1]
        i = pl.program_id(0)
        n = pl.num_programs(0)
        m = jnp.minimum(jnp.maximum(num_valid_ref[0], jnp.int32(0)), jnp.int32(n))
        prev = jnp.maximum(i - 1, jnp.int32(0))
        prev2 = jnp.maximum(i - 2, jnp.int32(0))

        def read_pages(j):
            slot = j % 2
            pairs = _dma_windows(plan, pools, image.at[slot], src_ref[j], None)
            sem = sem_a.at[slot]
            return [pltpu.make_async_copy(s, d, sem) for s, d in pairs]

        def write_pages(j):
            slot = j % 2
            pairs = _dma_windows(plan, pools, image.at[slot], dst_ref[j], None)
            sem = sem_b.at[slot]
            return [pltpu.make_async_copy(d, s, sem) for s, d in pairs]

        @pl.when(i < m)
        def _active():
            prev_chained = (i >= 2) & (src_ref[prev] == dst_ref[prev2])
            chain = (i >= 1) & (src_ref[i] == dst_ref[prev])

            @pl.when((i >= 2) & (~prev_chained))
            def _retire_prev2():
                for c in write_pages(prev2):
                    c.wait()

            @pl.when(chain)
            def _chain_step():
                for c in read_pages(prev):
                    c.wait()
                for c in write_pages(prev):
                    c.start()
                for c in write_pages(prev):
                    c.wait()
                for c in read_pages(i):
                    c.start()

            @pl.when(~chain)
            def _pipelined_step():
                for c in read_pages(i):
                    c.start()

                @pl.when(i >= 1)
                def _():
                    for c in read_pages(prev):
                        c.wait()
                    for c in write_pages(prev):
                        c.start()

            @pl.when(i == m - 1)
            def _epilogue():
                for c in read_pages(i):
                    c.wait()

                @pl.when((i >= 1) & (~chain))
                def _():
                    for c in write_pages(prev):
                        c.wait()

                for c in write_pages(i):
                    c.start()
                for c in write_pages(i):
                    c.wait()

    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    params = pltpu.CompilerParams(
        dimension_semantics=("arbitrary",),
        vmem_limit_bytes=2 * layout.row_bytes + DMA_VMEM_OVERHEAD_BYTES,
    )
    scratch = [
        pltpu.VMEM((2, units, 4, DMA_LANES), jnp.int8),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((2,)),
    ]

    def copy_blocks_dma(pools, src, dst, num_valid=None):
        n = src.shape[0]
        valid = (
            jnp.array([n], dtype=jnp.int32)
            if num_valid is None
            else jnp.asarray(num_valid, dtype=jnp.int32).reshape((1,))
        )
        return list(
            pl.pallas_call(
                kernel,
                out_shape=[jax.ShapeDtypeStruct(p.shape, p.dtype) for p in pools],
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=3,
                    grid=(n,),
                    in_specs=[any_spec] * num_pools,
                    out_specs=[any_spec] * num_pools,
                    scratch_shapes=scratch,
                ),
                input_output_aliases={3 + k: k for k in range(num_pools)},
                compiler_params=params,
                interpret=interpret,
            )(src, dst, valid, *pools)
        )

    return copy_blocks_dma
