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
"""One static-tap short-conv stream of a large step, in row tiles, carried
state included.

Every row is computed from shifts of ``x`` and written to ``y``; then, in the
tile that holds them, each request's first ``K - 1`` rows are recomputed with
its state rows (read from the pool by DMA once, before the first tile) and
patched into ``y``, and each kept
request's new state rows are written to the pool by DMA (the output aliases
the pool). Tiles past the last real token neither read ``x`` nor compute; they
only write the zeros of the padding rows.
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Rows above each tile in the fp32 staging buffer: one fp32 sublane tile, more
# than the K - 1 rows a shift reads.
_HALO = 8
# One piece of a tile's shift math: rows by two lane tiles (one for a
# 128-channel stream), small enough to stay in registers (a whole-tile
# expression spills). 32 rows ran a 2304-channel 8192-row call in 45 us on
# tpu7x against 51 us with 16 (the per-piece loop cost).
_PIECE_ROWS = 32
_LANES = 128


def _piece_lanes(channels: int) -> int:
    return 2 * _LANES if channels % (2 * _LANES) == 0 else _LANES


# Rows of x per grid step.
_BLOCK_ROWS = 512
_VMEM_LIMIT_BYTES = 48 << 20
# Headroom under the limit for Mosaic's internal scratch.
_VMEM_BUDGET_BYTES = 40 << 20


def _vmem_bytes(
    block_rows: int, channels: int, num_seqs: int, history: int, state_dtype
) -> int:
    """VMEM of one call: double-buffered x, halo, taps and y, the fp32
    staging, and every request's read and new state rows, each padded to a
    sublane tile."""
    itemsize = jnp.dtype(state_dtype).itemsize
    tile_rows = 8 * 4 // itemsize
    io = 2 * ((2 * block_rows + _HALO) * channels * 2 + (history + 1) * channels * 4)
    staging = (block_rows + _HALO) * channels * 4
    state = 2 * num_seqs * tile_rows * channels * itemsize
    return io + staging + state


def rows_fit(
    num_tokens: int, channels: int, num_seqs: int, history: int, state_dtype
) -> bool:
    """Whether ``tiled_short_conv`` takes ``[num_tokens, channels]``: the state
    rows of every request sit in VMEM at once, so the budget bounds
    ``num_seqs * channels``."""
    block_rows = min(num_tokens, _BLOCK_ROWS)
    return (
        num_tokens % block_rows == 0
        and block_rows % _PIECE_ROWS == 0
        and channels % _LANES == 0
        and history < _HALO
        and _vmem_bytes(block_rows, channels, num_seqs, history, state_dtype)
        <= _VMEM_BUDGET_BYTES
    )


def _kernel(
    starts_ref,
    query_lens_ref,
    read_slots_ref,
    write_slots_ref,
    total_ref,
    ranges_ref,
    x_ref,
    halo_ref,
    taps_ref,
    pool_ref,
    y_ref,
    pool_out_ref,
    ext_ref,
    old_ref,
    new_ref,
    read_sems,
    write_sems,
    *,
    norm: float,
    chan_offset: int,
):
    del pool_out_ref  # Aliases pool_ref.
    block_rows, channels = x_ref.shape
    num_seqs, pool_rows, _ = old_ref.shape
    kernel_size = taps_ref.shape[0]
    history = kernel_size - 1
    step = pl.program_id(0)
    first = step * block_rows
    total = total_ref[0]

    def window(slot):
        return pool_ref.at[slot, :, pl.ds(chan_offset, channels)]

    def read(r):
        slot = jnp.maximum(read_slots_ref[r], 0)
        return pltpu.make_async_copy(window(slot), old_ref.at[r], read_sems.at[r])

    def write(r):
        slot = jnp.maximum(write_slots_ref[r], 0)
        return pltpu.make_async_copy(new_ref.at[r], window(slot), write_sems.at[r])

    @pl.when(step == 0)
    def _():
        for r in range(num_seqs):
            pl.when(read_slots_ref[r] >= 0)(read(r).start)
        for r in range(num_seqs):
            pl.when(read_slots_ref[r] >= 0)(read(r).wait)

    def old_rows(r):
        """Request r's carried rows in fp32, zero without state."""
        old = old_ref[r].astype(jnp.float32)
        return jnp.where(read_slots_ref[r] >= 0, old, 0.0)

    def weight(lag, lanes=None):
        lanes = slice(None) if lanes is None else lanes
        return taps_ref[lag : lag + 1, lanes].astype(jnp.float32)

    @pl.when(first >= total)
    def _():
        y_ref[...] = jnp.zeros(y_ref.shape, y_ref.dtype)

    @pl.when(first < total)
    def _():
        halo = halo_ref[...].astype(jnp.float32)
        halo = jnp.where(step > 0, halo, 0.0)
        for tile in range(channels // _LANES):
            ext_ref[tile, :_HALO] = halo[:, tile * _LANES : (tile + 1) * _LANES]
        piece_lanes = _piece_lanes(channels)
        lane_groups = [
            pl.ds(lane, piece_lanes) for lane in range(0, channels, piece_lanes)
        ]

        def rows(i, carry):
            row = pl.multiple_of(i * _PIECE_ROWS, _PIECE_ROWS)
            for lanes in lane_groups:
                xf = x_ref[pl.ds(row, _PIECE_ROWS), lanes].astype(jnp.float32)
                tiles = range(
                    lanes.start // _LANES, (lanes.start + piece_lanes) // _LANES
                )
                for j, tile in enumerate(tiles):
                    ext_ref[tile, pl.ds(_HALO + row, _PIECE_ROWS)] = xf[
                        :, j * _LANES : (j + 1) * _LANES
                    ]
                acc = xf
                for lag in range(kernel_size):
                    # A shift is a load at a row offset of the lane-tile-major
                    # staging, not a relayout of loaded rows.
                    shifted = xf
                    if lag:
                        shifted = jnp.concatenate(
                            [
                                ext_ref[tile, pl.ds(_HALO + row - lag, _PIECE_ROWS)]
                                for tile in tiles
                            ],
                            axis=-1,
                        )
                    acc = acc + weight(lag, lanes) * shifted
                token = first + row + jax.lax.broadcasted_iota(jnp.int32, acc.shape, 0)
                y_ref[pl.ds(row, _PIECE_ROWS), lanes] = jnp.where(
                    token < total, acc / norm, 0.0
                ).astype(y_ref.dtype)
            return carry

        jax.lax.fori_loop(0, block_rows // _PIECE_ROWS, rows, 0)

        def x_row(t):
            """fp32 x row t, for t >= first - _HALO."""
            row = pl.ds(_HALO + t - first, 1)
            return jnp.concatenate(
                [ext_ref[tile, row] for tile in range(channels // _LANES)], axis=-1
            )

        def in_tile(t):
            return (first <= t) & (t < first + block_rows) & (t < total)

        # Each request's first rows ("heads") in this tile also read its state;
        # ranges_ref[0:2, step] bound the requests that start near the tile.
        def heads(r, carry):
            start, query_len = starts_ref[r], query_lens_ref[r]
            for offset in range(history):
                t = start + offset

                @pl.when((offset < query_len) & in_tile(t))
                def _(offset=offset, t=t):
                    old = old_rows(r)
                    out = x_row(t)
                    for lag in range(kernel_size):
                        if lag <= offset:
                            src = x_row(t - lag)
                        else:
                            k = history - lag + offset
                            src = old[k : k + 1]
                        out = out + weight(lag) * src
                    # The head's row of y, patched within its row piece.
                    local = t - first
                    piece = pl.multiple_of(
                        local // _PIECE_ROWS * _PIECE_ROWS, _PIECE_ROWS
                    )
                    ys = y_ref[pl.ds(piece, _PIECE_ROWS)]
                    head = (out / norm).astype(y_ref.dtype)  # t < total (in_tile)
                    in_row = jax.lax.broadcasted_iota(jnp.int32, ys.shape, 0) == (
                        local - piece
                    )
                    y_ref[pl.ds(piece, _PIECE_ROWS)] = jnp.where(
                        in_row, jnp.broadcast_to(head, ys.shape), ys
                    )

            return carry

        jax.lax.fori_loop(ranges_ref[0, step], ranges_ref[1, step], heads, 0)

        # A kept request's new state rows, in the tile of its last token;
        # ranges_ref[2:4, step] bound the requests that end in the tile.
        spare = jnp.zeros((pool_rows - history, channels), new_ref.dtype)

        def writes(r, carry):
            start, query_len = starts_ref[r], query_lens_ref[r]
            last = start + query_len - 1

            @pl.when((write_slots_ref[r] >= 0) & in_tile(last))
            def _():
                old = old_rows(r)
                new = []
                for k in range(history):
                    local = query_len - history + k
                    from_x = x_row(jnp.maximum(start + local, first - history))
                    from_old = old[history - 1 : history]
                    for kk in range(history - 1):
                        from_old = jnp.where(
                            jnp.clip(query_len + k, 0, history - 1) == kk,
                            old[kk : kk + 1],
                            from_old,
                        )
                    new.append(jnp.where(local >= 0, from_x, from_old))
                parts = [jnp.concatenate(new).astype(new_ref.dtype)]
                new_ref[r] = jnp.concatenate(parts + [spare] * (pool_rows > history))
                write(r).start()

            return carry

        jax.lax.fori_loop(ranges_ref[2, step], ranges_ref[3, step], writes, 0)

    @pl.when(step == pl.num_programs(0) - 1)
    def _():
        for r in range(num_seqs):
            pl.when(write_slots_ref[r] >= 0)(write(r).wait)


def tiled_short_conv(
    x: jax.Array,
    pool: jax.Array,
    taps: jax.Array,
    starts: jax.Array,
    query_lens: jax.Array,
    read_slots: jax.Array,
    write_slots: jax.Array,
    total: jax.Array,
    *,
    chan_offset: int,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """``(y [T, C], pool)`` of one static-tap stream over a large step.

    ``y_t = (x_t + sum_lag taps[lag] * x_{t - lag}) / sqrt(K + 1)`` in fp32,
    inputs before a request's first token taken from its state rows, and 0
    for ``t >= total``.

    Args:
      x: ``[T, C]`` with ``rows_fit``.
      pool: ``[num_slots, R, D_total]``; the stream owns channels
        ``[chan_offset, chan_offset + C)``, the first ``K - 1`` of the R rows
        hold the state, and the kernel zeroes the rest of each window it
        writes.
      taps: ``[K, C]`` static taps by lag (any float dtype, used in fp32).
      starts, query_lens: ``[S]`` int32 token range of each request.
      read_slots: ``[S]`` int32 slot of each request's state, -1 for none
        (zero state); write_slots: ``[S]`` slot that takes the request's new
        state rows, -1 for none; a request that writes ends at or before
        ``total``. Distinct where non-negative.
      total: ``[1]`` int32 count of real tokens.
    """
    num_tokens, channels = x.shape
    kernel_size = taps.shape[0]
    num_seqs = starts.shape[0]
    if (
        taps.shape != (kernel_size, channels)
        or pool.shape[1] < kernel_size - 1
        or not rows_fit(num_tokens, channels, num_seqs, kernel_size - 1, pool.dtype)
    ):
        raise ValueError(
            f"tiled_short_conv does not take x {x.shape}, taps {taps.shape} and "
            f"pool {pool.shape}."
        )
    block_rows = min(num_tokens, _BLOCK_ROWS)
    halo_blocks = block_rows // _HALO

    def last_real_block(total_ref):
        return jnp.maximum(total_ref[0] - 1, 0) // block_rows

    # Blocks past the last real token map to its block, so they are not read.
    def main_block(i, *refs):
        return jnp.minimum(i, last_real_block(refs[4])), 0

    def halo_block(i, *refs):
        block = jnp.minimum(i, last_real_block(refs[4]))
        return jnp.maximum(block * halo_blocks - 1, 0), 0

    # Per block, the requests whose first rows or last row can fall in it
    # (starts and ends are ascending).
    first = jnp.arange(num_tokens // block_rows, dtype=jnp.int32) * block_rows
    last = starts + query_lens - 1

    def count_below(values, bounds):  # searchsorted, without its XLA while loop
        return jnp.sum(values[None, :] < bounds[:, None], axis=1, dtype=jnp.int32)

    ranges = jnp.stack(
        [
            count_below(starts, first - (kernel_size - 2)),
            count_below(starts, first + block_rows),
            count_below(last, first),
            count_below(last, first + block_rows),
        ]
    )

    return pl.pallas_call(
        functools.partial(
            _kernel, norm=math.sqrt(kernel_size + 1), chan_offset=chan_offset
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=6,
            grid=(num_tokens // block_rows,),
            in_specs=[
                pl.BlockSpec((block_rows, channels), main_block),
                pl.BlockSpec((_HALO, channels), halo_block),
                pl.BlockSpec((kernel_size, channels), lambda i, *_: (0, 0)),
                pl.BlockSpec(memory_space=pl.ANY),
            ],
            out_specs=[
                pl.BlockSpec((block_rows, channels), lambda i, *_: (i, 0)),
                pl.BlockSpec(memory_space=pl.ANY),
            ],
            scratch_shapes=[
                # fp32 x, lane-tile major, under the halo rows of the tile.
                pltpu.VMEM(
                    (channels // _LANES, _HALO + block_rows, _LANES), jnp.float32
                ),
                pltpu.VMEM((num_seqs, pool.shape[1], channels), pool.dtype),
                pltpu.VMEM((num_seqs, pool.shape[1], channels), pool.dtype),
                pltpu.SemaphoreType.DMA((num_seqs,)),
                pltpu.SemaphoreType.DMA((num_seqs,)),
            ],
        ),
        out_shape=(
            jax.ShapeDtypeStruct(x.shape, x.dtype),
            jax.ShapeDtypeStruct(pool.shape, pool.dtype),
        ),
        # The pool follows the 6 scalar-prefetch operands, x twice and the taps.
        input_output_aliases={9: 1},
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
            # Per-request state DMAs to slots in range. A write starts in the
            # tile of its request's last token and is waited on at the last
            # step: write_slots names only requests whose tokens all lie
            # below total (ops/sconv.py), so that tile always runs.
            disable_bounds_checks=True,
            disable_semaphore_checks=True,
        ),
        interpret=interpret,
    )(
        starts.astype(jnp.int32),
        query_lens.astype(jnp.int32),
        read_slots.astype(jnp.int32),
        write_slots.astype(jnp.int32),
        total.reshape(1).astype(jnp.int32),
        ranges,
        x,
        x,
        taps,
        pool,
    )
