# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""In-kernel forms of what XLA computes on TPU, for the stock's XLA graphs.

The stock's reductions (vLLM RMSNorm statistics, the Engram gate's dot
products) and its ``sigmoid`` run in XLA; Mosaic's ``jnp.sum`` adds in
another order (a different FP32 result, which can flip a BF16 output) and
lowers ``sigmoid`` to a tanh form (different bits). A stock Pallas kernel
(e.g. ``qa_rope``'s norms) sums in Mosaic's order: use these only where the
stock op is XLA.

XLA's FP32 order for the sum over a row of ``n`` lanes (``n`` a multiple of
128): blocks of lanes; in each block the 128-lane tiles are added in
sequence into one 128-lane vector, then lane ``j < 8`` adds lanes ``j, j +
8, .., j + 120`` in turn and the eight partial sums halve (``+4``, ``+2``,
``+1``); the block sums are added in sequence. ``mean`` = the sum times ``1 /
n``. The block width depends on the stock call's row count ``T`` (XLA's
choice on TPU v7x, wide-range rows, :func:`block_tiles`): for ``n`` = 5120 one block of
all lanes up to ``T`` = 528 and 1024-lane blocks from ``T`` = 928 (other
widths in between: 1280 lanes at ``T`` = 640 and 896, 2560 at 768); ``n`` <=
1280 is always one block; ``n`` = 15360 takes 1024-lane blocks from ``T`` =
928. Pass the stock call's ``rows`` (its padded token bucket, e.g. a prefill
chunk or decoder bucket), not the kernel's tile.

In-kernel sums of more than one tile go through a VMEM ref in loops
(:func:`tile_sums`, :func:`row_sum`, :func:`native_rms_norm` with a squares
scratch).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

F32, BF16 = jnp.float32, jnp.bfloat16
LANES = 128
BLOCK_TILES = 8  # 128-lane tiles per XLA reduction block (large calls)
ONE_BLOCK_ROWS = 528  # up to this many rows, one block of all lanes (n = 5120)
BLOCKED_ROWS = 928  # from this many rows, 1024-lane blocks (n = 5120, 15360)


def block_tiles(n: int, rows: int | None = None) -> int:
    """128-lane tiles per block of XLA's row sum over ``[rows, n]`` (``rows``
    the stock call's row count; None: a call of at least
    :data:`BLOCKED_ROWS` rows)."""
    tiles = n // LANES
    if tiles <= 10:  # up to 1280 lanes: one block at every known row count
        return tiles
    if rows is None or rows >= BLOCKED_ROWS:
        return BLOCK_TILES
    if rows <= ONE_BLOCK_ROWS and n == 5120:
        return tiles
    raise NotImplementedError(
        f"XLA's row-sum order over [{rows}, {n}] is not known "
        f"(known: n = 5120 up to {ONE_BLOCK_ROWS} rows, from {BLOCKED_ROWS} rows)"
    )


def lane_sum(x):
    """``[rows, 128]`` FP32 -> ``[rows, 1]`` in XLA's 128-lane order."""
    acc = x
    for i in range(1, LANES // 8):
        acc = acc + pltpu.roll(x, LANES - 8 * i, 1)
    for h in (4, 2, 1):
        acc = acc + pltpu.roll(acc, LANES - h, 1)
    return acc[:, 0:1]


def tile_sums(tile, tiles: int, per: int):
    """XLA's FP32 row sums, in blocks of ``per`` lane tiles, of ``tiles``
    values ``tile(k)``: a ``[r, 128]`` FP32 array or a tuple of them, read
    through a ref at the traced ``k`` (the sums are then a tuple of ``[r, 1]``).
    The tiles and the blocks are added in loops: Mosaic reassociates an
    unrolled chain of adds of one computed value's lane tiles (about one row in
    four sums in another order on a 40-tile chain, and not the same rows in
    both halves of a 128-row tile)."""

    def add(a, b):
        return jax.tree.map(jnp.add, a, b)

    def block(b):
        first = b * per
        end = jnp.minimum(first + per, tiles)
        acc = lax.fori_loop(first + 1, end, lambda k, a: add(a, tile(k)), tile(first))
        return jax.tree.map(lane_sum, acc)

    blocks = -(-tiles // per)
    return lax.fori_loop(1, blocks, lambda b, total: add(total, block(b)), block(0))


def row_sum(ref, rows: int | None = None):
    """XLA's FP32 row sums of the values in the VMEM ref ``[r, n]`` -> ``[r,
    1]``, for a stock call over ``rows`` rows (:func:`block_tiles`)."""

    def tile(k):
        return ref[:, pl.ds(pl.multiple_of(k * LANES, LANES), LANES)]

    return tile_sums(tile, ref.shape[1] // LANES, block_tiles(ref.shape[1], rows))


def native_rms_norm(values, gamma, eps, rows: int | None = None, *, squares=None):
    """vLLM's RMSNorm (``numerics.native_rms_norm``) with XLA's statistics
    for a stock call over ``rows`` rows: FP32 ``values`` [r, n], the
    normalized value rounded to BF16, times the BF16 ``gamma`` rounded to
    BF16. ``squares``: a VMEM [r, n] FP32 scratch for the squares (required
    past one lane tile; :func:`row_sum` adds them from it)."""
    n = values.shape[-1]
    if n == LANES:
        total = lane_sum(values * values)
    elif squares is None:
        raise ValueError("a row of more than one lane tile sums from a squares scratch")
    else:
        squares[...] = values * values
        total = row_sum(squares, rows)
    mean = total * jnp.float32(1.0 / n)
    normalized = (values * lax.rsqrt(mean + eps)).astype(BF16).astype(F32)
    return (normalized * gamma.astype(F32)).astype(BF16)


def sigmoid(x):
    """XLA's ``logistic`` on TPU (Mosaic's ``jax.nn.sigmoid`` differs)."""
    return 1.0 / (1.0 + jnp.exp(-x))
