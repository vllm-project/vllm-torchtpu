# SPDX-License-Identifier: Apache-2.0
"""A token's log probability from its row of bf16 logits, in one stream.

``log softmax(z / T)[x] = z[x] / T - (top / T + log(total))`` with ``top`` the
row's maximum and ``total = sum(exp((z - top) / T))``. Each of the 128 lanes
keeps the maximum and the sum of its own columns, the sum scaled to that
maximum and rescaled when it moves: nothing overflows at any temperature, no
[rows, vocab] f32 array is formed and no step reduces across lanes.
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

LANES = 128
LOG2_E = 1.4426950408889634
LOWEST = -3e38  # below every logit, yet finite: a lane starting here folds no NaN
_TILE = 101 * LANES  # columns folded per step: 129280 is ten of them
_BLOCKS = (64, 48, 32, 16)  # rows folded together: more spill registers
_DEPTH = 2  # tiles in flight


def rate(temperatures: jax.Array) -> jax.Array:
    """``fold``'s exponent scale: exp(d / T) = 2^(d * rate)."""
    return LOG2_E / temperatures


def fold(piece, pieces, new, top, total, rate):
    """The lanes' sums, scaled to the maxima ``new``, after the f32 columns
    ``piece(0..pieces - 1)``: ``total`` was scaled to ``top``."""
    total = total * jax.lax.exp2((top - new) * rate)
    for p in range(pieces):
        total += jax.lax.exp2((piece(p) - new) * rate)
    return total


def reduce_lanes(top, total, rate):
    """The rows' [rows, 1] maxima and sums from their lanes'."""
    best = jnp.max(top, axis=1, keepdims=True)
    total = total * jax.lax.exp2((top - best) * rate)
    return best, jnp.sum(total, axis=1, keepdims=True)


def _kernel(
    tokens,  # SMEM [R] i32
    logits,  # HBM [R, V] bf16
    rates,  # [R, 1] f32
    lanes,  # [R, 1] i32: each token's column in its 128-column piece
    stats,  # [R, 128] f32: the row's top in lane 0, its total in the others
    picked,  # [R, 128] f32: z[token], over the lanes
    zb,  # [depth, block, tile] bf16
    pairs,  # [2R, 128] bf16: each token's piece of its even-odd pair of rows
    tops,  # [block, 128] f32
    totals,  # [block, 128] f32
    zsem,  # DMA [depth]
    psem,  # DMA
):
    rows, cols = logits.shape
    block, tile = zb.shape[1:]
    tiles, blocks = cols // tile, rows // block

    def copy(i):
        at = (
            pl.ds(pl.multiple_of(i // tiles * block, block), block),
            pl.ds(pl.multiple_of(i % tiles * tile, LANES), tile),
        )
        s = i % _DEPTH
        return pltpu.make_async_copy(logits.at[at], zb.at[s], zsem.at[s])

    def fetch(r, carry):
        # A bf16 row alone is no DMA slice.
        at = (
            pl.ds(pl.multiple_of(r // 2 * 2, 2), 2),
            pl.ds(pl.multiple_of(tokens[r] // LANES * LANES, LANES), LANES),
        )
        pltpu.make_async_copy(logits.at[at], pairs.at[pl.ds(2 * r, 2)], psem).start()
        return carry

    def score(i, carry):
        mine = pl.ds(pl.multiple_of(i // tiles * block, block), block)
        fresh = i % tiles == 0
        copy(i).wait()

        def piece(p):
            return zb[i % _DEPTH, :, pl.ds(p * LANES, LANES)].astype(jnp.float32)

        top = jnp.where(fresh, LOWEST, tops[...])
        new = top
        for p in range(tile // LANES):
            new = jnp.maximum(new, piece(p))
        total = jnp.where(fresh, 0.0, totals[...])
        totals[...] = fold(piece, tile // LANES, new, top, total, rates[mine])
        tops[...] = new

        @pl.when(i + _DEPTH < blocks * tiles)
        def _():
            copy(i + _DEPTH).start()

        @pl.when(i % tiles == tiles - 1)
        def _():
            best, summed = reduce_lanes(tops[...], totals[...], rates[mine])
            lane = jax.lax.broadcasted_iota(jnp.int32, tops.shape, 1)
            stats[mine] = jnp.where(lane == 0, best, summed)

        return carry

    for i in range(_DEPTH):
        copy(i).start()
    jax.lax.fori_loop(0, rows, fetch, 0, unroll=8)
    jax.lax.fori_loop(0, blocks * tiles, score, 0)
    # DMA semaphores count bytes: one wait the size of all the copies.
    pltpu.make_async_copy(pairs, pairs, psem).wait()
    row, lane = (
        jax.lax.broadcasted_iota(jnp.int32, (rows, 2 * rows), axis) for axis in (0, 1)
    )
    keep = jnp.where(lane == 2 * row + row % 2, 1.0, 0.0).astype(pairs.dtype)
    # 0 * inf is NaN: a masked or broken row would spoil every row's sum.
    # (No Mosaic lowering for `isfinite` on bf16.)
    limits, live = jnp.finfo(pairs.dtype), pairs[...]
    live = jnp.where(jnp.abs(live) <= limits.max, live, limits.min)
    piece = jnp.dot(keep, live, preferred_element_type=jnp.float32)
    lane = jax.lax.broadcasted_iota(jnp.int32, piece.shape, 1)
    at_token = jnp.where(lane == lanes[...], piece, 0.0)
    picked[...] = jnp.broadcast_to(
        jnp.sum(at_token, axis=1, keepdims=True), picked.shape
    )


def is_supported(shape: tuple[int, ...]) -> bool:
    return len(shape) == 2 and shape[1] % _TILE == 0


def softmax_stats(
    logits: jax.Array, temperatures: jax.Array, tokens: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``(top, total, z[token])`` of each row of bf16 [rows, vocab]
    ``logits`` at its [rows] f32 temperature (> 0), for its int32 token: [rows]
    f32 each, ``top`` and ``z`` before the division by the temperature."""
    rows, vocab = logits.shape
    assert logits.dtype == jnp.bfloat16 and is_supported(logits.shape)
    padded = -(-rows // 16) * 16  # bf16 packs 16 rows to a register
    block = next(b for b in _BLOCKS if padded % b == 0)

    def fit(x):
        return jnp.pad(x, ((0, padded - rows), (0, 0))) if padded > rows else x

    tokens = fit(jnp.clip(tokens.astype(jnp.int32), 0, vocab - 1)[:, None])
    f32, vmem = jnp.float32, pl.BlockSpec(memory_space=pltpu.VMEM)
    out = jax.ShapeDtypeStruct((padded, LANES), f32)
    stats, picked = pl.pallas_call(
        _kernel,
        out_shape=(out, out),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM), vmem, vmem],
            out_specs=(vmem, vmem),
            scratch_shapes=[
                pltpu.VMEM((_DEPTH, block, _TILE), logits.dtype),
                pltpu.VMEM((2 * padded, LANES), logits.dtype),
                pltpu.VMEM((block, LANES), f32),
                pltpu.VMEM((block, LANES), f32),
                pltpu.SemaphoreType.DMA((_DEPTH,)),
                pltpu.SemaphoreType.DMA,
            ],
        ),
        name=f"softmax_stats_m{padded}",
    )(
        tokens[:, 0],
        pltpu.with_memory_space_constraint(fit(logits), pltpu.HBM),
        fit(rate(temperatures)[:, None]),
        tokens % LANES,
    )
    return stats[:rows, 0], stats[:rows, 1], picked[:rows, 0]
