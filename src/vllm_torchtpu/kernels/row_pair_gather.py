# SPDX-License-Identifier: Apache-2.0
"""Rows of a BF16 table gathered by DMA, a row pair at a time.

XLA gathers ``[tokens, 5120]`` BF16 embedding rows at ~50-105 ns a row. A DMA
moves whole rows instead, but a single BF16 row is half of a packed sublane,
which a DMA cannot address: each token copies the row pair holding its row
(as `markov_sampling` does) and keeps the half its id selects. Bit-exact.
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Tokens per grid step; the next step's row pairs are fetched behind this one.
TILE = 128
# A group of GROUP tokens with one id (padding) copies one row pair: copies of
# one row pair from HBM serialize (1024 tokens of one id: 83 us vs 24 us).
GROUP = 16


def supports(rows: int, width: int, tokens: int) -> bool:
    return (
        rows % 2 == 0 and rows >= 2 * GROUP and width % 128 == 0 and tokens % TILE == 0
    )


def _kernel(ids_ref, same_ref, odd_ref, table_ref, out_ref, pairs, sems):
    step, steps = pl.program_id(0), pl.num_programs(0)
    last = table_ref.shape[0] - 1
    groups = TILE // GROUP

    def pair_copy(tile, slot, i, count):
        row = jnp.clip(ids_ref[tile * TILE + i], 0, last)
        return pltpu.make_async_copy(
            table_ref.at[pl.ds(pl.multiple_of(row & -2, 2), 2 * count)]
            if count == 1
            else table_ref.at[pl.ds(0, 2 * count)],
            pairs.at[slot, pl.ds(pl.multiple_of(2 * i, 2), 2 * count)],
            sems.at[slot],
        )

    def each_group(tile, slot, on_one, on_all):
        # 0/1-trip loops branch; a `pl.when` around DMAs is predicated.
        def group(g, carry):
            same = same_ref[tile * groups + g]
            jax.lax.fori_loop(0, same, lambda _, c: (on_one(g), c)[1], 0)
            jax.lax.fori_loop(0, 1 - same, lambda _, c: (on_all(g), c)[1], 0)
            return carry

        jax.lax.fori_loop(0, groups, group, 0)

    def fetch(tile, slot):
        def every(g):
            for i in range(GROUP):
                pair_copy(tile, slot, g * GROUP + i, 1).start()

        each_group(
            tile, slot, lambda g: pair_copy(tile, slot, g * GROUP, 1).start(), every
        )

    @pl.when(step == 0)
    def _():
        fetch(0, 0)

    @pl.when(step + 1 < steps)
    def _():
        fetch(step + 1, (step + 1) % 2)

    slot = step % 2
    # The semaphore counts bytes: wait for one pair, or a group's pairs at once.
    each_group(
        step,
        slot,
        lambda g: pair_copy(step, slot, g * GROUP, 1).wait(),
        lambda g: pair_copy(step, slot, g * GROUP, GROUP).wait(),
    )
    words = pltpu.bitcast(pairs[slot], jnp.uint32)  # row pair i in row i
    for g in range(groups):
        block = words[g * GROUP : (g + 1) * GROUP]
        first = jnp.broadcast_to(block[:1], block.shape)
        same = same_ref[step * groups + g] == 1
        odd = jnp.broadcast_to(odd_ref[g * GROUP : (g + 1) * GROUP, :], block.shape)
        block = jnp.where(same, first, block)
        half = jnp.where(odd == 1, block >> 16, block & 0xFFFF)
        # A bit move, not a float conversion: NaN payloads and subnormals stay.
        out_ref[g * GROUP : (g + 1) * GROUP, :] = pltpu.bitcast(
            half.astype(jnp.uint16), out_ref.dtype
        )


def gather_rows(table: jax.Array, ids: jax.Array) -> jax.Array:
    """``table[clip(ids)]`` for a BF16 ``[rows, width]`` table (rows even)."""
    rows, width = table.shape
    tokens = ids.shape[0]
    if table.dtype != jnp.bfloat16 or not supports(rows, width, tokens):
        raise ValueError(f"unsupported {table.dtype} {table.shape} for {tokens=}")
    ids = jnp.clip(ids.astype(jnp.int32), 0, rows - 1)
    grouped = ids.reshape(-1, GROUP)
    same = jnp.all(grouped == grouped[:, :1], axis=1).astype(jnp.int32)
    return pl.pallas_call(
        _kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(tokens // TILE,),
            in_specs=[
                pl.BlockSpec((TILE, 1), lambda i, *_: (i, 0)),
                pl.BlockSpec(memory_space=pl.ANY),
            ],
            out_specs=pl.BlockSpec((TILE, width), lambda i, *_: (i, 0)),
            scratch_shapes=[
                pltpu.VMEM((2, 2 * TILE, width), table.dtype),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct((tokens, width), table.dtype),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        name="row_pair_gather",
    )(ids, same, (ids & 1).reshape(-1, 1), table)
