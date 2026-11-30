# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runtime boundaries between contiguous v7x FP8 decode groups."""

import math
from functools import partial

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from .fp8 import tuned


def slot_layout(bucket_rows: int) -> tuple[int, int]:
    """Return the fixed scorer stride and the number of groups to schedule."""
    query_tile = tuned.PACKED_FP8_MQA_CONFIG.query_tile
    sc = tuned.V7X_SPARSE_CORE
    chunk = math.lcm(query_tile, sc.num_cores * sc.num_subcores)
    # Leave enough groups for a chunk-sized split that respects request boundaries.
    min_packed_rows = chunk - query_tile + 1
    return chunk, math.ceil(bucket_rows / min_packed_rows)


def branches(score, select, lengths, bounds, output):
    """Build independent score and selection calls for each live group count."""
    capacity = lengths.shape[0]
    chunk, slots = slot_layout(capacity)
    if bounds.shape != (slots + 1,):
        raise ValueError(
            "Grouped decode needs one row boundary per slot plus the start"
        )
    # Preserve the fixed scorer's query-tile breaks inside the new groups.
    breaks = jnp.minimum(
        jnp.arange(chunk, capacity, chunk, dtype=jnp.int32), bounds[-1]
    )
    live = jnp.diff(bounds)
    active = live > 0
    # Sort empty slots to the end. The first count entries keep their row order.
    order = jnp.sort(jnp.where(active, jnp.arange(slots), slots - 1))
    count = active.astype(jnp.int32).sum()

    @jax.jit
    def produce(start, size):
        *scores, end = score(
            start, capacity, live_rows=size, group_breaks=breaks, emit_next_start=True
        )
        return (scores[0] if len(scores) == 1 else tuple(scores)), end

    @jax.jit
    def consume(pair, start, size):
        return select(pair, lengths, live_rows=size, row_start=start)

    def run(n):
        starts, sizes = bounds[order[:n]], live[order[:n]]
        # A scalar from each scorer preserves the scheduler's group order.
        start = bounds[0]
        groups = []
        for i in range(n):
            pair, start = produce(start, sizes[i])
            groups.append(consume(pair, starts[i], sizes[i]))
        cuts = jnp.concatenate((starts, bounds[-1:], jnp.array([capacity], jnp.int32)))
        return _pack_rows(cuts, (*groups, output))

    return count, (lambda: output, *(partial(run, n) for n in range(1, slots + 1)))


def _pack_rows(bounds, groups):
    """DMA the live prefix of each group and the final padding into row order."""
    lanes = pltpu.get_tpu_info().num_lanes

    def align(x):
        padding = -x.shape[1] % lanes
        return jnp.pad(x, ((0, 0), (0, padding))) if padding else x

    aligned = jax.tree.map(align, groups)
    template = jax.tree.leaves(aligned[-1])
    values = tuple(
        tuple(x.ravel() for x in jax.tree.leaves(group)) for group in aligned
    )
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)

    def kernel(cuts, inputs, *refs):
        *outputs, sem = refs

        def copy(start, size, src, dst, width):
            @pl.when(size > 0)
            def move():
                pltpu.async_copy(
                    src.at[pl.ds(0, size * width)],
                    dst.at[pl.ds(start * width, size * width)],
                    sem,
                ).wait()

        for i, group in enumerate(inputs):
            start = cuts[i]
            size = cuts[i + 1] - start
            for src, dst, array in zip(group, outputs, template):
                copy(start, size, src, dst, array.shape[1])

    packed = pl.pallas_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct((x.size,), x.dtype) for x in template),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=(jax.tree.map(lambda _: hbm, values),),
            out_specs=(hbm,) * len(template),
            scratch_shapes=(pltpu.SemaphoreType.DMA,),
        ),
        name="indexer_pack_group_rows",
    )(bounds, values)
    rows = jax.tree.unflatten(
        jax.tree.structure(groups[-1]),
        [array.reshape(t.shape) for array, t in zip(packed, template)],
    )
    return jax.tree.map(lambda x, original: x[:, : original.shape[1]], rows, groups[-1])
