# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runtime boundaries between contiguous v7x FP8 decode groups."""

import math

import jax
import jax.numpy as jnp

from .fp8 import tuned


def slot_layout(bucket_rows: int) -> tuple[int, int]:
    """Return the fixed scorer stride and the number of groups to schedule."""
    query_tile = tuned.PACKED_FP8_MQA_CONFIG.query_tile
    sc = tuned.V7X_SPARSE_CORE
    chunk = math.lcm(query_tile, sc.num_cores * sc.num_subcores)
    # Leave enough groups for a chunk-sized split that respects request boundaries.
    min_packed_rows = chunk - query_tile + 1
    return chunk, math.ceil(bucket_rows / min_packed_rows)


def pipeline(score, select, lengths, bounds, valid):
    """Only the score cursor orders producers. Select consumes its own scores."""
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
    cursor = bounds[0]
    selections = []
    for slot in range(slots):
        live = bounds[slot + 1] - bounds[slot]
        advance = slot + 1 < slots
        with jax.named_scope(f"score_g{slot}"):
            result = score(
                cursor,
                capacity,
                live_rows=live,
                group_breaks=breaks,
                emit_next_start=advance,
            )
        if advance:
            cursor = result[2]
        local = jnp.minimum(bounds[slot] + jnp.arange(capacity), lengths.size - 1)
        with jax.named_scope(f"select_g{slot}"):
            selections.append(select(result[:2], lengths[local], live_rows=live))

    rows = jnp.arange(lengths.size, dtype=jnp.int32)
    group = (rows[:, None] >= bounds[1:-1]).sum(axis=1)
    physical = group * capacity + rows - bounds[group]

    def unpack(*groups):
        return jnp.where(valid[:, None], jnp.concatenate(groups)[physical], -1)

    return jax.tree.map(unpack, *selections)
