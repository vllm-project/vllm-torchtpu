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
"""Per-step placement of ring-replicated experts under expert parallelism.

The experts sit on ``num_groups`` groups of ``experts_per_group`` consecutive
experts (linear EP placement), and every group also holds a copy of the last
``replicas`` experts of the previous group, in ring order. Each group's local
weights are ``[its own experts; the previous group's replicated experts]``.

On every call, each rank computes the same placement from the global top-k
ids, so every route is computed exactly once: the groups' routed work is
levelled by moving touched replicated experts to their second group, along
the smallest ring flow that brings the busiest group lowest, taking each
group's replicated experts in id order. A rank then keeps the routes of
the experts placed on its group, as local ids into its weights (-1 for the
others). The expert computation is unchanged; only which group runs an
expert moves, per step, with the routing of that step.

It is one VMEM-resident Pallas call: as a chain of XLA ops the same integer
arithmetic is ~15 small kernels, which cost more than their work in a decode
layer.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# An expert's work is its routed rows plus this many for loading its weights:
# a load costs about as much as this many rows of its matmuls (fp8 weights at
# ~1.1 bytes and 2 flops per weight per row, against tpu7x's ~600 flop/byte
# balance of MXU to HBM). Decode work is then about the touched-expert count,
# and a prefill chunk's, where every expert is touched, its rows.
ROWS_PER_EXPERT_LOAD = 256
# Routes counted per pass: a [rows, experts] int32 accumulator stays small.
_CHUNK_ROWS = 256
# Levels tried for the busiest group, one per lane: mean + k/128 of the way to
# the busiest load, the last lane the busiest load itself.
_LEVEL_BITS = 7
_LEVELS = 1 << _LEVEL_BITS
# The ids and the local ids sit whole in VMEM, each int32 [tokens, topk] row
# padded to a 128-lane tile (512 bytes): 8 MiB in all at this many tokens.
MAX_TOKENS = 8192


def _group_of(x: jax.Array, groups: int, per_group: int) -> jax.Array:
    group = jnp.zeros_like(x)
    for g in range(1, groups):
        group += (x >= g * per_group).astype(jnp.int32)
    return group


def _select(index: jax.Array, values: list[jax.Array]) -> jax.Array:
    out = jnp.zeros_like(index)
    for g, value in enumerate(values):
        out = jnp.where(index == g, value, out)
    return out


def _kernel(
    group_ref,
    ids_ref,
    out_ref,
    *,
    groups: int,
    per_group: int,
    replicas: int,
    rows_per_expert_load: int,
):
    rows, topk = ids_ref.shape
    experts = groups * per_group
    first_replica = per_group - replicas
    lane = lax.broadcasted_iota(jnp.int32, (1, experts), 1)

    def count(ids: jax.Array) -> jax.Array:
        hits = jnp.zeros((ids.shape[0], experts), jnp.int32)
        for k in range(topk):
            hits += (ids[:, k : k + 1] == lane).astype(jnp.int32)
        return jnp.sum(hits, axis=0, keepdims=True)

    full, tail = divmod(rows, _CHUNK_ROWS)
    counts = jnp.zeros((1, experts), jnp.int32)
    if full:

        def body(i, acc):
            start = pl.multiple_of(i * _CHUNK_ROWS, _CHUNK_ROWS)
            return acc + count(ids_ref[pl.ds(start, _CHUNK_ROWS), :])

        counts = lax.fori_loop(0, full, body, counts)
    if tail:
        counts += count(ids_ref[pl.ds(full * _CHUNK_ROWS, tail), :])

    work = counts + jnp.where(counts > 0, rows_per_expert_load, 0)
    lane_group = _group_of(lane, groups, per_group)
    replica_lane = lane - lane_group * per_group >= first_replica
    movable = jnp.where(replica_lane, work, 0)
    load = [jnp.sum(jnp.where(lane_group == g, work, 0)) for g in range(groups)]
    group_movable = [
        jnp.sum(jnp.where(lane_group == g, movable, 0)) for g in range(groups)
    ]
    # Scaled by `groups` so the mean is integral. For a level T, group g hands
    # g + 1 what it holds above T, received work included:
    # flow_g = max(0, load_g + flow_{g-1} - T), around the ring twice so a
    # wrap-around settles. T is feasible when no group must hand on more than
    # its own replicated work (received experts do not move again). The
    # levels, from the mean to the busiest load, sit on lanes; the lowest
    # feasible one sets the flows (the busiest load always is: no flow).
    mean = functools.reduce(jnp.add, load)
    load = [x * groups for x in load]
    busiest = functools.reduce(jnp.maximum, load)
    level_lane = lax.broadcasted_iota(jnp.int32, (1, _LEVELS), 1)
    step_up = lax.shift_right_logical((busiest - mean) * level_lane, _LEVEL_BITS)
    levels = jnp.where(level_lane == _LEVELS - 1, busiest, mean + step_up)
    flows = [jnp.zeros_like(levels)] * groups
    for step in range(2 * groups):
        g = step % groups
        flows[g] = jnp.maximum(0, load[g] + flows[g - 1] - levels)
    feasible = functools.reduce(
        jnp.logical_and, [f <= m * groups for f, m in zip(flows, group_movable)]
    )
    lowest = jnp.min(jnp.where(feasible, level_lane, _LEVELS - 1))
    flow = _select(
        lane_group,
        [jnp.sum(jnp.where(level_lane == lowest, f, 0)) for f in flows],
    )
    # Running sum of the movable work over lanes, less the groups before.
    running_movable = movable
    shift = 1
    while shift < experts:
        rolled = pltpu.roll(running_movable, shift, axis=1)
        running_movable += jnp.where(lane >= shift, rolled, 0)
        shift *= 2
    before, earlier = [], jnp.int32(0)
    for g in range(groups):
        before.append(earlier)
        earlier = earlier + group_movable[g]
    passed = running_movable - movable - _select(lane_group, before)
    # Group g moves the replicated experts the flow reaches the middle of: a
    # prefix of its replicated lanes (the running work only grows), untouched
    # ones included.
    moved = replica_lane & ((2 * passed + movable) * groups <= 2 * flow)
    moves = [jnp.sum(jnp.where((lane_group == g) & moved, 1, 0)) for g in range(groups)]
    group = group_ref[0]

    def place(ids: jax.Array) -> jax.Array:
        home = _group_of(ids, groups, per_group)
        offset = ids - home * per_group
        replica = offset - first_replica
        is_moved = (replica >= 0) & (replica < _select(home, moves))
        placed = jnp.where(is_moved, jnp.where(home == groups - 1, 0, home + 1), home)
        local = jnp.where(is_moved, per_group + replica, offset)
        return jnp.where(placed == group, local, -1)

    if full:

        @pl.loop(0, full)
        def _(i):
            start = pl.multiple_of(i * _CHUNK_ROWS, _CHUNK_ROWS)
            out_ref[pl.ds(start, _CHUNK_ROWS), :] = place(
                ids_ref[pl.ds(start, _CHUNK_ROWS), :]
            )

    if tail:
        out_ref[pl.ds(full * _CHUNK_ROWS, tail), :] = place(
            ids_ref[pl.ds(full * _CHUNK_ROWS, tail), :]
        )


def ring_replica_local_ids(
    topk_ids: jax.Array,
    experts_start: jax.Array,
    *,
    num_groups: int,
    experts_per_group: int,
    replicas: int,
    rows_per_expert_load: int = ROWS_PER_EXPERT_LOAD,
    interpret: bool = False,
) -> jax.Array:
    """Local ids of this rank's routes under ring replication, -1 elsewhere.

    Args:
        topk_ids: int ``[tokens, topk]`` non-negative global expert ids,
            identical on every rank (every route of the call, padding rows
            included, since the grouped matmuls compute those too).
        experts_start: 0-d int32, the first global expert of this rank's group
            (traced data, so every rank compiles one program).
        num_groups: expert groups on the ring.
        experts_per_group: experts each group owns.
        replicas: trailing experts of each group also held by the next group.
        rows_per_expert_load: work of loading an expert, in routed rows.
        interpret: run the kernel on the host, for tests without a TPU.

    Returns:
        int32 ``[tokens, topk]``: an index into ``[own; replicated]`` local
        experts where this rank's group runs the route, else -1.
    """
    if not 0 < replicas <= experts_per_group:
        raise ValueError(f"replicas={replicas} outside (0, {experts_per_group}]")
    if topk_ids.shape[0] > MAX_TOKENS:
        raise ValueError(
            f"Ring-replica placement holds {topk_ids.shape[0]} tokens' routes in "
            f"VMEM; it takes at most {MAX_TOKENS} (--max-num-batched-tokens)."
        )
    kernel = functools.partial(
        _kernel,
        groups=num_groups,
        per_group=experts_per_group,
        replicas=replicas,
        rows_per_expert_load=rows_per_expert_load,
    )
    group = lax.div(experts_start.astype(jnp.int32), experts_per_group).reshape(1)
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(topk_ids.shape, jnp.int32),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        interpret=interpret,
    )(group, topk_ids.astype(jnp.int32))
