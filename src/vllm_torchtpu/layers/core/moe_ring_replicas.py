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
group's replicated experts in id order. A rank then keeps the routes of the experts
placed on its group, as local ids into its weights (-1 for the others).

The expert computation is unchanged; only which group runs an expert moves,
per step, with the routing of that step.
"""

import jax
import jax.numpy as jnp

# An expert's work is its routed rows plus this many for loading its weights:
# a load costs about as much as this many rows of its matmuls (fp8 weights at
# ~1.1 bytes and 2 flops per weight per row, against tpu7x's ~600 flop/byte
# balance of MXU to HBM). Decode work is then about the touched-expert count,
# and a prefill chunk's, where every expert is touched, its rows.
ROWS_PER_EXPERT_LOAD = 256


# Levels tried for the busiest group, evenly from the mean to the busiest load.
_LEVELS = 64


def _ring_flow(load: jax.Array, movable: jax.Array, mean: jax.Array) -> jax.Array:
    """Work each group hands to the next, ``[groups]``: the smallest flows that
    bring every group to the lowest level a group's own movable work allows.

    For a level T, group g hands on what it holds above T, received work
    included: flow_g = max(0, load_g + flow_{g-1} - T), around the ring twice
    so a wrap-around settles. T is feasible when no group must hand on more
    than its own movable work (received experts do not move again).
    """
    groups = load.shape[0]
    levels = mean + (load.max() - mean) * jnp.arange(_LEVELS) // (_LEVELS - 1)
    flows = [jnp.zeros_like(levels)] * groups
    for step in range(2 * groups):
        g = step % groups
        flows[g] = jnp.maximum(0, load[g] + flows[g - 1] - levels)
    flows = jnp.stack(flows, axis=1)  # [levels, groups]
    # The busiest load is always feasible (no flow), so a level is found.
    lowest = jnp.argmax((flows <= movable).all(axis=1))
    return flows[lowest]


def ring_replica_local_ids(
    topk_ids: jax.Array,
    experts_start: jax.Array,
    *,
    num_groups: int,
    experts_per_group: int,
    replicas: int,
    rows_per_expert_load: int = ROWS_PER_EXPERT_LOAD,
) -> jax.Array:
    """Local ids of this rank's routes under ring replication, -1 elsewhere.

    Args:
        topk_ids: int ``[tokens, topk]`` global expert ids, identical on every
            rank (every route of the call, padding rows included, since the
            grouped matmuls compute those too).
        experts_start: 0-d int32, the first global expert of this rank's group
            (traced data, so every rank compiles one program).
        num_groups: expert groups on the ring.
        experts_per_group: experts each group owns.
        replicas: trailing experts of each group also held by the next group.
        rows_per_expert_load: work of loading an expert, in routed rows.

    Returns:
        int32 ``[tokens, topk]``: an index into ``[own; replicated]`` local
        experts where this rank's group runs the route, else -1.
    """
    if not 0 < replicas <= experts_per_group:
        raise ValueError(f"replicas={replicas} outside (0, {experts_per_group}]")
    groups, per_group = num_groups, experts_per_group
    first_replica = per_group - replicas
    ids = topk_ids.astype(jnp.int32)

    # A compare-and-sum: one fused reduction, with no colliding scatter updates.
    experts = jnp.arange(groups * per_group, dtype=jnp.int32)
    counts = (ids.reshape(-1, 1) == experts).sum(axis=0, dtype=jnp.int32)
    work = counts + jnp.where(counts > 0, rows_per_expert_load, 0)
    work = work.reshape(groups, per_group)
    load = work.sum(axis=1) * groups  # scaled by `groups`: the mean is integral
    movable = work[:, first_replica:]
    flow = _ring_flow(load, movable.sum(axis=1) * groups, load.sum() // groups)
    passed = jnp.cumsum(movable, axis=1) - movable
    # An expert moves when the flow reaches the middle of its work.
    moved = (movable > 0) & ((2 * passed + movable) * groups <= 2 * flow[:, None])

    group = experts_start.astype(jnp.int32) // per_group
    home, offset = ids // per_group, ids % per_group
    replica = offset - first_replica
    is_moved = (replica >= 0) & moved.reshape(-1)[
        home * replicas + jnp.maximum(replica, 0)
    ]
    placed = jnp.where(is_moved, (home + 1) % groups, home)
    local = jnp.where(is_moved, per_group + replica, offset)
    return jnp.where(placed == group, local, -1)
