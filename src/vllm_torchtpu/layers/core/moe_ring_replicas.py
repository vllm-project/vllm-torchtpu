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
the ring flow that brings every group to the mean, taking each group's
replicated experts in id order (as far as its own replicated work allows).
A rank then keeps the routes of the experts placed on its group, as local
ids into its weights (-1 for the others).

The expert computation is unchanged; only which group runs an expert moves,
per step, with the routing of that step.
"""

import jax
import jax.numpy as jnp
from jax import lax

# An expert's work is its routed rows plus this many for loading its weights:
# a load costs about as much as this many rows of its matmuls (fp8 weights at
# ~1.1 bytes and 2 flops per weight per row, against tpu7x's ~600 flop/byte
# balance of MXU to HBM). Decode work is then about the touched-expert count,
# and a prefill chunk's, where every expert is touched, its rows.
ROWS_PER_EXPERT_LOAD = 256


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
    # Non-negative throughout: truncating division and remainder.
    ids = topk_ids.astype(jnp.int32)

    # A compare-and-sum: one fused reduction, with no colliding scatter updates.
    experts = jnp.arange(groups * per_group, dtype=jnp.int32)
    counts = (ids.reshape(-1, 1) == experts).sum(axis=0, dtype=jnp.int32)
    work = counts + jnp.where(counts > 0, rows_per_expert_load, 0)
    work = work.reshape(groups, per_group)
    # Scaled by `groups` so the mean is integral. flow[g], the work group g
    # hands to g + 1, levels the ring when load_g - flow_g + flow_{g-1} is the
    # mean for every g: the running excess over the mean, shifted so the
    # smallest flow is zero. A group hands on only its own replicated experts.
    load = work.sum(axis=1) * groups
    excess = _running_sum(load - load.sum() // groups)
    flow = excess - excess.min()
    movable = work[:, first_replica:]
    passed = _running_sum(movable) - movable
    # Group g moves its first moves[g] replicated experts: those the flow
    # reaches the middle of (a prefix, as the running work only grows).
    moves = ((2 * passed + movable) * groups <= 2 * flow[:, None]).sum(axis=1)

    group = lax.div(experts_start.astype(jnp.int32), per_group)
    home = lax.div(ids, per_group)
    offset = ids - home * per_group
    replica = offset - first_replica
    # moves[home] as a select chain: a gather of it is slow on TPU.
    home_moves = jnp.zeros_like(ids)
    for g in range(groups):
        home_moves = jnp.where(home == g, moves[g], home_moves)
    is_moved = (replica >= 0) & (replica < home_moves)
    placed = jnp.where(is_moved, lax.rem(home + 1, groups), home)
    local = jnp.where(is_moved, per_group + replica, offset)
    return jnp.where(placed == group, local, -1)


def _running_sum(x: jax.Array) -> jax.Array:
    """Inclusive running sum over the last axis, as one masked reduction
    (the axis is short; a cumsum lowers to a separate reduce-window)."""
    n = x.shape[-1]
    upto = jnp.arange(n)[:, None] >= jnp.arange(n)[None, :]  # [i, j]: j <= i
    return jnp.where(upto, x[..., None, :], 0).sum(axis=-1)
