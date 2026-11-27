# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Hot-expert replicas of the decoder's routed experts (``KernelConfig.routed_expert_replica_shapes``).

The decoder's MoE waits for the slowest of its 8 EP groups (cores ``4 g .. 4 g + 3``, experts ``112 g ..``).

* **Replicas.** Each group's last ``R = SLOTS`` local experts, ``112 g + 112 - R + i``, have a copy on group
  ``(g + 1 + i % 7) % 8`` in its local slot ``112 + i``: a fixed id pattern, not a routing statistic.
* **Copy choice.** Every core computes the same choice each step from the router's histogram over the live rows. A visit
  of ``n`` rows costs ``20 (p >> 1) + 13 (p & 1) + 1``, ``p = ceil(n / 8)``. The group loads start at their non-hot
  visits; round ``i`` then moves expert ``(g, i)``'s whole visit to its copy where the copy group's load is lower than
  the home group's, for the 8 groups at once, and adds the round's visits to the loads.
* **Visits.** A core visits its non-hot experts, the hot ones that stayed home, then the copies it was given. The
  partials are reduced as before, so which core's BF16 partial holds a hot expert depends on the step's other rows.
"""

from __future__ import annotations

import functools

from vllm_torchtpu.megakernel.kimi_k3.config import active as _config

GROUPS = 8  # EP groups
HOME = 112  # own experts a core
EXPERTS = GROUPS * HOME
PART = 128  # router columns a score part
ROUTES_LANE = EXPERTS  # the hot routes' lanes in the router's [rows, 1024] score workspace
SLOTS = 16  # replica slots a core


def slots() -> int:
    """Replica slots a core holds (0: off)."""
    return SLOTS if _config().routed_expert_replica_shapes else 0


def source(rank: int, slot: int, replicas: int, tensor_parallel: int = 4) -> tuple[int, int]:
    """(rank, local expert) whose weights replica ``slot`` of ``rank`` copies: the same TP quarter of the home group."""
    group, quarter = divmod(rank, tensor_parallel)
    return ((group - 1 - slot % 7) % GROUPS) * tensor_parallel + quarter, HOME - replicas + slot


def _block(group: int, replicas: int) -> int:
    """First lane of ``group``'s hot experts in its score part (the 8 groups' hot blocks are disjoint lanes)."""
    return (HOME - replicas - 16 * group) % PART


def hot_routes(picked_parts, probability_parts, live_rows, group, replicas):
    """The copy choice and this core's hot routes, inside the router: ``[rows, 128]`` FP32, lane ``s`` the probability of
    the row's pick of local expert ``s`` where this core visits it (``112 - R <= s < 112 + R``), -1 elsewhere.

    ``picked_parts`` / ``probability_parts``: the 7 score parts' ``[rows, 128]`` pick masks and router probabilities;
    ``live_rows``: [rows] bool or None; ``group``: this core's EP group (traced).
    """
    import jax
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu

    i32 = jnp.int32
    rows = picked_parts[0].shape[0]
    first = HOME - replicas  # first hot local id
    lane = jax.lax.broadcasted_iota(i32, (rows, PART), 1)
    lane1 = jax.lax.broadcasted_iota(i32, (1, PART), 1)
    sub8 = jax.lax.broadcasted_iota(i32, (GROUPS, PART), 0)
    lane8 = jax.lax.broadcasted_iota(i32, (GROUPS, PART), 1)

    def visit_cost(n):  # in the stream's passes of n rows (0: no visit)
        p = (n + 7) >> 3
        return jnp.where(n > 0, 20 * (p >> 1) + 13 * (p & 1) + 1, 0)

    # 0/1 int32 tiles throughout (bool tiles only as select conditions).
    picked = [jnp.where(p, 1, 0) for p in picked_parts]
    if live_rows is not None:
        live = jnp.where(live_rows, 1, 0)[:, None]
        picked = [p * live for p in picked]
    cost = [visit_cost(jnp.sum(p, axis=0, keepdims=True)) for p in picked]  # [1, 128] a part
    # Each group's load from its non-hot experts (columns 112 g .. 112 g + first - 1, at most two groups a part).
    load = jnp.zeros((GROUPS, PART), i32)
    for k in range(len(picked)):
        for g in range(GROUPS):
            lo, hi = max(HOME * g - PART * k, 0), min(HOME * g + first - PART * k, PART)
            if lo < hi:
                total = jnp.sum(jnp.where((lane1 >= lo) & (lane1 < hi), cost[k], 0), axis=1, keepdims=True)
                load = load + jnp.where(sub8 == g, total, 0)
    # The hot experts in one lane tile: group g's block at lanes _block(g) .. + replicas, taken from its part.
    hot_picked, hot_probability, hot_cost = 0, 0.0, 0
    for g in range(GROUPS):
        k = (HOME * g + first) // PART
        b = _block(g, replicas)
        block = (lane >= b) & (lane < b + replicas)
        block1 = (lane1 >= b) & (lane1 < b + replicas)
        hot_picked = jnp.where(block, picked[k], hot_picked)
        hot_probability = jnp.where(block, probability_parts[k], hot_probability)
        hot_cost = jnp.where(block1, cost[k], hot_cost)
    # Round inputs: row g, lane i = the cost of hot expert (g, i).
    cost8 = jnp.zeros((GROUPS, PART), i32)
    for g in range(GROUPS):
        shift = (PART - _block(g, replicas)) % PART
        row = pltpu.roll(hot_cost, shift, 1) if shift else hot_cost
        cost8 = jnp.where(sub8 == g, jnp.broadcast_to(row, (GROUPS, PART)), cost8)
    moved8 = jnp.zeros((GROUPS, PART), i32)
    for i in range(replicas):
        o = 1 + i % 7
        c = jnp.broadcast_to(jnp.sum(jnp.where(lane8 == i, cost8, 0), axis=1, keepdims=True), (GROUPS, PART))
        home = load <= pltpu.roll(load, GROUPS - o, 0)  # [g]: load[g] <= load[(g + o) % 8]
        load = load + jnp.where(home, c, 0) + pltpu.roll(jnp.where(home, 0, c), o, 0)
        moved8 = jnp.where(lane8 == i, 1 - home.astype(i32), moved8)
    # Which hot lanes this core visits: its group's that stayed home, and the copies it hosts that moved.
    take = jnp.zeros((1, PART), i32)
    for g in range(GROUPS):
        b = _block(g, replicas)
        moved = pltpu.roll(moved8[g:g + 1, :], b, 1) if b else moved8[g:g + 1, :]
        i = lane1 - b
        mod7 = i - 7 * (i >= 7).astype(i32) - 7 * (i >= 14).astype(i32)
        copy_group = (g + 1 + mod7) & (GROUPS - 1)
        mine = jnp.where(moved != 0, jnp.where(copy_group == group, 1, 0), jnp.where(group == g, 1, 0))
        take = jnp.where((lane1 >= b) & (lane1 < b + replicas), mine, take)
    routes = jnp.where((take > 0) & (hot_picked > 0), hot_probability, -1.0)
    # The home block onto lanes first .. 111; copy slot 112 + i's source block sits at lane first + 16 o + i, o = 1 + i % 7.
    routes = pltpu.roll(routes, 16 * group, 1)
    out = jnp.where((lane >= first) & (lane < HOME), routes, -1.0)
    for o in range(1, 8):
        own = [i for i in range(replicas) if 1 + i % 7 == o]
        shift = (replicas - 16 * o) % PART
        moved_lanes = pltpu.roll(routes, shift, 1) if shift else routes
        select = functools.reduce(jnp.logical_or, [lane == HOME + i for i in own])
        out = jnp.where(select, moved_lanes, out)
    return out
