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

A prefill call (``SPLIT_MIN_TOKENS`` up), whose work is routed rows, levels
them more finely: the replicated expert a group's flow ends inside is split
between the two groups by its routes' tokens (``_place_split_rows``).

Optionally (``partner``) each group's last expert also has a copy on its
partner group, ``num_groups / 2`` along the ring, after the replicas in the
partner's local weights. A prefill call first levels each partner pair with
the routes of that expert, then runs the ring flow: a group's hottest expert
(the rebalancer keeps it last) can then shed work along two edges. Decode
calls leave the copy idle.

It is one VMEM-resident Pallas call: as a chain of XLA ops the same integer
arithmetic is ~15 small kernels, which cost more than their work in a decode
layer. For the same reason ``ring_replica_onehot_routing`` goes on, in the
same call, to the operands of the decode one-hot MoE path (the counting sort
of the routes by local expert).
"""

import dataclasses
import functools
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.router_topk import GATHER_LANE_ROWS, select_gather_lanes

# An expert's work is its routed rows plus this many for loading its weights:
# a load costs about as much as this many rows of its matmuls (fp8 weights at
# ~1.1 bytes and 2 flops per weight per row, against tpu7x's ~600 flop/byte
# balance of MXU to HBM). Decode work is then about the touched-expert count,
# and a prefill chunk's, where every expert is touched, its rows.
ROWS_PER_EXPERT_LOAD = 256
# Routes counted per pass: a [rows, experts] int32 accumulator stays small.
_CHUNK_ROWS = 256
# The ids and the local ids sit whole in VMEM, each int32 [tokens, topk] row
# padded to a 128-lane tile (512 bytes): 8 MiB in all at this many tokens.
MAX_TOKENS = 8192
# From this many tokens (the call's padded bucket: prefill chunks, or a
# decode batch padded that far) a call levels routed rows, not experts: the
# expert a group's flow ends inside is split by rows between it and the next
# group. Smaller (decode) calls keep whole experts (their work is the
# touched-expert count).
SPLIT_MIN_TOKENS = 1024
# The one-hot routing's matmuls take route counts in 5-bit halves (exact in bf16).
ONEHOT_ROUTING_MAX_ROUTES = (1 << 10) - 1
# Candidate levels of the search, on lanes: the mean plus k / _LEVELS of the
# way to the busiest load (the last lane is the busiest: always feasible).
_LEVELS = 128
_LEVEL_BITS = _LEVELS.bit_length() - 1
# A prefill expert's weight load, in routed rows: there a routed row also
# costs its SparseCore dispatch and its combine, so a load weighs less than
# ROWS_PER_EXPERT_LOAD of them. Fitted to Inkling-2-Small's served mixed step
# (per-device dispatch + GMM + combine time against GMM rows): ~3.2 us per
# touched expert against ~0.05-0.07 us per routed row.
PREFILL_ROWS_PER_EXPERT_LOAD = 64


def _sorted_row_block(tokens: int) -> int:
    """Sorted rows per matmul and write-out of the one-hot routing. Each
    block's matmul takes in all the call's token rows and its copy out costs
    a round trip, so a call of few tokens takes small blocks: on tpu7x a
    16-token call ran 0.12 us faster on 16-row blocks than on 32, a 32-token
    call 0.5 us slower."""
    return 16 if tokens <= 16 else 32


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


def _group_work(
    counts,
    lane,
    rows_per_expert_load: int,
    *,
    groups: int,
    per_group: int,
    replicas: int,
):
    """Each expert's work (its routes plus a weight load if touched) by group:
    the lanes' groups, which lanes are replicated, their movable work, each
    group's load and movable total, and each lane's movable work before it in
    its group."""
    work = counts + jnp.where(counts > 0, rows_per_expert_load, 0)
    lane_group = _group_of(lane, groups, per_group)
    offset = lane - lane_group * per_group
    replica_lane = offset >= per_group - replicas
    movable = jnp.where(replica_lane, work, 0)
    load = [jnp.sum(jnp.where(lane_group == g, work, 0)) for g in range(groups)]
    group_movable = [
        jnp.sum(jnp.where(lane_group == g, movable, 0)) for g in range(groups)
    ]
    # Running sum of the movable work over its group's lanes: a scan within
    # each group, over a window as wide as the replicated lanes (the only
    # lanes with movable work).
    running_movable = movable
    shift = 1
    while shift < replicas:
        rolled = pltpu.roll(running_movable, shift, axis=1)
        running_movable += jnp.where(offset >= shift, rolled, 0)
        shift *= 2
    passed = running_movable - movable
    return lane_group, replica_lane, movable, load, group_movable, passed


def _level_flow(load, group_movable, lane_group, *, groups: int) -> jax.Array:
    """``_level_search``'s flows."""
    return _level_search(load, group_movable, lane_group, groups=groups)[0]


def _level_search(load, group_movable, lane_group, *, groups: int):
    """Each lane's group's flow, the work it hands to the next group, scaled
    by ``groups`` so the mean is integral, and the level it brings the groups
    to (likewise scaled). For a level T, group g hands g + 1
    what it holds above T, received work included:
    flow_g = max(0, load_g + flow_{g-1} - T), around the ring twice so a
    wrap-around settles. T is feasible when no group must hand on more than
    its own replicated work (received work does not move again). The levels,
    from the mean to the busiest load, sit on lanes; the lowest feasible one
    sets the flows (the busiest load always is: no flow)."""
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
    return flow, jnp.sum(jnp.where(level_lane == lowest, levels, 0))


def _count_routes(ids_ref, lane) -> jax.Array:
    """Each expert's routes in ``ids_ref``, on lanes: int32 ``[1, experts]``."""
    rows, topk = ids_ref.shape
    experts = lane.shape[1]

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
    return counts


def _whole_expert_placer(
    counts,
    lane,
    group,
    *,
    groups: int,
    per_group: int,
    replicas: int,
    rows_per_expert_load: int,
):
    """The decode placement: whole experts move. Returns ``ids -> local ids``
    (-1 where another group runs the route)."""
    first_replica = per_group - replicas
    lane_group, replica_lane, movable, load, group_movable, passed = _group_work(
        counts,
        lane,
        rows_per_expert_load,
        groups=groups,
        per_group=per_group,
        replicas=replicas,
    )
    flow = _level_flow(load, group_movable, lane_group, groups=groups)
    # Group g moves the replicated experts the flow reaches the middle of: a
    # prefix of its replicated lanes (the running work only grows), untouched
    # ones included.
    moved = replica_lane & ((2 * passed + movable) * groups <= 2 * flow)
    moves = [jnp.sum(jnp.where((lane_group == g) & moved, 1, 0)) for g in range(groups)]

    def place(ids: jax.Array) -> jax.Array:
        home = _group_of(ids, groups, per_group)
        offset = ids - home * per_group
        replica = offset - first_replica
        is_moved = (replica >= 0) & (replica < _select(home, moves))
        placed = jnp.where(is_moved, jnp.where(home == groups - 1, 0, home + 1), home)
        local = jnp.where(is_moved, per_group + replica, offset)
        return jnp.where(placed == group, local, -1)

    return place


def _kernel(
    group_ref,
    ids_ref,
    out_ref,
    *,
    groups: int,
    per_group: int,
    replicas: int,
    rows_per_expert_load: int,
    partner: int,
):
    rows = ids_ref.shape[0]
    lane = lax.broadcasted_iota(jnp.int32, (1, groups * per_group), 1)
    counts = _count_routes(ids_ref, lane)
    group = group_ref[0]
    # The split's token-prefix counts take whole chunks of tokens.
    if rows >= SPLIT_MIN_TOKENS and rows % _CHUNK_ROWS == 0:
        _place_split_rows(
            ids_ref,
            out_ref,
            counts,
            lane,
            group,
            groups=groups,
            per_group=per_group,
            replicas=replicas,
            partner=partner,
        )
        return
    place = _whole_expert_placer(
        counts,
        lane,
        group,
        groups=groups,
        per_group=per_group,
        replicas=replicas,
        rows_per_expert_load=rows_per_expert_load,
    )
    full, tail = divmod(rows, _CHUNK_ROWS)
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


def _level_partners(
    counts,
    lane_group,
    offset_lane,
    movable,
    load,
    group_movable,
    *,
    groups: int,
    per_group: int,
    load_cost: int,
):
    """The partner step of the prefill placement: in each pair of groups
    ``g, g + groups / 2``, the busier hands the other the routes of its last
    expert (which both hold) for as many of its first tokens as bring the two
    loads closest, the other paying that expert's weight load (``load_cost``
    rows). Returns the loads, the lanes' ring-movable work (the last lanes'
    less what moved) and group totals, and the rows each group handed its
    partner."""
    last = offset_lane == per_group - 1
    last_rows = [
        jnp.sum(jnp.where((lane_group == g) & last, counts, 0)) for g in range(groups)
    ]
    load, handed = list(load), [None] * groups
    half = groups // 2
    for g in range(half):
        h = g + half
        g_busier = load[g] >= load[h]
        rows = jnp.where(g_busier, last_rows[g], last_rows[h])
        gap = jnp.abs(load[g] - load[h])
        moved = jnp.clip((gap - load_cost) // 2, 0, rows)
        # All its rows gone, the busier group loads that expert no more.
        shed = moved + jnp.where((moved > 0) & (moved == rows), load_cost, 0)
        taken = moved + jnp.where(moved > 0, load_cost, 0)
        handed[g] = jnp.where(g_busier, moved, 0)
        handed[h] = jnp.where(g_busier, 0, moved)
        load[g], load[h] = (
            load[g] + jnp.where(g_busier, -shed, taken),
            load[h] + jnp.where(g_busier, taken, -shed),
        )
    left = counts - jnp.where(last, _select(lane_group, handed), 0)
    left_work = left + jnp.where(left > 0, load_cost, 0)
    movable = jnp.where(last, left_work, movable)
    group_movable = [
        jnp.sum(jnp.where(lane_group == g, movable, 0)) for g in range(groups)
    ]
    return load, movable, group_movable, left, handed


def _place_split_rows(
    ids_ref,
    out_ref,
    counts,
    lane,
    group,
    *,
    groups: int,
    per_group: int,
    replicas: int,
    partner: int,
):
    """The prefill placement: flows from the level search, split experts.

    Group g moves its replicated experts in id order
    while they fit in its flow, and of the next one the routes of its first
    tokens: as many as the rest of the flow holds after that expert's weight
    load, which the next group pays too. With ``partner``, the partner step
    (``_level_partners``) runs first and the ring moves only the last
    expert's routes it left (those of the later tokens).
    """
    rows, topk = ids_ref.shape
    first_replica = per_group - replicas
    rows_per_expert_load = PREFILL_ROWS_PER_EXPERT_LOAD
    lane_group, replica_lane, movable, load, group_movable, passed = _group_work(
        counts,
        lane,
        rows_per_expert_load,
        groups=groups,
        per_group=per_group,
        replicas=replicas,
    )
    offset_lane = lane - lane_group * per_group
    flow, level = _level_search(load, group_movable, lane_group, groups=groups)
    ring_counts, handed = counts, [0] * groups
    if partner:
        p_load, p_movable, p_group_movable, p_counts, p_handed = _level_partners(
            counts,
            lane_group,
            offset_lane,
            movable,
            load,
            group_movable,
            groups=groups,
            per_group=per_group,
            load_cost=rows_per_expert_load,
        )
        p_flow, p_level = _level_search(
            p_load, p_group_movable, lane_group, groups=groups
        )
        # Levelling the pairs first can crowd a group the ring flow needed
        # as a sink: it runs only when it brings the busiest group lower.
        paired = p_level < level
        flow = jnp.where(paired, p_flow, flow)
        movable = jnp.where(paired, p_movable, movable)
        ring_counts = jnp.where(paired, p_counts, counts)
        handed = [jnp.where(paired, h, 0) for h in p_handed]
    # Whole moves: a prefix of the group's replicated lanes (the running work
    # only grows), untouched ones included. The split lane follows it.
    whole = replica_lane & ((passed + movable) * groups <= flow)
    moves = [jnp.sum(jnp.where((lane_group == g) & whole, 1, 0)) for g in range(groups)]
    split_lane = replica_lane & (
        offset_lane == first_replica + _select(lane_group, moves)
    )
    left = (flow - passed * groups) // groups - rows_per_expert_load
    split_rows = jnp.where(split_lane, jnp.clip(left, 0, ring_counts), 0)
    splits = [jnp.sum(jnp.where(lane_group == g, split_rows, 0)) for g in range(groups)]
    split_ids = [g * per_group + first_replica + moves[g] for g in range(groups)]
    # The ring's split of a last expert takes the tokens after the partner's.
    split_ends = [
        splits[g] + jnp.where(moves[g] == replicas - 1, handed[g], 0)
        for g in range(groups)
    ]
    partner_ids = [g * per_group + per_group - 1 for g in range(groups)]
    # The routes of a group's split expert that move are those of its first
    # tokens: of every token whose earlier tokens hold fewer than the split's
    # rows of that expert (a prefix of the tokens, `cut` long). On lanes, one
    # per group, then (partner) one per group for its last expert.
    cut_lanes = 2 * groups if partner else groups
    group_lane = lax.broadcasted_iota(jnp.int32, (1, 128), 1)
    split_lane_ids = _select(group_lane, split_ids + partner_ids)
    split_lane_ids = jnp.where(group_lane < cut_lanes, split_lane_ids, -1)
    split_lane_rows = jnp.where(
        group_lane < cut_lanes, _select(group_lane, split_ends + handed), 0
    )
    earlier = (
        lax.broadcasted_iota(jnp.int32, (_CHUNK_ROWS, _CHUNK_ROWS), 0)
        > lax.broadcasted_iota(jnp.int32, (_CHUNK_ROWS, _CHUNK_ROWS), 1)
    ).astype(jnp.bfloat16)

    def count_cut(ids: jax.Array, carry):
        seen, cut = carry
        hits = jnp.zeros((_CHUNK_ROWS, 128), jnp.int32)
        for k in range(topk):
            hits += (ids[:, k : k + 1] == split_lane_ids).astype(jnp.int32)
        # Exact: 0/1 terms, at most a chunk of them.
        before = jnp.dot(
            earlier,
            hits.astype(jnp.bfloat16),
            preferred_element_type=jnp.float32,
        ).astype(jnp.int32)
        cut += jnp.sum(
            (seen + before < split_lane_rows).astype(jnp.int32), axis=0, keepdims=True
        )
        return seen + jnp.sum(hits, axis=0, keepdims=True), cut

    carry = (jnp.zeros((1, 128), jnp.int32), jnp.zeros((1, 128), jnp.int32))

    def cut_body(i, carry):
        start = pl.multiple_of(i * _CHUNK_ROWS, _CHUNK_ROWS)
        return count_cut(ids_ref[pl.ds(start, _CHUNK_ROWS), :], carry)

    carry = lax.fori_loop(0, rows // _CHUNK_ROWS, cut_body, carry)
    cuts = [jnp.sum(jnp.where(group_lane == g, carry[1], 0)) for g in range(groups)]
    partner_cuts = [
        jnp.sum(jnp.where(group_lane == groups + g, carry[1], 0)) for g in range(groups)
    ]

    def place(ids: jax.Array, start) -> jax.Array:
        home = _group_of(ids, groups, per_group)
        offset = ids - home * per_group
        replica = offset - first_replica
        token = start + lax.broadcasted_iota(jnp.int32, ids.shape, 0)
        is_moved = (replica >= 0) & (replica < _select(home, moves))
        is_moved |= (ids == _select(home, split_ids)) & (token < _select(home, cuts))
        placed = jnp.where(is_moved, jnp.where(home == groups - 1, 0, home + 1), home)
        local = jnp.where(is_moved, per_group + replica, offset)
        if partner:
            to_partner = (offset == per_group - 1) & (
                token < _select(home, partner_cuts)
            )
            half = groups // 2
            placed = jnp.where(
                to_partner, jnp.where(home >= half, home - half, home + half), placed
            )
            local = jnp.where(to_partner, per_group + replicas, local)
        return jnp.where(placed == group, local, -1)

    @pl.loop(0, rows // _CHUNK_ROWS)
    def _(i):
        start = pl.multiple_of(i * _CHUNK_ROWS, _CHUNK_ROWS)
        out_ref[pl.ds(start, _CHUNK_ROWS), :] = place(
            ids_ref[pl.ds(start, _CHUNK_ROWS), :], start
        )


def ring_replica_local_ids(
    topk_ids: jax.Array,
    experts_start: jax.Array,
    *,
    num_groups: int,
    experts_per_group: int,
    replicas: int,
    partner: int = 0,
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
        partner: 1 if each group's last expert also has a copy on group
            ``(g + num_groups / 2) % num_groups``, after the replicas there
            (used by prefill calls only), else 0.
        rows_per_expert_load: work of loading an expert, in routed rows, for
            calls below ``SPLIT_MIN_TOKENS`` (prefill calls price a load at
            ``PREFILL_ROWS_PER_EXPERT_LOAD``).
        interpret: run the kernel on the host, for tests without a TPU.

    Returns:
        int32 ``[tokens, topk]``: an index into ``[own; replicated; partner]``
        local experts where this rank's group runs the route, else -1.
    """
    if not 0 < replicas <= experts_per_group:
        raise ValueError(f"replicas={replicas} outside (0, {experts_per_group}]")
    if partner not in (0, 1) or (partner and num_groups % 2):
        raise ValueError(
            f"partner={partner}: 0, or 1 on an even number of groups ({num_groups})"
        )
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
        partner=partner,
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


def _round_up(x: int, m: int) -> int:
    return -(-x // m) * m


def _rows_reduce(x: jax.Array, op) -> jax.Array:
    """``op`` over the rows of ``x`` (a multiple of 8 of them), on every row:
    across sublane tiles, then the 8 sublanes by rotation."""
    tile = functools.reduce(op, [x[i : i + 8] for i in range(0, x.shape[0], 8)])
    for shift in (4, 2, 1):
        tile = op(tile, pltpu.roll(tile, shift, 0))
    return jnp.tile(tile, (x.shape[0] // 8, 1))


def _scan(xs: list[jax.Array], op) -> list[jax.Array]:
    """Inclusive prefix ``op`` of ``xs``, in log-depth steps."""
    shift = 1
    while shift < len(xs):
        xs = xs[:shift] + [op(a, b) for a, b in zip(xs, xs[shift:])]
        shift *= 2
    return xs


def _rows_exclusive_cumsum(x: jax.Array) -> jax.Array:
    """The sum of the rows above each row of ``x`` (a multiple of 8 rows)."""
    row = lax.broadcasted_iota(jnp.int32, (8, x.shape[1]), 0)
    tiles, carry = [], jnp.zeros((8, x.shape[1]), x.dtype)
    for i in range(0, x.shape[0], 8):
        tile = x[i : i + 8]
        inclusive = tile
        for shift in (1, 2, 4):
            inclusive += jnp.where(row >= shift, pltpu.roll(inclusive, shift, 0), 0)
        tiles.append(carry + inclusive - tile)
        carry += _rows_reduce(tile, jnp.add)
    return jnp.concatenate(tiles, axis=0)


def _iota(shape, dim):
    return lax.broadcasted_iota(jnp.int32, shape, dim)


def _dot(a, b):
    return jnp.dot(a, b, preferred_element_type=jnp.float32)


def _dot_nt(a, b):
    return lax.dot_general(
        a, b, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    )


def _row(x, g):
    return jnp.broadcast_to(x[g : g + 1], x.shape)


@dataclasses.dataclass(frozen=True)
class OnehotRoutes:
    """A decode call's routes in the one-hot routing kernels' layout: the
    top-k slot on sublanes and the tokens on lanes. ``static_local`` is each
    route's local expert on this rank before the placement (its own group's
    experts, then the previous group's replicated ones; -1 elsewhere):
    ``static_local < experts_per_group - replicas`` are experts no placement
    moves, so a route to one of them runs here whatever the placement."""

    ids: jax.Array  # int32 [topk, tokens]
    weights: jax.Array  # f32 [topk, tokens]
    home: jax.Array  # int32 [topk, tokens]: the route's group
    offset: jax.Array  # int32 [topk, tokens]: its expert within the group
    group: jax.Array  # int32 scalar: this rank's group
    previous: jax.Array  # int32 scalar: the group before it on the ring
    static_local: jax.Array  # int32 [topk, tokens]


def onehot_routes(
    group_ref,
    routes_a_ref,
    routes_b_ref,
    valid_ref,
    *,
    combine_dtype: jnp.dtype,
    groups: int,
    per_group: int,
    replicas: int,
    select: tuple[int, float] | None,
) -> OnehotRoutes:
    """The routes of ``_onehot_routing_kernel``'s operands (see there):
    ``routes_a_ref`` / ``routes_b_ref`` are the ``[tokens, topk]`` ids and
    weights, or with ``select = (topk, scale)`` the router's choice and
    scores, whose top-k this selects; ``valid_ref`` None or the valid-token
    count on every lane of an int32 VMEM row."""
    f32 = jnp.float32
    if select is None:
        rows, topk = routes_a_ref.shape
        # [top-k slot, token]
        ids = routes_a_ref[...].T
        weights = routes_b_ref[...].astype(f32).T
    else:
        topk, scale = select
        rows = routes_a_ref.shape[0]
        weights, ids = select_gather_lanes(
            routes_a_ref[...],
            routes_b_ref[...],
            topk=topk,
            renormalize=True,
            scale=scale,
        )
        ids = ids[:topk, :rows]
        # The weights as fused_moe_gmm takes them: rounded to the combine's
        # dtype, non-finite ones zeroed (tested in f32, which holds them).
        weights = weights[:topk, :rows].astype(combine_dtype).astype(f32)
        weights = jnp.where(jnp.isfinite(weights), weights, 0)
    first_replica = per_group - replicas

    home = _group_of(ids, groups, per_group)
    offset = ids - home * per_group
    if valid_ref is not None:
        # A group past every [group, offset] row: counted nowhere, placed on
        # no group.
        padding = _iota(ids.shape, 1) >= valid_ref[:, :rows]
        home = jnp.where(padding, _round_up(groups, 8), home)

    group = group_ref[0]
    previous = jnp.where(group == 0, groups - 1, group - 1)
    static_local = jnp.where(
        home == group,
        offset,
        jnp.where(
            (home == previous) & (offset >= first_replica),
            offset + replicas,
            -1,
        ),
    )
    return OnehotRoutes(ids, weights, home, offset, group, previous, static_local)


@dataclasses.dataclass(frozen=True)
class OnehotSort:
    """``onehot_sort``'s result for a call of ``tokens`` tokens."""

    position: jax.Array  # int32 [topk, tokens]: the route's sorted row
    local: jax.Array  # int32 [topk, tokens]: its local expert here, or -1
    sizes: jax.Array  # int32 [local experts padded to 8, 128 * k]: routes run
    # here per local expert (on sublanes; every lane alike)
    valid_routes: jax.Array  # int32 scalar: the routes run here


def onehot_sort(
    r: OnehotRoutes,
    *,
    groups: int,
    per_group: int,
    replicas: int,
    rows_per_expert_load: int,
) -> OnehotSort:
    """``_whole_expert_placer``'s placement of ``r`` and the stable counting
    sort of this rank's routes by local expert, laid out so that the chain
    from the ids to the sorted positions crosses lanes as rarely as possible
    (see ``_onehot_routing_kernel``)."""
    f32, i32, bf16 = jnp.float32, jnp.int32, jnp.bfloat16
    topk, rows = r.ids.shape
    routes = rows * topk
    local_experts = per_group + replicas
    first_replica = per_group - replicas
    home, offset, group, previous = r.home, r.offset, r.group, r.previous
    iota, dot, dot_nt, row = _iota, _dot, _dot_nt, _row

    # A stable counting sort of this rank's routes, in flat (token, k) order,
    # by local expert: route (t, k) goes to its expert's base plus that
    # expert's routes of the tokens before t (a token routes to a local expert
    # at most once). Its sums over tokens need no placement: a rank's local
    # experts are fixed (its group's experts, then the previous group's
    # replicated ones) and the placement moves whole experts, so they are
    # taken over the routes to each local expert wherever they run, while the
    # placement is searched. Local experts on sublanes, tokens on lanes; the
    # sums (the tokens before, and all: the last lanes) on the MXU (0/1
    # terms, exact).
    lp = _round_up(local_experts, 8)
    expert = iota((lp, rows), 0)
    lanes = _round_up(rows, 128)
    token, column = iota((rows, lanes), 0), iota((rows, lanes), 1)
    prefix = dot(
        functools.reduce(
            jnp.add,
            [(r.static_local[k : k + 1] == expert).astype(i32) for k in range(topk)],
        ).astype(bf16),
        jnp.concatenate([token < column, token >= 0], axis=1).astype(bf16),
    ).astype(i32)

    # Each expert's routes as [group, offset], one matmul per top-k slot of
    # 0/1 group and offset indicators (exact).
    gp, pp = _round_up(groups, 8), _round_up(per_group, 128)
    counts = jnp.zeros((gp, _round_up(per_group, 16)), f32)
    for k in range(topk):
        counts += dot_nt(
            (home[k : k + 1] == iota((gp, rows), 0)).astype(bf16),
            (offset[k : k + 1] == iota((counts.shape[1], rows), 0)).astype(bf16),
        )
    counts = counts.astype(i32)
    if pp > counts.shape[1]:
        counts = jnp.concatenate(
            [counts, jnp.zeros((gp, pp - counts.shape[1]), i32)], axis=1
        )
    lane = iota((gp, pp), 1)
    replica_lane = (lane >= first_replica) & (lane < per_group)
    touched = counts > 0
    work = counts + jnp.where(touched, rows_per_expert_load, 0)
    movable = jnp.where(replica_lane, work, 0)
    # Each replicated expert's movable work before it, and each group's load
    # and movable work on every lane, in one matmul of the work's exact bf16
    # parts (routes below 1024 in 5-bit halves, and the touched flags), the
    # replicated lanes' parts as more rows: one set of MXU weights (a third
    # 128-column block waited for its weights in the compiled schedule).
    parts = [counts & 31, counts >> 5, touched.astype(i32)]
    parts += [jnp.where(replica_lane, p, 0) for p in parts]
    src, dst = iota((pp, pp), 0), iota((pp, pp), 1)
    src_replica = (src >= first_replica) & (src < per_group)
    dst_replica = (dst >= first_replica) & (dst < per_group)
    sums = dot(
        jnp.concatenate(parts, axis=0).astype(bf16),
        jnp.concatenate(
            [src_replica & dst_replica & (src < dst), src < per_group], axis=1
        ).astype(bf16),
    )

    def parts_sum(x):
        return (
            x[:gp] + 32 * x[gp : 2 * gp] + rows_per_expert_load * x[2 * gp : 3 * gp]
        ).astype(i32)

    passed = parts_sum(sums[:, :pp])
    load = parts_sum(sums[:, pp : pp + _LEVELS])
    group_movable = parts_sum(sums[3 * gp :, pp : pp + _LEVELS])

    # `_level_flow` with the groups on sublanes and the levels on lanes. A
    # group's flow only falls as the level rises, so the lowest feasible
    # level's flow is the largest over the feasible levels.
    mean = _rows_reduce(load, jnp.add)
    load = load * groups
    busiest = _rows_reduce(load, jnp.maximum)
    level_lane = iota((gp, _LEVELS), 1)
    step_up = lax.shift_right_logical((busiest - mean) * level_lane, _LEVEL_BITS)
    levels = jnp.where(level_lane == _LEVELS - 1, busiest, mean + step_up)
    # The two rounds of flow_g = max(0, excess_g + flow_{g-1}) from zero
    # flows, in closed form: after s steps the flow is the running sum of the
    # excesses less its lowest prefix (zero included). Integer, so exact.
    running = _scan([row(load, g) - levels for g in range(groups)], jnp.add)
    lowest = _scan(running, jnp.minimum)
    total = running[-1]
    lowest_round = jnp.minimum(0, lowest[-1])
    flows = [
        total + run - jnp.minimum(lowest_round, total + low)
        for run, low in zip(running, lowest)
    ]
    feasible = functools.reduce(
        jnp.logical_and,
        [f <= row(group_movable, g) * groups for g, f in enumerate(flows)],
    )
    group_row = iota((gp, _LEVELS), 0)
    flow = functools.reduce(
        lambda acc, g: jnp.where(group_row == g, flows[g], acc),
        range(groups),
        jnp.zeros_like(levels),
    )
    # In f32 (exact below 2**24): one cross-lane pass, where int32 takes two.
    flow = jnp.max(jnp.where(feasible, flow, 0).astype(f32), axis=1, keepdims=True)
    moved = replica_lane & ((2 * passed + movable) * groups <= 2 * flow.astype(i32))
    moves = jnp.sum(moved.astype(f32), axis=1, keepdims=True).astype(i32)

    # `_whole_expert_placer`'s place().
    replica = offset - first_replica
    is_moved = (replica >= 0) & (
        replica < _select(home, [moves[g : g + 1] for g in range(groups)])
    )
    placed = jnp.where(is_moved, jnp.where(home == groups - 1, 0, home + 1), home)
    local = jnp.where(is_moved, per_group + replica, offset)
    local = jnp.where(placed == group, local, -1)

    # The local experts this rank runs: its group's experts not moved on, and
    # the previous group's moved ones; the bases from their routes.
    local_expert = iota((lp, lanes), 0)
    moves_row = iota((gp, lanes), 0)
    group_moves = jnp.broadcast_to(moves, (gp, lanes))
    own_moves = jnp.sum(
        jnp.where(moves_row == group, group_moves, 0), axis=0, keepdims=True
    )
    taken = jnp.sum(
        jnp.where(moves_row == previous, group_moves, 0), axis=0, keepdims=True
    )
    own = local_expert < per_group
    kept = (local_expert < first_replica) | (local_expert - first_replica >= own_moves)
    runs = (own & kept) | (~own & (local_expert - per_group < taken))
    sizes = jnp.where(runs, prefix[:, lanes:], 0)
    start = _rows_exclusive_cumsum(sizes)[:, :rows] + prefix[:, :rows]
    slot = iota((topk, rows), 0)
    position = jnp.full((topk, rows), routes, i32)
    for k in range(topk):
        here = jnp.sum(
            jnp.where(local[k : k + 1] == expert, start, 0), axis=0, keepdims=True
        )
        position = jnp.where((slot == k) & (local >= 0), here, position)
    valid_routes = _rows_reduce(sizes, jnp.add)[0, 0]
    return OnehotSort(position, local, sizes, valid_routes)


def _onehot_routing_kernel(
    group_ref,
    routes_a_ref,
    routes_b_ref,
    x_ref,
    *refs,
    groups: int,
    per_group: int,
    replicas: int,
    rows_per_expert_load: int,
    slots: int,
    masks_padding: bool,
    select: tuple[int, float] | None,
):
    """``_whole_expert_placer``'s placement and the counting sort, laid out so
    that the chain from the ids to the sorted rows crosses lanes as rarely as
    possible (each cross-lane reduction, broadcast or matmul is a round trip
    of ~100-200 cycles, a sublane rotation a few): the routes with the top-k
    slot on sublanes and the tokens on lanes, the experts as [group, offset],
    and the sums over experts, levels and tokens on the MXU or on sublanes.

    The routes are ``routes_a_ref`` / ``routes_b_ref``: the ``[tokens, topk]``
    ids and weights, or with ``select = (topk, scale)`` the router's
    ``[tokens, experts]`` choice and scores, whose top-k the kernel selects
    itself (``select_gather_lanes``, renormalized and scaled), already in this
    layout. With ``masks_padding``, the first of ``refs`` is the count of
    valid leading tokens on every lane of an int32 VMEM row: the others'
    routes count for no group and run on none.
    """
    valid_ref = None
    if masks_padding:
        valid_ref, *refs = refs
    (
        sizes_ref,
        sorted_ref,
        combine_ref,
        computed_ref,
        sizes_vmem,
        sorted_vmem,
        sems,
    ) = refs
    f32, i32, bf16 = jnp.float32, jnp.int32, jnp.bfloat16
    placement = dict(groups=groups, per_group=per_group, replicas=replicas)
    r = onehot_routes(
        group_ref,
        routes_a_ref,
        routes_b_ref,
        valid_ref,
        combine_dtype=combine_ref.dtype,
        select=select,
        **placement,
    )
    sort = onehot_sort(r, rows_per_expert_load=rows_per_expert_load, **placement)
    topk, rows = r.ids.shape
    routes = rows * topk
    weights, position, local = r.weights, sort.position, sort.local
    valid_routes = sort.valid_routes
    computed_ref[...] = (_iota((1, routes), 1) < valid_routes).astype(i32)
    combine_ref[...] = jnp.zeros_like(combine_ref)

    # The sorted rows this rank computes (the grouped matmuls read no other
    # row's values), a block of rows at a time through two VMEM slots, each
    # block written out while the next is computed. Exact: one 1 per row of
    # the one-hot dispatch.
    block = sorted_vmem.shape[1]
    firsts = list(range(0, routes, block))
    copies = []
    for i, first in enumerate(firsts):
        size = min(block, routes - first)
        out_slot = sorted_vmem.at[i % 2, pl.ds(0, size)]
        copies.append(
            pltpu.make_async_copy(
                out_slot, sorted_ref.at[pl.ds(first, size)], sems.at[1 + i % 2]
            )
        )

        @pl.when(first < valid_routes)
        def _(i=i, first=first, size=size, out_slot=out_slot):
            sorted_row = first + _iota((size, rows), 0)
            hits = [position[k : k + 1] == sorted_row for k in range(topk)]
            dispatch = functools.reduce(jnp.add, [h.astype(f32) for h in hits])
            combine = functools.reduce(
                jnp.add,
                [jnp.where(h, weights[k : k + 1], 0.0) for k, h in enumerate(hits)],
            )
            if i >= 2:
                copies[i - 2].wait()
            out_slot[...] = jnp.dot(
                dispatch.astype(x_ref.dtype),
                x_ref[...],
                preferred_element_type=jnp.float32,
            ).astype(sorted_vmem.dtype)
            copies[i].start()
            combine_ref[:, first : first + size] = combine.T.astype(combine_ref.dtype)

    # The group sizes on lanes, off the chain to the blocks: computed and
    # copied while the last blocks' copies run.
    # Of all ``slots`` local experts: those past the placement's (a partner
    # replica) get no route.
    slot = _iota((_round_up(slots, 8), rows), 0)
    routed = functools.reduce(
        jnp.add, [(local[k : k + 1] == slot).astype(i32) for k in range(topk)]
    ).astype(bf16)
    sizes_vmem[...] = _dot_nt(jnp.ones((8, rows), bf16), routed)[:1, :slots].astype(i32)
    sizes_copy = pltpu.make_async_copy(sizes_vmem, sizes_ref, sems.at[0])
    sizes_copy.start()
    sizes_copy.wait()
    # The blocks whose slot no later block waited for.
    for i, first in enumerate(firsts):
        later = firsts[i + 2] if i + 2 < len(firsts) else routes

        @pl.when((first < valid_routes) & (later >= valid_routes))
        def _(i=i):
            copies[i].wait()


def ring_replica_onehot_routing(
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    hidden_states: jax.Array,
    experts_start: jax.Array,
    *,
    num_groups: int,
    experts_per_group: int,
    replicas: int,
    partner: int = 0,
    rows_per_expert_load: int = ROWS_PER_EXPERT_LOAD,
    valid_tokens: jax.Array | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """This rank's routes under ring replication, sorted for the one-hot path.

    The placement of ``ring_replica_local_ids`` (decode: whole experts move),
    then this rank's routes sorted stably by local expert, the other groups'
    routes last: the layout ``fused_moe_gmm``'s one-hot path builds from
    those local ids, without the XLA ops in between.

    Args:
        topk_ids: as ``ring_replica_local_ids``, fewer than
            ``SPLIT_MIN_TOKENS`` tokens.
        topk_weights: ``[tokens, topk]`` routing weights; its dtype is that of
            ``combine``.
        hidden_states: ``[tokens, hidden]``, the rows to sort, read in VMEM
            (where the decode layer's producer leaves them).
        experts_start, num_groups, experts_per_group, replicas,
            rows_per_expert_load, interpret: as ``ring_replica_local_ids``.
        partner: as ``ring_replica_local_ids``: ``group_sizes`` then counts the
            partner replica too (no route goes there).
        valid_tokens: optional int32 ``[1]``, the count of valid leading
            tokens (the rest pad the bucket): the padding tokens' routes are
            left out of the placement and computed by no group, so their
            ``combine`` rows are 0. None: every token is valid.

    Returns:
        ``(group_sizes, sorted_rows, combine, computed)``, with M = tokens *
        topk sorted routes: int32 ``[local experts]`` routes per local expert;
        ``[M, hidden]`` ``sorted_rows``, sorted route m's token's hidden state
        (in HBM, for the grouped matmuls; rows past this rank's routes are
        left unwritten: no grouped-matmul output row reads them);
        ``[tokens, M]`` ``combine``, the route's weight at (its token, m) on
        this rank's routes and 0 elsewhere; int32 ``[M]`` ``computed``, 1 on
        this rank's routes (the sorted prefix).
    """
    return _onehot_routing(
        topk_ids.astype(jnp.int32),
        topk_weights,
        hidden_states,
        experts_start,
        topk=topk_ids.shape[1],
        combine_dtype=topk_weights.dtype,
        select=None,
        num_groups=num_groups,
        experts_per_group=experts_per_group,
        replicas=replicas,
        partner=partner,
        rows_per_expert_load=rows_per_expert_load,
        valid_tokens=valid_tokens,
        interpret=interpret,
    )


def ring_replica_onehot_routing_from_scores(
    choice: jax.Array,
    scores: jax.Array,
    hidden_states: jax.Array,
    experts_start: jax.Array,
    *,
    topk: int,
    scale: float,
    weights_dtype: jnp.dtype,
    num_groups: int,
    experts_per_group: int,
    replicas: int,
    partner: int = 0,
    rows_per_expert_load: int = ROWS_PER_EXPERT_LOAD,
    valid_tokens: jax.Array | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """``ring_replica_onehot_routing`` of the bias-corrected router's routes,
    selected in the same call: the ids of
    ``router_topk.select_gather(choice, scores, topk, True, scale)`` and its
    weights cast to ``weights_dtype``, with non-finite weights zeroed as
    ``fused_moe_gmm``'s one-hot path does. Bit-identical to that chain
    (one kernel call instead of three).

    Args:
        choice: f32 ``[tokens, experts]``, the scores the top-k ranks
            (bias-corrected), at most ``GATHER_LANE_ROWS`` tokens.
        scores: f32 ``[tokens, experts]``, the scores gathered as weights.
        topk: 8, the routes per token (the renormalization sums 8 weights).
        scale: the router's scale of the renormalized weights.
        weights_dtype: the routing weights' dtype, that of ``combine``.
        hidden_states, experts_start, num_groups, experts_per_group, replicas,
            partner, rows_per_expert_load, valid_tokens, interpret: as
            ``ring_replica_onehot_routing``.

    Returns:
        As ``ring_replica_onehot_routing``.
    """
    check_onehot_routing_from_scores(
        choice,
        scores,
        topk=topk,
        num_groups=num_groups,
        experts_per_group=experts_per_group,
        replicas=replicas,
    )
    return _onehot_routing(
        choice.astype(jnp.float32),
        scores.astype(jnp.float32),
        hidden_states,
        experts_start,
        topk=topk,
        combine_dtype=weights_dtype,
        select=(topk, scale),
        num_groups=num_groups,
        experts_per_group=experts_per_group,
        replicas=replicas,
        partner=partner,
        rows_per_expert_load=rows_per_expert_load,
        valid_tokens=valid_tokens,
        interpret=interpret,
    )


def check_onehot_routing_from_scores(
    choice: jax.Array,
    scores: jax.Array,
    *,
    topk: int,
    num_groups: int,
    experts_per_group: int,
    replicas: int,
) -> None:
    """Refuses a call ``ring_replica_onehot_routing_from_scores`` cannot
    route."""
    tokens, experts = choice.shape
    if scores.shape != choice.shape:
        raise ValueError(f"scores {scores.shape} and choice {choice.shape} differ")
    if experts != num_groups * experts_per_group:
        raise ValueError(
            f"{experts} experts' scores, but {num_groups} groups of "
            f"{experts_per_group} experts"
        )
    if tokens > GATHER_LANE_ROWS or topk != 8 or experts % 128:
        raise ValueError(
            f"The routing kernel selects the top 8 of a multiple of 128 experts "
            f"for at most {GATHER_LANE_ROWS} tokens, got {tokens} x {experts}, "
            f"top-{topk}."
        )
    _check_onehot_routing(tokens, topk, experts_per_group, replicas)


def _check_onehot_routing(
    tokens: int, topk: int, experts_per_group: int, replicas: int
) -> None:
    if not 0 < replicas <= experts_per_group:
        raise ValueError(f"replicas={replicas} outside (0, {experts_per_group}]")
    if tokens >= SPLIT_MIN_TOKENS:
        raise ValueError(
            f"One-hot ring routing takes decode calls (< {SPLIT_MIN_TOKENS} "
            f"tokens), got {tokens}."
        )
    routes = tokens * topk
    if routes > ONEHOT_ROUTING_MAX_ROUTES or topk > 256:
        raise ValueError(
            f"One-hot ring routing sorts at most {ONEHOT_ROUTING_MAX_ROUTES} "
            f"routes with top-k at most 256, got {tokens} x {topk}."
        )


def _onehot_routing(
    routes_a: jax.Array,
    routes_b: jax.Array,
    hidden_states: jax.Array,
    experts_start: jax.Array,
    *,
    topk: int,
    combine_dtype: jnp.dtype,
    select: tuple[int, float] | None,
    num_groups: int,
    experts_per_group: int,
    replicas: int,
    partner: int,
    rows_per_expert_load: int,
    valid_tokens: jax.Array | None,
    interpret: bool,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    tokens = routes_a.shape[0]
    _check_onehot_routing(tokens, topk, experts_per_group, replicas)
    routes = tokens * topk
    hidden = hidden_states.shape[1]
    local_experts = experts_per_group + replicas + partner
    kernel = functools.partial(
        _onehot_routing_kernel,
        groups=num_groups,
        per_group=experts_per_group,
        replicas=replicas,
        rows_per_expert_load=rows_per_expert_load,
        slots=local_experts,
        masks_padding=valid_tokens is not None,
        select=select,
    )
    # A scalar XLA computes in SMEM: no copy at the kernel's entry (an SMEM
    # operand built in VMEM, such as a concatenation, costs a blocking one).
    group = lax.div(experts_start.astype(jnp.int32), experts_per_group).reshape(1)
    # The count on every lane of a VMEM row, compared with the token lanes as
    # they are: one broadcast per step, shared by the layers' calls.
    padding = (
        ()
        if valid_tokens is None
        else (
            jnp.broadcast_to(
                valid_tokens.astype(jnp.int32).reshape(1, 1),
                (1, _round_up(tokens, 128)),
            ),
        )
    )
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    # The grouped matmuls read the group sizes and the sorted rows from HBM:
    # the kernel writes both there, so XLA copies neither out of VMEM.
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    sizes, sorted_rows, combine, computed = pl.pallas_call(
        kernel,
        out_shape=(
            pltpu.HBM((1, local_experts), jnp.int32),
            pltpu.HBM((routes, hidden), hidden_states.dtype),
            jax.ShapeDtypeStruct((tokens, routes), combine_dtype),
            jax.ShapeDtypeStruct((1, routes), jnp.int32),
        ),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            vmem,
            vmem,
            vmem,
            *(vmem for _ in padding),
        ],
        out_specs=(hbm, hbm, vmem, vmem),
        scratch_shapes=[
            pltpu.VMEM((1, local_experts), jnp.int32),
            pltpu.VMEM((2, _sorted_row_block(tokens), hidden), hidden_states.dtype),
            pltpu.SemaphoreType.DMA((3,)),
        ],
        interpret=interpret,
    )(group, routes_a, routes_b, hidden_states, *padding)
    return sizes.reshape(-1), sorted_rows, combine, computed.reshape(-1)


# Rows per copy of the combine's prefix: one bf16 sublane tile.
_COMBINE_ROW_BLOCK = 16
# The combine's matmul contracts the prefix rounded up to this many rows: one
# program per 16-row prefix length made the kernel 3.2x larger at 256 routes
# for the same device time.
_COMBINE_STEP_ROWS = 64


class _CombinePrefix:
    """The combine of the decode one-hot path over its computed prefix of
    rows, bound to a call's refs: ``computed`` and ``combine`` (VMEM), the
    grouped matmuls' rows (HBM) and a VMEM copy of them, filled a row block at
    a time."""

    def __init__(
        self, computed_ref, combine_ref, rows_hbm, rows_vmem, sem, eager_blocks
    ):
        self.combine_ref, self.rows_vmem = combine_ref, rows_vmem
        self.computed_ref, self.eager_blocks = computed_ref, eager_blocks
        routes = rows_hbm.shape[0]
        self.firsts = list(range(0, routes, _COMBINE_ROW_BLOCK))
        self.copies = [
            pltpu.make_async_copy(
                rows_hbm.at[pl.ds(first, size)], rows_vmem.at[pl.ds(first, size)], sem
            )
            for first in self.firsts
            for size in [min(_COMBINE_ROW_BLOCK, routes - first)]
        ]
        self.valid: jax.Array | None = None

    def start(self) -> None:
        """Starts the copies of the prefix's row blocks."""
        # The blocks a rank usually needs start before the prefix length is known.
        for copy in self.copies[: self.eager_blocks]:
            copy.start()
        self.valid = jnp.sum((self.computed_ref[...] != 0).astype(jnp.int32))
        for i, copy in enumerate(self.copies[self.eager_blocks :], self.eager_blocks):
            pl.when(i < self._blocks())(copy.start)

    def _blocks(self) -> jax.Array:
        assert self.valid is not None, "start() first"
        return pl.cdiv(self.valid, _COMBINE_ROW_BLOCK)

    def wait(self) -> None:
        for copy in self.copies[: self.eager_blocks]:
            copy.wait()
        for i, copy in enumerate(self.copies[self.eager_blocks :], self.eager_blocks):
            pl.when(i < self._blocks())(copy.wait)

    def write(self, out_ref, column, width: int) -> None:
        """``out_ref[...] = combine @ rows[:, column : column + width]``
        over the prefix (rows past it count as zeros)."""
        assert self.valid is not None, "start() first"
        valid, routes = self.valid, self.rows_vmem.shape[0]
        columns = pl.ds(column, width)

        @pl.when(valid == 0)
        def _():
            out_ref[...] = jnp.zeros_like(out_ref)

        # One matmul per prefix length in whole steps: it contracts the prefix
        # in one pass, as XLA's matmul over all the rows does, where the rows
        # past the prefix add exact zeros.
        lengths = sorted(
            {
                min(pl.cdiv(first + 1, _COMBINE_STEP_ROWS) * _COMBINE_STEP_ROWS, routes)
                for first in self.firsts
            }
        )
        for lo, size in zip([0, *lengths], lengths):

            @pl.when((valid > lo) & (valid <= size))
            def _(size=size):
                rows = self.rows_vmem[:size, columns]
                row = lax.broadcasted_iota(jnp.int32, rows.shape, 0)
                # A select, not a product: rows the grouped matmuls left
                # unwritten, and rows not copied in this call, may hold NaN,
                # and 0 * NaN is NaN.
                rows = jnp.where(row < valid, rows, jnp.zeros_like(rows))
                out_ref[...] = jnp.dot(
                    self.combine_ref[:, :size], rows, preferred_element_type=jnp.float32
                ).astype(out_ref.dtype)


def _eager_blocks(routes: int, num_groups: int) -> int:
    """Row blocks copied without waiting for the prefix length: a rank's
    prefix is about ``routes / num_groups`` rows (17-47 at a mean of 32
    under the levelled placement, Dirichlet-skewed routing over 8 groups).
    Every row block copied ahead lengthens the copy wait, and a prefix past
    them costs part of one more copy latency."""
    return max(1, pl.cdiv(routes // num_groups, _COMBINE_ROW_BLOCK))


def _onehot_combine_kernel(
    computed_ref, combine_ref, rows_hbm, out_ref, rows_vmem, sem, *, eager_blocks: int
):
    prefix = _CombinePrefix(
        computed_ref, combine_ref, rows_hbm, rows_vmem, sem, eager_blocks
    )
    prefix.start()
    prefix.wait()
    prefix.write(out_ref, 0, out_ref.shape[1])


@dataclasses.dataclass(frozen=True)
class OnehotCombinePrologue:
    """``ring_replica_onehot_combine`` as the prologue of a direct all-reduce
    (``models/inkling2_mini/kernels/direct_all_reduce.py``), whose input it
    makes from ``ring_replica_onehot_routing``'s ``combine`` and ``computed``
    and the grouped matmuls' rows: the rows' copy-in starts with the call,
    and each column range of the input is made where the all-reduce first
    reads it. The same matmuls as ``ring_replica_onehot_combine``'s, bit for
    bit. Operands: ``operands(combine, computed, rows)``."""

    tokens: int
    routes: int
    hidden: int
    num_groups: int
    dtype: Any

    num_inputs = 3

    def operands(
        self, combine: jax.Array, computed: jax.Array, rows: jax.Array
    ) -> tuple[jax.Array, ...]:
        if combine.shape != (self.tokens, self.routes) or rows.shape != (
            self.routes,
            self.hidden,
        ):
            raise ValueError(
                f"combine {combine.shape} and rows {rows.shape} do not match the "
                f"prologue's {self.tokens} tokens, {self.routes} routes and "
                f"hidden {self.hidden}."
            )
        return (
            combine,
            computed.reshape(1, self.routes).astype(jnp.int32),
            # Left in HBM: XLA would otherwise copy every row into VMEM first.
            pltpu.with_memory_space_constraint(rows, pltpu.HBM),
        )

    def in_specs(self) -> list:
        vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
        return [vmem, vmem, pl.BlockSpec(memory_space=pltpu.HBM)]

    def scratch_shapes(self) -> list:
        return [
            pltpu.VMEM((self.routes, self.hidden), self.dtype),
            pltpu.SemaphoreType.DMA(()),
        ]

    def vmem_bytes(self) -> int:
        """VMEM of the prologue's operands and scratch (the rows' copy)."""
        itemsize = jnp.dtype(self.dtype).itemsize
        return (self.routes * self.hidden + self.tokens * self.routes) * itemsize + (
            8 * self.routes * 4
        )

    def bytes_accessed(self) -> int:
        itemsize = jnp.dtype(self.dtype).itemsize
        return (
            self.routes * self.hidden * itemsize + self.tokens * self.routes * itemsize
        )

    def flops(self) -> int:
        return 2 * self.tokens * self.routes * self.hidden

    def bind(self, inputs, scratch) -> _CombinePrefix:
        """The bound prologue: ``start()`` its copies, ``wait()`` for them,
        then ``write(dst, column, width)`` any column range of the input."""
        computed_ref = inputs[1]
        combine_ref, rows_hbm = inputs[0], inputs[2]
        rows_vmem, sem = scratch
        return _CombinePrefix(
            computed_ref,
            combine_ref,
            rows_hbm,
            rows_vmem,
            sem,
            # The step waits for the busiest group, whose prefix runs above the
            # mean (to ~1.5x under the levelled placement); the other ranks
            # copy the extra blocks while they wait for it.
            _eager_blocks(3 * self.routes // 2, self.num_groups),
        )


def ring_replica_onehot_combine(
    combine: jax.Array,
    computed: jax.Array,
    rows: jax.Array,
    *,
    num_groups: int,
    interpret: bool = False,
) -> jax.Array:
    """``combine @ where(computed, rows, 0)``, reading only the computed rows.

    The combine of the decode one-hot path, from ``ring_replica_onehot_routing``'s
    ``combine`` and ``computed``: ``rows`` (``[M, hidden]``, the grouped
    matmuls' output, in HBM) is valid on the sorted prefix that ``computed``
    marks and unwritten past it, so only the prefix's row blocks are copied
    in. Bit-identical to the XLA matmul over all the rows.

    Args:
        combine: ``[tokens, M]``, as ``ring_replica_onehot_routing`` returns.
        computed: int ``[M]``, nonzero on a prefix.
        rows: ``[M, hidden]``, valid on that prefix.
        num_groups: expert groups on the ring (``_eager_blocks``).
        interpret: run the kernel on the host, for tests without a TPU.

    Returns:
        ``[tokens, hidden]`` in ``rows.dtype``.
    """
    tokens, routes = combine.shape
    if computed.shape != (routes,) or rows.shape[0] != routes:
        raise ValueError(
            f"combine {combine.shape}, computed {computed.shape} and rows "
            f"{rows.shape} disagree on the routes."
        )
    hidden = rows.shape[1]
    eager_blocks = _eager_blocks(routes, num_groups)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        functools.partial(_onehot_combine_kernel, eager_blocks=eager_blocks),
        out_shape=jax.ShapeDtypeStruct((tokens, hidden), rows.dtype),
        in_specs=[vmem, vmem, pl.BlockSpec(memory_space=pltpu.HBM)],
        out_specs=vmem,
        scratch_shapes=[
            pltpu.VMEM((routes, hidden), rows.dtype),
            pltpu.SemaphoreType.DMA(()),
        ],
        interpret=interpret,
    )(
        computed.reshape(1, routes).astype(jnp.int32),
        combine,
        # Left in HBM: XLA would otherwise copy every row into VMEM first.
        pltpu.with_memory_space_constraint(rows, pltpu.HBM),
    )
