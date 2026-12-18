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

It is one VMEM-resident Pallas call: as a chain of XLA ops the same integer
arithmetic is ~15 small kernels, which cost more than their work in a decode
layer. For the same reason ``ring_replica_onehot_routing`` goes on, in the
same call, to the operands of the decode one-hot MoE path (the counting sort
of the routes by local expert).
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
# The ids and the local ids sit whole in VMEM, each int32 [tokens, topk] row
# padded to a 128-lane tile (512 bytes): 8 MiB in all at this many tokens.
MAX_TOKENS = 8192
# From this many tokens (the call's padded bucket: prefill chunks, or a
# decode batch padded that far) a call levels routed rows, not experts: the
# expert a group's flow ends inside is split by rows between it and the next
# group. Smaller (decode) calls keep whole experts (their work is the
# touched-expert count).
SPLIT_MIN_TOKENS = 1024
# The one-hot routing's counting sort splits bucket sizes into 5-bit halves.
ONEHOT_ROUTING_MAX_ROUTES = (1 << 10) - 1
# Sorted rows per matmul and write-out of the one-hot routing.
_SORTED_ROW_BLOCK = 32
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
    """Each lane's group's flow, the work it hands to the next group, scaled
    by ``groups`` so the mean is integral. For a level T, group g hands g + 1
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
    return _select(
        lane_group,
        [jnp.sum(jnp.where(level_lane == lowest, f, 0)) for f in flows],
    )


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
):
    """The prefill placement: flows from the level search, split experts.

    Group g moves its replicated experts in id order
    while they fit in its flow, and of the next one the routes of its first
    tokens: as many as the rest of the flow holds after that expert's weight
    load, which the next group pays too.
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
    flow = _level_flow(load, group_movable, lane_group, groups=groups)
    # Whole moves: a prefix of the group's replicated lanes (the running work
    # only grows), untouched ones included. The split lane follows it.
    whole = replica_lane & ((passed + movable) * groups <= flow)
    moves = [jnp.sum(jnp.where((lane_group == g) & whole, 1, 0)) for g in range(groups)]
    offset_lane = lane - lane_group * per_group
    split_lane = replica_lane & (
        offset_lane == first_replica + _select(lane_group, moves)
    )
    left = (flow - passed * groups) // groups - rows_per_expert_load
    split_rows = jnp.where(split_lane, jnp.clip(left, 0, counts), 0)
    splits = [jnp.sum(jnp.where(lane_group == g, split_rows, 0)) for g in range(groups)]
    split_ids = [g * per_group + first_replica + moves[g] for g in range(groups)]
    # The routes of a group's split expert that move are those of its first
    # tokens: of every token whose earlier tokens hold fewer than the split's
    # rows of that expert (a prefix of the tokens, `cut` long). On lanes, one
    # per group.
    group_lane = lax.broadcasted_iota(jnp.int32, (1, 128), 1)
    split_lane_ids = _select(group_lane, split_ids)
    split_lane_ids = jnp.where(group_lane < groups, split_lane_ids, -1)
    split_lane_rows = jnp.where(group_lane < groups, _select(group_lane, splits), 0)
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

    def place(ids: jax.Array, start) -> jax.Array:
        home = _group_of(ids, groups, per_group)
        offset = ids - home * per_group
        replica = offset - first_replica
        token = start + lax.broadcasted_iota(jnp.int32, ids.shape, 0)
        is_moved = (replica >= 0) & (replica < _select(home, moves))
        is_moved |= (ids == _select(home, split_ids)) & (token < _select(home, cuts))
        placed = jnp.where(is_moved, jnp.where(home == groups - 1, 0, home + 1), home)
        local = jnp.where(is_moved, per_group + replica, offset)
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
        rows_per_expert_load: work of loading an expert, in routed rows, for
            calls below ``SPLIT_MIN_TOKENS`` (prefill calls price a load at
            ``PREFILL_ROWS_PER_EXPERT_LOAD``).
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


def _onehot_routing_kernel(
    group_ref,
    ids_ref,
    weights_ref,
    x_ref,
    sizes_ref,
    sorted_ref,
    combine_ref,
    computed_ref,
    sizes_vmem,
    x_vmem,
    sorted_vmem,
    sems,
    *,
    groups: int,
    per_group: int,
    replicas: int,
    rows_per_expert_load: int,
):
    rows, topk = ids_ref.shape
    routes = rows * topk
    local_experts = per_group + replicas
    x_copy = pltpu.make_async_copy(x_ref, x_vmem, sems.at[1])
    x_copy.start()
    lane = lax.broadcasted_iota(jnp.int32, (1, groups * per_group), 1)
    place = _whole_expert_placer(
        _count_routes(ids_ref, lane),
        lane,
        group_ref[0],
        groups=groups,
        per_group=per_group,
        replicas=replicas,
        rows_per_expert_load=rows_per_expert_load,
    )
    local = place(ids_ref[...])
    valid = local >= 0
    # A stable counting sort of the routes, in flat (row, k) order, by local
    # expert with the other groups' routes last: route (t, k) goes to its
    # expert's base, plus that expert's routes of the rows before t, plus
    # those of row t before k. Buckets on lanes, rows on sublanes.
    key = jnp.where(valid, local, local_experts)
    # Lanes for the local experts and the other groups' bucket.
    bucket = lax.broadcasted_iota(
        jnp.int32, (1, pl.cdiv(local_experts + 1, 128) * 128), 1
    )
    hits = [(key[:, k : k + 1] == bucket).astype(jnp.int32) for k in range(topk)]
    per_row = functools.reduce(jnp.add, hits)
    sizes = jnp.sum(per_row, axis=0, keepdims=True)
    sizes_vmem[...] = sizes[:, :local_experts]
    sizes_copy = pltpu.make_async_copy(sizes_vmem, sizes_ref, sems.at[0])
    sizes_copy.start()

    def before(n: int, m: int, axis: int) -> jax.Array:
        """0/1 bf16 [n, m]: index along ``axis`` below the other one."""
        index = [lax.broadcasted_iota(jnp.int32, (n, m), d) for d in (0, 1)]
        return (index[axis] < index[1 - axis]).astype(jnp.bfloat16)

    def dot(a: jax.Array, b: jax.Array) -> jax.Array:
        return jnp.dot(a, b, preferred_element_type=jnp.float32)

    # Both prefix sums on the MXU (a chain of lane rolls takes longer), exact:
    # 0/1 terms against integers bf16 holds (a row's routes per bucket, at
    # most topk; a bucket's routes in 5-bit halves), summed below 2**24.
    buckets = bucket.shape[1]
    halves = lax.broadcasted_iota(jnp.int32, (8, buckets), 0)
    halves = jnp.where(
        halves == 0,
        lax.shift_right_logical(sizes, 5),
        jnp.where(halves == 1, sizes & 31, 0),
    )
    base = dot(halves.astype(jnp.bfloat16), before(buckets, buckets, 0))
    start = dot(before(rows, rows, 1), per_row.astype(jnp.bfloat16))
    start += 32 * base[0:1] + base[1:2]
    start = start.astype(jnp.int32)
    weights = jnp.where(valid, weights_ref[...].astype(jnp.float32), 0.0)
    route = lax.broadcasted_iota(jnp.int32, (1, routes), 1)
    dispatch = jnp.zeros((rows, routes), jnp.float32)
    combine = jnp.zeros((rows, routes), jnp.float32)
    for k in range(topk):
        position = jnp.sum(hits[k] * start, axis=1, keepdims=True)
        start += hits[k]
        sorted_here = position == route
        dispatch += sorted_here.astype(jnp.float32)
        combine += jnp.where(sorted_here, weights[:, k : k + 1], 0.0)
    combine_ref[...] = combine.astype(combine_ref.dtype)
    valid_routes = routes - jnp.sum(jnp.where(bucket == local_experts, sizes, 0))
    computed_ref[...] = (route < valid_routes).astype(jnp.int32)
    # The sorted rows this rank computes (the grouped matmuls read no other
    # row's values), a block of rows at a time through two VMEM slots, each
    # block written out while the next is computed. Exact: one 1 per row of
    # the one-hot dispatch.
    dispatch = dispatch.T.astype(x_vmem.dtype)
    x_copy.wait()
    firsts = list(range(0, routes, _SORTED_ROW_BLOCK))
    copies = []
    for i, first in enumerate(firsts):
        size = min(_SORTED_ROW_BLOCK, routes - first)
        slot = sorted_vmem.at[i % 2, pl.ds(0, size)]
        copies.append(
            pltpu.make_async_copy(
                slot, sorted_ref.at[pl.ds(first, size)], sems.at[2 + i % 2]
            )
        )

        @pl.when(first < valid_routes)
        def _(i=i, first=first, size=size, slot=slot):
            if i >= 2:
                copies[i - 2].wait()
            slot[...] = jnp.dot(
                dispatch[first : first + size],
                x_vmem[...],
                preferred_element_type=jnp.float32,
            ).astype(sorted_vmem.dtype)
            copies[i].start()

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
    rows_per_expert_load: int = ROWS_PER_EXPERT_LOAD,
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
        hidden_states: ``[tokens, hidden]``, the rows to sort.
        experts_start, num_groups, experts_per_group, replicas,
            rows_per_expert_load, interpret: as ``ring_replica_local_ids``.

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
    if not 0 < replicas <= experts_per_group:
        raise ValueError(f"replicas={replicas} outside (0, {experts_per_group}]")
    tokens, topk = topk_ids.shape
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
    hidden = hidden_states.shape[1]
    local_experts = experts_per_group + replicas
    kernel = functools.partial(
        _onehot_routing_kernel,
        groups=num_groups,
        per_group=experts_per_group,
        replicas=replicas,
        rows_per_expert_load=rows_per_expert_load,
    )
    group = lax.div(experts_start.astype(jnp.int32), experts_per_group).reshape(1)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    # The grouped matmuls read the group sizes and the sorted rows from HBM:
    # the kernel writes both there, so XLA copies neither out of VMEM.
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    sizes, sorted_rows, combine, computed = pl.pallas_call(
        kernel,
        out_shape=(
            pltpu.HBM((1, local_experts), jnp.int32),
            pltpu.HBM((routes, hidden), hidden_states.dtype),
            jax.ShapeDtypeStruct((tokens, routes), topk_weights.dtype),
            jax.ShapeDtypeStruct((1, routes), jnp.int32),
        ),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            vmem,
            vmem,
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=(hbm, hbm, vmem, vmem),
        scratch_shapes=[
            pltpu.VMEM((1, local_experts), jnp.int32),
            pltpu.VMEM((tokens, hidden), hidden_states.dtype),
            pltpu.VMEM((2, _SORTED_ROW_BLOCK, hidden), hidden_states.dtype),
            pltpu.SemaphoreType.DMA((4,)),
        ],
        interpret=interpret,
    )(group, topk_ids.astype(jnp.int32), topk_weights, hidden_states)
    return sizes.reshape(-1), sorted_rows, combine, computed.reshape(-1)


# Rows per copy of the combine's prefix: one bf16 sublane tile.
_COMBINE_ROW_BLOCK = 16
# The combine's matmul contracts the prefix rounded up to this many rows: one
# program per 16-row prefix length made the kernel 3.2x larger at 256 routes
# for the same device time.
_COMBINE_STEP_ROWS = 64


def _onehot_combine_kernel(
    computed_ref, combine_ref, rows_hbm, out_ref, rows_vmem, sem, *, eager_blocks: int
):
    routes = rows_hbm.shape[0]
    firsts = list(range(0, routes, _COMBINE_ROW_BLOCK))
    copies = [
        pltpu.make_async_copy(
            rows_hbm.at[pl.ds(first, size)], rows_vmem.at[pl.ds(first, size)], sem
        )
        for first in firsts
        for size in [min(_COMBINE_ROW_BLOCK, routes - first)]
    ]
    # The copies are latency-bound: the blocks a rank usually needs start
    # before the prefix length is known.
    for copy in copies[:eager_blocks]:
        copy.start()
    valid = jnp.sum((computed_ref[...] != 0).astype(jnp.int32))
    blocks = pl.cdiv(valid, _COMBINE_ROW_BLOCK)
    for i, copy in enumerate(copies[eager_blocks:], eager_blocks):
        pl.when(i < blocks)(copy.start)
    for copy in copies[:eager_blocks]:
        copy.wait()
    for i, copy in enumerate(copies[eager_blocks:], eager_blocks):
        pl.when(i < blocks)(copy.wait)

    @pl.when(valid == 0)
    def _():
        out_ref[...] = jnp.zeros_like(out_ref)

    # One matmul per prefix length in whole steps: it contracts the prefix in
    # one pass, as XLA's matmul over all the rows does, where the rows past
    # the prefix add exact zeros.
    lengths = sorted(
        {
            min(pl.cdiv(first + 1, _COMBINE_STEP_ROWS) * _COMBINE_STEP_ROWS, routes)
            for first in firsts
        }
    )
    for lo, size in zip([0, *lengths], lengths):

        @pl.when((valid > lo) & (valid <= size))
        def _(size=size):
            rows = rows_vmem[:size]
            row = lax.broadcasted_iota(jnp.int32, rows.shape, 0)
            # A select, not a product: rows the grouped matmuls left unwritten,
            # and rows not copied in this call, may hold NaN, and 0 * NaN is NaN.
            rows = jnp.where(row < valid, rows, jnp.zeros_like(rows))
            out_ref[...] = jnp.dot(
                combine_ref[:, :size], rows, preferred_element_type=jnp.float32
            ).astype(out_ref.dtype)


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
        num_groups: expert groups on the ring: a rank's prefix is about
            ``M / num_groups`` rows, and twice that is copied without waiting
            for the prefix length. The levelled placement keeps a rank within
            that (17-47 rows at a mean of 32, Dirichlet-skewed routing over 8
            groups); a longer prefix costs one more copy latency.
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
    eager_blocks = max(1, pl.cdiv(2 * routes // num_groups, _COMBINE_ROW_BLOCK))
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
