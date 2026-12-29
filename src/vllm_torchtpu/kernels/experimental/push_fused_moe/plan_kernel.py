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
"""The dispatch and shard tables of the push layer as one TensorCore kernel.

Every table below is a function of the exchanged [ep, e_total] pair counts,
this shard's expert-sorted segment starts and its rank. In XLA they are
some fifty small fusions (host.push_dispatch_tables, the plan's run tables
and v2's shard_* tables) whose fixed cost per op dominates; here they are
one kernel over [ep, 128]-lane tiles (one sublane row per destination or
source, local experts on lanes). Same integers as the XLA tables.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.push_fused_moe import tc_exchange as tx
from vllm_torchtpu.kernels.fused_moe.v2.host import (
    COUNT_VISITS,
    ROWBLK,
    ROWBLK_SHIFT,
    off_shard_slab_row,
    pow2_shift,
)
from vllm_torchtpu.kernels.quantized_matmul import shared_expert

LANES = 128


def _lane_excl_cumsum(x):
    """Exclusive prefix sum along the lanes of an int32 [rows, 128] tile."""
    lane = lax.broadcasted_iota(jnp.int32, x.shape, 1)
    inc = x
    k = 1
    while k < x.shape[1]:
        inc = inc + jnp.where(lane >= k, pltpu.roll(inc, k, 1), 0)
        k *= 2
    return inc - x


def _pad_rows(x, rows):
    return jnp.concatenate([x, jnp.zeros((rows - x.shape[0], x.shape[1]), x.dtype)])


def _transpose(x):
    """[r, 128] -> [128, 128] transposed (rows past r are zero)."""
    return _pad_rows(x, LANES).T


def _sel(cond, x):
    return jnp.where(cond, x, 0)


def _flatten_rows(x, g, n):
    """[rows, 128] with g live lanes per row -> the n = rows * g words laid
    end to end, as ceil(n / 128) [1, 128] rows."""
    return _flatten_row_list([x[d : d + 1] for d in range(x.shape[0])], g, n)


def _flatten_row_list(rows, g, n):
    """`_flatten_rows` of a list of [1, 128] rows."""
    lane = lax.broadcasted_iota(jnp.int32, (1, LANES), 1)
    flat = [jnp.zeros((1, LANES), rows[0].dtype) for _ in range(-(-n // LANES))]
    for d, x_d in enumerate(rows):
        r, off = divmod(d * g, LANES)
        if r >= len(flat):
            break
        piece = pltpu.roll(x_d, off, 1) if off else x_d
        flat[r] = flat[r] + _sel((lane >= off) & (lane < off + g), piece)
        if off + g > LANES:
            flat[r + 1] = flat[r + 1] + _sel(lane < off + g - LANES, piece)
    return flat


def _tables(r3, seg3, me, *, ep, g, n_pre, tile_m, light_prepush=0):
    """All tables from r3 [ep (s), ep (d), 128] (rows_by_dest[s, d*g+e] on
    lane e, zero past g), seg3 [ep (d), 128] (segment starts, same lanes)
    and the scalar rank `me`; see build_push_tables for the outputs."""
    i32 = jnp.int32
    lane = lax.broadcasted_iota(i32, (ep, LANES), 1)
    row = lax.broadcasted_iota(i32, (ep, LANES), 0)
    real = lane < g
    ar3 = (r3 + (ROWBLK - 1)) & i32(-ROWBLK)
    ea = functools.reduce(lambda a, b: a + b, [ar3[s] for s in range(ep)])  # [d, e]
    zero = jnp.zeros((ep, LANES), i32)
    mine = zero  # [d, e] my pairs per expert: r3[me]
    run_me = zero  # [d, e] sum_{s < me} ar3[s]
    ar_src_me = zero  # [d, e] ar3[me]
    for s in range(ep):
        mine = mine + _sel(me == s, r3[s])
        run_me = run_me + _sel(s < me, ar3[s])
        ar_src_me = ar_src_me + _sel(me == s, ar3[s])
    # [s, e] views of the column d == me.
    r_dme = zero
    ar_dme = zero
    for d in range(ep):
        r_dme = r_dme + _sel(
            row == d, jnp.sum(_sel(row == me, r3[d]), 0, keepdims=True)
        )
        ar_dme = ar_dme + _sel(
            row == d, jnp.sum(_sel(row == me, ar3[d]), 0, keepdims=True)
        )
    local_base = _lane_excl_cumsum(ea)

    # Visit lists: experts with rows, most rows first, ties by index
    # (v2's expert_visit_list key, ranked by compare). From here on the
    # visit tables are worked in the [e or v, d] layout they are stored in
    # (experts, then visits, on sublanes): rank is a permutation of [0, g)
    # over each destination's experts, so expert e of destination d lands on
    # sublane rank[d, e] by selects alone (gathering per visit instead costs
    # a cross-lane reduction per visit and table).
    gr = -(-g // 8) * 8
    sub = lax.broadcasted_iota(i32, (gr, LANES), 0)
    col = lax.broadcasted_iota(i32, (gr, LANES), 1)  # destination d

    def to_t(x):
        return _transpose(x)[:gr]

    def row_of(x, e):
        return jnp.broadcast_to(x[e : e + 1], (gr, LANES))

    ea_t = to_t(ea)
    real_t = (sub < g) & (col < ep)
    key = jnp.where(real_t, sub - ea_t * g, i32(2**30))
    rank = jnp.zeros((gr, LANES), i32)
    for e in range(g):
        rank = rank + (row_of(key, e) < key).astype(i32)
    n_visit = jnp.sum((real_t & (ea_t > 0)).astype(i32), 0, keepdims=True)  # [1, d]
    if light_prepush:
        # The SparseCore pre-push carries the n_pre LIGHTEST experts with
        # rows (lightest at 0), so it moves the fewest bytes. The rest follow
        # most rows first (1), or (2) rising to the heaviest mid-kernel and
        # falling back: the heavy experts' rows, now dispatched by the
        # kernel, get visits to arrive in. Both keep a light expert last,
        # whose result push is the kernel's exposed tail. Same experts, same
        # tiles: only the visit order changes.
        n_lp = jnp.minimum(n_visit, n_pre)
        m = n_visit - n_lp
        light = (rank >= m) & (rank < n_visit)
        rest = rank
        if light_prepush == 2:
            # Most-rows rank r: odd r rise on the left, even r fall on the
            # right from the peak r = 0.
            half = m >> 1
            rest = jnp.where(
                (rank & 1) == 1, half - 1 - (rank >> 1), half + (rank >> 1)
            )
        rank = jnp.where(
            light, n_visit - 1 - rank, jnp.where(rank < m, rest + n_lp, rank)
        )
    tables = [to_t(x) for x in (mine, seg3, local_base + run_me)]
    visit_t = jnp.zeros((gr, LANES), i32)
    got = [visit_t] * len(tables)
    for e in range(g):
        hit = sub == row_of(rank, e)
        visit_t = jnp.where(hit, e, visit_t)
        got = [jnp.where(hit, row_of(x, e), o) for x, o in zip(tables, got)]
    live_t = (sub < n_visit) & (col < ep)  # [v, d]
    cnt_t, src_off_t, dst_t = (_sel(live_t, x) for x in got)
    seg_a_t = jnp.where(sub < g, (col << 24) | (visit_t << 16) | cnt_t, 0)
    seg_c_t = _sel(cnt_t > 0, dst_t)
    recv = jnp.sum(r_dme, 0, keepdims=True)  # [1, e]
    my_visit = jnp.sum(_sel(row == me, _transpose(visit_t)[:ep]), 0, keepdims=True)
    lane1 = lane[:1]
    real1 = lane1 < g
    # rows_at_v (rows this shard receives at its visit v), summed over the
    # pre-push positions straight from the expert layout: column me of rank
    # is my visit of each expert.
    recv_t = jnp.sum(to_t(r_dme), 1, keepdims=True)  # [e, 1]
    at_me = (col == me) & (sub < g) & (rank < n_visit)
    pre_e = at_me & (rank < n_pre)
    odd_e = (rank & 1) == 1
    pre_v = (col != me) & (sub < n_pre)
    odd_v = (sub & 1) == 1
    sc = [
        jnp.sum(_sel(pre_e & ~odd_e, recv_t)),
        jnp.sum(_sel(pre_e & odd_e, recv_t)),
        jnp.sum(_sel(pre_v & ~odd_v, cnt_t)),
        jnp.sum(_sel(pre_v & odd_v, cnt_t)),
    ]
    n_remote = jnp.sum(_sel((col != me) & (sub >= n_pre), cnt_t))
    n_sent = jnp.sum(cnt_t)
    vec = jnp.zeros((1, LANES), i32)
    for j, val in enumerate(sc):
        vec = jnp.where(lane1 == j, val, vec)
    counts_sc = vec
    # meta = [visit positions, 0 x g, recv (g), n_remote, n_sent], laid out
    # as in host.push_dispatch_segments.
    recv_shift = pltpu.roll(recv, g + 1, 1)
    meta = jnp.where((lane1 > g) & (lane1 <= 2 * g), recv_shift, 0)
    meta = jnp.where(lane1 == 0, jnp.max(n_visit), meta)
    meta = jnp.where(lane1 == 2 * g + 1, n_remote, meta)
    meta = jnp.where(lane1 == 2 * g + 2, n_sent, meta)

    # Shard tables, [d, e]: the [s, e] views of column me, with the source s
    # being the destination d of this shard's result pushes.
    out_total = jnp.sum(ar_dme, 1, keepdims=True)  # [d, 1]
    contrib_base = jnp.zeros((ep, 1), i32)  # [d, 1]: out_total of d' < d
    acc_o = jnp.zeros((1, 1), i32)
    for d in range(ep):
        contrib_base = jnp.where(row[:, :1] == d, acc_o, contrib_base)
        acc_o = acc_o + out_total[d : d + 1]
    contrib_off = _lane_excl_cumsum(ar_dme) + contrib_base
    s1 = jnp.zeros((ep, 1), i32)  # [x, 1] rows source x sends to shards < me
    for d in range(ep):
        s1 = s1 + _sel(d < me, jnp.sum(ar3[:, d, :], 1, keepdims=True))
    push_dst = s1 + _lane_excl_cumsum(ar_dme)
    expert_rows = jnp.sum(_sel(row == me, ea), 0, keepdims=True)
    slab_base = jnp.sum(_sel(row == me, local_base), 0, keepdims=True)

    shift = pow2_shift(tile_m, "tile_m")

    def tiles_of(start, rows):
        last = start + jnp.maximum(rows, 1) - 1
        return _sel(rows > 0, (last >> shift) - (start >> shift) + 1)

    other = row[:, :1] != me  # [d, 1]
    is_me = row[:, :1] == me
    # [x, e]: the mirror tiles of run (me's expert e, source x), whose start
    # is the sum of the rows above x in ar_dme.
    tiles_d = zero
    acc = jnp.zeros((1, LANES), i32)
    for x in range(ep):
        rows_x = ar_dme[x : x + 1]
        tiles_d = jnp.where(row == x, tiles_of(acc, rows_x), tiles_d)
        acc = acc + rows_x
    tot_r3_me = jnp.sum(mine)  # rows this shard sends in total
    tot_ar3_me = jnp.sum(ar_src_me)
    tiles_all_me = jnp.sum(_sel(real, tiles_of(run_me, ar_src_me)))
    sum_e = lambda t: jnp.sum(_sel(real, t), 1, keepdims=True)  # noqa: E731
    cols = [
        _sel(other, sum_e(r_dme)),
        _sel(is_me, tot_r3_me - sum_e(r_dme)),
        _sel(other, sum_e(ar_dme)),
        _sel(is_me, tot_ar3_me - sum_e(ar_dme)),
        _sel(is_me, jnp.sum((real1 & (expert_rows > 0)).astype(i32))),
        _sel(other, sum_e(tiles_d)),
        _sel(is_me, tiles_all_me - sum_e(tiles_d)),
        _sel(is_me, sum_e(tiles_d)),
    ]
    counts = zero
    for j, col in enumerate(cols):
        counts = jnp.where(lane == j, col, counts)
    counts_t = _transpose(counts)  # [count, d]

    # Inputs of the plan's per-pair tables (host.routing_pairs_from_tables):
    # this shard's arrival base per global expert, the mirror base, and the
    # slab row each (source, local expert) run starts at.
    rs_src = jnp.sum(_sel(real, ar_src_me), 1, keepdims=True)  # [d, 1]
    above = jnp.zeros((ep, 1), i32)
    acc_d = jnp.zeros((1, 1), i32)
    for d in range(ep):
        above = jnp.where(row[:, :1] == d, acc_d, above)
        acc_d = acc_d + rs_src[d : d + 1]
    my_recv_base = _sel(real, above + _lane_excl_cumsum(ar_src_me))  # [d, e]
    mir_base = _sel(
        real,
        ((my_recv_base >> shift) + 2 * (row * g + lane)) * tile_m
        + (run_me & (tile_m - 1)),
    )
    run_start_se = zero  # [s, e] = sum over sources above s of ar_dme
    acc = jnp.zeros((1, LANES), i32)
    for x in range(ep):
        run_start_se = jnp.where(row == x, acc, run_start_se)
        acc = acc + ar_dme[x : x + 1]
    run_base = run_start_se + slab_base

    return dict(
        seg=(seg_a_t, src_off_t, seg_c_t),
        small=(meta, my_visit, counts_sc, expert_rows, slab_base),
        kernel_tables=(
            run_start_se >> ROWBLK_SHIFT,
            ar_dme >> ROWBLK_SHIFT,
            contrib_off >> ROWBLK_SHIFT,
            push_dst >> ROWBLK_SHIFT,
            r_dme,
        ),
        counts=counts_t,
        plan=(my_recv_base, mir_base, run_base),
    )


# Rounds of the copy choice: the second pass revisits every replicated
# expert with the counts the first one left.
COPY_CHOICE_PASSES = 2


def replica_layout(g, replicas):
    """(first hot lane, first replica lane) of a layout with `replicas` spare
    slots per rank: every rank's last `replicas` primary slots hold its hot
    experts, and hot slot k of rank d is copied into spare slot k of rank
    (d + 1 + k) % ep, the slots after the primaries."""
    return g - 2 * replicas, g - replicas


# The large-step copy choice's cost of a visited slot, in 0.05 us units, as
# the expert kernel measured at the served DSv4.1 dims (1024-row bucket, FP4,
# 128-row tiles): the expert's weight stream (5.0 us) or its last tile's body
# (64 rows: 5.4 us, 128: 7.1 us) whichever is longer, 7.1 us per full tile
# before it, and 0.25 us of per-visit issue. A shard with at least
# _CHUNK_PAIRS routed pairs (a prefilling one) also spends 0.37 us a visit
# on its dispatch and 15.7 us on the shared expert's down projection before
# its drain. Tuned at those dims (other shapes get a plausible ranking, not a
# calibrated one); a model, not a measurement of the step: it only ranks moves.
_RUNG_UNITS = ((32, 100), (64, 108))
_FULL_TILE_UNITS = 142
_VISIT_ISSUE_UNITS = 5
_CHUNK_PAIRS = 1024
_CHUNK_UNITS = 314
_CHUNK_VISIT_UNITS = 7


def _visit_units(r, tile_m=128):
    """Cost units of one slot visited with r rows (0 for none)."""
    n_full = jnp.maximum(r - 1, 0) // tile_m
    last = r - n_full * tile_m
    rung = jnp.full_like(r, _FULL_TILE_UNITS)
    for h, u in reversed(_RUNG_UNITS):
        rung = jnp.where(last <= h, u, rung)
    return jnp.where(r > 0, n_full * _FULL_TILE_UNITS + rung + _VISIT_ISSUE_UNITS, 0)


def _copy_choice(rows, seg3, *, ep, g, replicas, cost=False, tile_m=128):
    """Pick, for every replicated expert with rows this step, the copy that
    keeps the busiest destination's visited experts lowest, and move its runs.

    rows[s] [d, 128] (rows of source s for local slot e of destination d on
    lane e: `_tables`' r3[s]) and seg3 [d, 128] (this shard's run starts),
    with every routed pair on its primary slot (replica_layout).
    Every shard sees the same exchanged counts, so every shard makes the same
    choice. Per round k, all ranks' k-th hot experts move together: one moves
    to its copy when the copy's destination then visits fewer experts than
    its own would keep (c[host] + 1 < c[owner]). A moved expert's rows, from
    every source, go to the copy: the expert is visited once.

    `cost` (a large step, whose sources split hot experts over both copies
    themselves, large_step_copy_slots) moves a hot expert only onto a copy
    slot no source routes to, and by visit cost (`_cost_rounds`, tiles of
    `tile_m` rows) instead of count: a moved run then never meets another run
    of its source on the copy's slot.

    Returns (rows, seg3, moved) with the moved runs on the copies' slots and
    moved[k] [d, 128] (every lane alike) whether rank d's hot slot k moved."""
    i32 = jnp.int32
    hot0, _ = replica_layout(g, replicas)
    lane = lax.broadcasted_iota(i32, (ep, LANES), 1)
    total = functools.reduce(lambda a, b: a + b, rows)
    vis = (total > 0) & (lane < g)
    # Visited experts per destination, the same value on every lane.
    c = jnp.broadcast_to(jnp.sum(vis.astype(i32), 1, keepdims=True), (ep, LANES))
    moved = [jnp.zeros((ep, LANES), jnp.bool_) for _ in range(replicas)]
    if cost:
        moved = _cost_rounds(
            rows, total, moved, ep=ep, g=g, replicas=replicas, tile_m=tile_m
        )
    else:
        for _ in range(COPY_CHOICE_PASSES):
            for k in range(replicas):
                hot_k = jnp.broadcast_to(
                    jnp.sum(_sel(lane == hot0 + k, vis.astype(i32)), 1, keepdims=True)
                    > 0,
                    (ep, LANES),
                )
                # c of rank (d + 1 + k) % ep, the destination holding d's copy.
                host_c = pltpu.roll(c, ep - 1 - k, 0)
                mv = hot_k & ~moved[k] & (host_c + 1 < c)
                mv_i = mv.astype(i32)
                c = c - mv_i + pltpu.roll(mv_i, 1 + k, 0)
                moved[k] = moved[k] | mv
    for k in range(replicas):
        out_k, in_k = _moved_lanes(moved, k, ep=ep, g=g, replicas=replicas)

        def push(x):
            # x[h - 1 - k, hot slot k] onto copy slot k of row h.
            return pltpu.roll(pltpu.roll(x, 1 + k, 0), replicas, 1)

        rows = [jnp.where(in_k, push(x), jnp.where(out_k, 0, x)) for x in rows]
        seg3 = jnp.where(in_k, push(seg3), seg3)
    return rows, seg3, moved


def _cost_rounds(rows, total, moved, *, ep, g, replicas, tile_m):
    """`_copy_choice`'s rounds for a large step: rank d's hot slot k moves to
    its copy when no source routes a pair to the copy slot and the copy's
    destination, with the moved rows' cost added, stays below d's cost
    (`_visit_units` per visited slot, plus a prefilling shard's own). Every
    value is [ep, 128], alike on every lane of a row. Returns `moved` with
    the moves set."""
    i32 = jnp.int32
    hot0, rep0 = replica_layout(g, replicas)
    lane = lax.broadcasted_iota(i32, (ep, LANES), 1)
    row = lax.broadcasted_iota(i32, (ep, LANES), 0)

    def per_row(x):
        return jnp.broadcast_to(jnp.sum(x, 1, keepdims=True), (ep, LANES))

    pairs = jnp.zeros((ep, LANES), i32)
    for s, x in enumerate(rows):
        pairs = jnp.where(row == s, jnp.sum(_sel(lane < g, x)), pairs)
    # The prefilling shards' per-visit share is taken at the step's start
    # visits: a move shifts it by one visit's few units at most.
    visits = per_row(_sel(lane < g, (total > 0).astype(i32)))
    c = per_row(_sel(lane < g, _visit_units(total, tile_m))) + _sel(
        pairs >= _CHUNK_PAIRS, _CHUNK_UNITS + _CHUNK_VISIT_UNITS * visits
    )
    for _ in range(COPY_CHOICE_PASSES):
        for k in range(replicas):
            p_rows = per_row(_sel(lane == hot0 + k, total))
            # The copy slot of row d's hot slot k sits on row (d + 1 + k) % ep.
            q_rows = pltpu.roll(per_row(_sel(lane == rep0 + k, total)), ep - 1 - k, 0)
            host_c = pltpu.roll(c, ep - 1 - k, 0)
            dq = _visit_units(q_rows + p_rows, tile_m) - _visit_units(q_rows, tile_m)
            mv = (p_rows > 0) & (q_rows == 0) & ~moved[k] & (host_c + dq < c)
            c = (
                c
                - _sel(mv, _visit_units(p_rows, tile_m))
                + pltpu.roll(_sel(mv, dq), 1 + k, 0)
            )
            total = jnp.where((lane == hot0 + k) & mv, 0, total) + _sel(
                lane == rep0 + k, pltpu.roll(_sel(mv, p_rows), 1 + k, 0)
            )
            moved[k] = moved[k] | mv
    return moved


def _moved_lanes(moved, k, *, ep, g, replicas):
    """(the moved hot slot k on its owner's row, its copy slot on the
    copy's row), as [d, 128] masks."""
    hot0, rep0 = replica_layout(g, replicas)
    lane = lax.broadcasted_iota(jnp.int32, (ep, LANES), 1)
    into = pltpu.roll(moved[k].astype(jnp.int32), 1 + k, 0) > 0
    return moved[k] & (lane == hot0 + k), into & (lane == rep0 + k)


def _pull_moved(x, moved, *, ep, g, replicas):
    """x [d, 128] per slot -> the value of the slot each primary slot's pairs
    compute on: a moved hot slot takes its copy slot's."""
    for k in range(replicas):
        out_k, _ = _moved_lanes(moved, k, ep=ep, g=g, replicas=replicas)
        # x[d + 1 + k, copy slot k] onto hot slot k of row d.
        pulled = pltpu.roll(pltpu.roll(x, ep - 1 - k, 0), LANES - replicas, 1)
        x = jnp.where(out_k, pulled, x)
    return x


def _moved_flags(moved, *, ep, replicas):
    """[1, 128]: lane d * replicas + k is 1 where rank d's hot slot k moved."""
    lane = lax.broadcasted_iota(jnp.int32, (1, LANES), 1)
    flags = jnp.zeros((1, LANES), jnp.int32)
    for k in range(replicas):
        col = moved[k][:, :1].astype(jnp.int32)  # [d, 1]
        for d in range(ep):
            flags = jnp.where(lane == d * replicas + k, col[d : d + 1], flags)
    return flags


# Moved flags that fit one uint32 word (`chosen_slots`).
_MOVED_BITS = 32


def chosen_slots(ids, moved, *, ep, g, replicas):
    """Primary slot ids (any shape; ids outside [0, ep * g) kept) -> the slot
    each computes on under the moved flags [1, 128] (`_moved_flags`): the
    XLA form of the pair kernel's placement, for the per-pair tables of steps
    the pair kernel does not serve."""
    hot0, rep0 = replica_layout(g, replicas)
    ids = ids.astype(jnp.int32)
    d = ids // g
    k = ids - d * g - hot0
    hot = (ids >= 0) & (ids < ep * g) & (k >= 0) & (k < replicas)
    flag = jnp.clip(d * replicas + k, 0, LANES - 1)
    if ep * replicas <= _MOVED_BITS:
        # One word of moved bits, each pair's bit picked by a shift: a one-hot
        # [pairs, 128] compare and reduce cost ~4.6 us per 144-row layer.
        lanes = jnp.arange(_MOVED_BITS, dtype=jnp.uint32)
        word = jnp.sum(
            jnp.where(
                moved.reshape(LANES)[:_MOVED_BITS] != 0, jnp.uint32(1) << lanes, 0
            ),
            dtype=jnp.uint32,
        )
        shift = jnp.where(hot, flag, 0).astype(jnp.uint32)
        is_moved = ((word >> shift) & 1) != 0
    else:
        hit = flag[..., None] == jnp.arange(LANES, dtype=jnp.int32)
        is_moved = jnp.sum(jnp.where(hit, moved.reshape(LANES), 0), axis=-1) > 0
    host = d + 1 + k
    host = jnp.where(host >= ep, host - ep, host)
    return jnp.where(hot & is_moved, host * g + rep0 + k, ids)


def large_step_copy_slots(ids, *, ep, g, replicas, split_rows, me=None):
    """One shard's [rows, topk] primary slot ids (ids outside [0, ep * g)
    route nowhere and are kept) -> the slot each pair is pushed to in a step
    too large for the exchange's copy choice, decided from this shard's rows
    alone: of a replicated hot expert this shard routes at least
    `split_rows` rows to, the odd rows go to its copy, so the expert's tiles
    are split between two owners. With `me` (this shard's rank), every such
    row of a hot expert `me` itself owns goes to the copy: a shard pushing a
    large step computes and copies its own rows of an expert on its own
    TensorCore, after its remote pushes, and a hot one keeps it behind every
    other rank. Every copy holds the same weights, so the outputs do not
    change."""
    i32 = jnp.int32
    hot0, rep0 = replica_layout(g, replicas)
    ids = ids.astype(i32)
    d = ids // g
    k = ids - d * g - hot0
    hot = (ids >= 0) & (ids < ep * g) & (k >= 0) & (k < replicas)
    host = d + 1 + k
    host = jnp.where(host >= ep, host - ep, host)
    flat = jnp.where(hot, d * replicas + k, ep * replicas)
    hit = flat[..., None] == jnp.arange(ep * replicas, dtype=i32)
    rows = jnp.sum(hit.reshape(-1, ep * replicas).astype(i32), axis=0)
    # A one-hot select, not a gather: an XLA gather here cost ~8 us/layer at
    # 1024 rows (push MoE layer bench, 1024-row bucket).
    big = jnp.any(hit & (rows >= split_rows), axis=-1)
    moved = (lax.broadcasted_iota(i32, ids.shape, 0) & 1) == 1
    if me is not None:
        moved = moved | (hot & (d == me))
    return jnp.where(big & moved, host * g + rep0 + k, ids)


@functools.cache
def _build(ep, g, n_pre, tile_m, interpret, light_prepush=0):
    def kernel(me_sm, r3_ref, seg3_ref, *outs):
        t = _tables(r3_ref[...], seg3_ref[...], me_sm[0], ep=ep, g=g, n_pre=n_pre,
                    tile_m=tile_m, light_prepush=light_prepush)  # fmt: skip
        _store_tables(t, outs, ep=ep, g=g)

    vmem = pl.BlockSpec(memory_space=pltpu.MemorySpace.VMEM)
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[vmem, vmem],
            out_specs=[vmem] * N_TABLE_OUTS,
            grid=(),
        ),
        out_shape=_table_out_shapes(ep, g),
        interpret=interpret,
        name=f"moe_push_tables_ep{ep}_g{g}"
        + (f"_lp{light_prepush}" if light_prepush else ""),
    )


def build_push_tables(rows_by_dest, seg_start_local, me, *, ep, n_pre, tile_m,
                      interpret=False, light_prepush=0):  # fmt: skip
    """The push layer's dispatch and shard tables in one kernel.

    Returns (seg, dmeta, visit, counts_sc, kernel_tables, expert_rows,
    slab_base, counts, plan_tables) equal to host.push_dispatch_tables(...,
    n_pre)'s (seg, meta, my_visit, counts_sc) and, for the same routing,
    v2's shard_transport_tables_in_blocks [:3] + [5],
    shard_push_tables_in_rows [0] (each transposed to [ep, g_local], the
    layout the expert kernel stages them in), shard_expert_slabs and
    shard_count_vector; plan_tables = (arrival base [e_total], mirror base
    [e_total], run slab base [ep, g_local]) for
    host.routing_pairs_from_tables. `light_prepush` (1 or 2) reorders the
    visits (see _tables) and then has no host equivalent.
    """
    e_total = rows_by_dest.shape[1]
    g = e_total // ep
    if g > LANES or ep > LANES or 2 * g + 3 > LANES:
        raise ValueError(f"the table kernel takes g_local, ep <= {LANES}")
    r3 = jnp.pad(
        rows_by_dest.astype(jnp.int32).reshape(ep, ep, g),
        ((0, 0), (0, 0), (0, LANES - g)),
    )
    me_arr = jnp.asarray(me, jnp.int32).reshape(1)
    outs = _build(ep, g, int(n_pre), int(tile_m), bool(interpret), int(light_prepush))(
        me_arr, r3, _seg3(seg_start_local, ep, g)
    )
    return _unpack_tables(outs)


def _small_sizes(g):
    """Lengths of (meta, visit, pre-push counts, expert rows, slab base)."""
    return (2 * g + 3, g, 8, g, g)


N_TABLE_OUTS = 1 + 5 + 5 + 1 + 3


def _store_tables(t, outs, *, ep, g, padded_plan=False):
    seg_o, small_o, kt_o, counts_o = outs[0], outs[1:6], outs[6:11], outs[11]
    # Flat, as its scalar-prefetch readers take it: a [3, g, ep] output costs
    # XLA a synchronous relayout to 1-D in HBM before the first reader.
    rows = [part[e : e + 1] for part in t["seg"] for e in range(g)]
    _store_flat(seg_o, _flatten_row_list(rows, ep, 3 * g * ep), 3 * g * ep)
    for o, part, n in zip(small_o, t["small"], _small_sizes(g)):
        o[...] = part[0, :n]
    for o, part in zip(kt_o, t["kernel_tables"]):
        o[...] = part[:ep, :g]
    counts_o[...] = t["counts"][:8, :ep]
    pos_o, mir_o, run_o = outs[12:15]
    for o, tile in ((pos_o, t["plan"][0]), (mir_o, t["plan"][1])):
        flat = _flatten_rows(tile, g, ep * g)
        if padded_plan:
            for r, part in enumerate(flat):
                o[pl.ds(r, 1), :] = part
        else:
            _store_flat(o, flat, ep * g)
    run_o[...] = t["plan"][2][:ep] if padded_plan else t["plan"][2][:ep, :g]


def _store_flat(o, flat, n):
    """Store `_flatten_rows`' [1, 128] rows into the 1-D ref o of n words."""
    for r, part in enumerate(flat):
        w = min(LANES, n - r * LANES)
        o[pl.ds(r * LANES, w)] = part[0, :w]


# Where kernel_table_shapes' rest holds the segment table and the dispatch meta.
REST_SEG, REST_META = 7, 8


def kernel_table_shapes(ep, g):
    """Shapes of the tables an expert kernel built with `tables_in_hbm` copies
    into SMEM (store_kernel_tables): (visit, counts) -- all its weight
    prefetch reads -- then (the five [ep, g] kernel tables, expert rows, slab
    base, segment table, dispatch meta). Every [ep, g] or [8, ep] table is
    a whole [ep, 128] / [8, 128] tile and every vector a whole number of
    lanes, so each is one DMA and reads as its scalar-prefetched form did."""
    i32 = jnp.int32
    flat = lambda n: jax.ShapeDtypeStruct((_align(n, LANES),), i32)  # noqa: E731
    tile = jax.ShapeDtypeStruct((ep, LANES), i32)
    first = (flat(g), jax.ShapeDtypeStruct((8, LANES), i32))
    rest = (tile,) * 5 + (flat(g), flat(g), flat(3 * g * ep), flat(2 * g + 3))
    return first, rest


def store_kernel_tables(t, first, rest, plan_refs, moved_ref=None, flags=None,
                        *, ep, g):  # fmt: skip
    """Store `_tables`' outputs where an expert kernel built with
    `tables_in_hbm` reads them: `first` and `rest` refs of
    kernel_table_shapes' shapes, the plan's bases lane-tiled into plan_refs
    (`_table_out_shapes`' padded_plan) and the copy-choice flags into
    moved_ref."""
    visit_o, counts_o = first
    visit_o[...] = t["small"][1][0]
    counts_o[...] = t["counts"][:8]
    *kt_o, rows_o, base_o, seg_o, meta_o = rest
    for o, part in zip(kt_o, t["kernel_tables"]):
        o[...] = part[:ep]
    rows_o[...] = t["small"][3][0]
    base_o[...] = t["small"][4][0]
    rows = [part[e : e + 1] for part in t["seg"] for e in range(g)]
    _store_flat(seg_o, _flatten_row_list(rows, ep, 3 * g * ep), 3 * g * ep)
    meta_o[...] = t["small"][0][0]
    pos_o, mir_o, run_o = plan_refs
    for o, tile in ((pos_o, t["plan"][0]), (mir_o, t["plan"][1])):
        for r, part in enumerate(_flatten_rows(tile, g, ep * g)):
            o[pl.ds(r, 1), :] = part
    run_o[...] = t["plan"][2][:ep]
    if moved_ref is not None:
        moved_ref[...] = flags


def _table_out_shapes(ep, g, padded_plan=False):
    """`padded_plan`: the plan's bases lane-tiled, as pair_tables_values
    reads them ([ceil(ep * g / 128), 128] and [ep, 128])."""
    i32 = jnp.int32
    if padded_plan:
        flat = jax.ShapeDtypeStruct((-(-ep * g // LANES), LANES), i32)
        plan = (flat, flat, jax.ShapeDtypeStruct((ep, LANES), i32))
    else:
        plan = (
            jax.ShapeDtypeStruct((ep * g,), i32),
            jax.ShapeDtypeStruct((ep * g,), i32),
            jax.ShapeDtypeStruct((ep, g), i32),
        )
    return (
        jax.ShapeDtypeStruct((3 * g * ep,), i32),
        *(jax.ShapeDtypeStruct((n,), i32) for n in _small_sizes(g)),
        *(jax.ShapeDtypeStruct((ep, g), i32) for _ in range(5)),
        jax.ShapeDtypeStruct((8, ep), i32),
        *plan,
    )


def _unpack_tables(outs):
    seg, meta, visit, counts_sc, expert_rows, slab_base = outs[:6]
    return (
        seg,
        meta,
        visit,
        counts_sc,
        tuple(outs[6:11]),
        expert_rows,
        slab_base,
        outs[11],
        tuple(outs[12:15]),
    )


def _seg3(seg_start_local, ep, g):
    return jnp.pad(
        seg_start_local.astype(jnp.int32).reshape(ep, g), ((0, 0), (0, LANES - g))
    )


def _relane_counts(cnt, r3_ref, *, count_at, g):
    """Exchanged rows' count words -> r3_ref [s, d, 128] (local expert e of
    destination d on lane e, zero past g). cnt [s, rows, 128] holds every
    source's flat count section starting at word count_at."""
    ep = cnt.shape[0]
    lane = lax.broadcasted_iota(jnp.int32, (ep, LANES), 1)
    for d in range(ep):
        r0, off = divmod(count_at + d * g, LANES)
        lo = cnt[:, r0, :]
        if off:
            lo = pltpu.roll(lo, LANES - off, 1)
            if off + g > LANES:
                hi = pltpu.roll(cnt[:, r0 + 1, :], LANES - off, 1)
                lo = jnp.where(lane < LANES - off, lo, hi)
        r3_ref[:, d, :] = jnp.where(lane < g, lo, 0)


def count_rows(count_at, ep, g):
    """(first row, rows) of the payload slab holding the e_total count words."""
    r_lo = count_at // LANES
    return r_lo, (count_at + ep * g - 1) // LANES - r_lo + 1


def _exchange_name(
    ep,
    width,
    n_rows,
    light_prepush,
    single_barrier,
    part="",
    scatter_rows=False,
    replicas=0,
):
    return (
        f"moe_tc_routing_exchange_ep{ep}_w{width}_rows{n_rows}_tables"
        + (f"_lp{light_prepush}" if light_prepush else "")
        + part
        + ("_1b" if single_barrier else "")
        + ("_rowmap" if scatter_rows else "")
        + (f"_rep{replicas}" if replicas else "")
    )


def _replicas(replicas, ep, g):
    """Validated spare slots per rank for `_copy_choice`."""
    replicas = int(replicas)
    if replicas and not (
        0 < replicas < ep and 2 * replicas <= g and ep * replicas <= LANES
    ):
        raise ValueError(
            f"{replicas} replica slots per rank need 0 < replicas < ep ({ep}), "
            f"as many hot slots before them (g_local {g}) and ep x replicas <= "
            f"{LANES} (the moved flags' row)"
        )
    return replicas


def _moved_out_shapes(replicas):
    return (jax.ShapeDtypeStruct((1, LANES), jnp.int32),) if replicas else ()


def _issue_row_copies(src_hbm, dst_hbm, idx_sm, gsem, n_rows, scatter=False):
    """dst[j] = src[idx[j]], one local DMA per row, left in flight on gsem;
    `scatter`: dst[idx[j] & 0xFFFF] = src[idx[j] >> 16] (build_local_ranks'
    row map), the same copies issued in pair order."""

    def one(j, c):
        if scatter:
            src, dst = idx_sm[j] >> 16, idx_sm[j] & 0xFFFF
        else:
            src, dst = idx_sm[j], j
        pltpu.make_async_copy(
            src_hbm.at[pl.ds(src, 1)], dst_hbm.at[pl.ds(dst, 1)], gsem
        ).start()
        return c

    lax.fori_loop(0, n_rows, one, jnp.int32(0), unroll=8)


def exchange_tables_values(
    me, cnt, seg3_vm, r3_vm, *, count_at, ep, g, n_pre, tile_m, light_prepush=0,
    replicas=0, copy_cost=False,
):  # fmt: skip
    """`_tables` from the exchanged count words, for any kernel to run: cnt
    [ep, rows, 128] holds every source's count section from word count_at,
    seg3_vm [ep, 128] this shard's run starts (None: `_run_starts` of its
    own count section), r3_vm an [ep, ep, 128] VMEM scratch. With
    `replicas`, `_copy_choice` first moves the chosen copies' runs; the
    plan's arrival and mirror bases are then given per primary slot (the
    payload's ids, `_pull_moved`). Returns (tables, `_moved_flags` [1, 128]
    or None)."""
    _relane_counts(cnt, r3_vm, count_at=count_at, g=g)
    seg3 = _run_starts(r3_vm, me, ep=ep, g=g) if seg3_vm is None else seg3_vm[...]
    moved = None
    if replicas:
        rows, seg3, moved = _copy_choice(
            [r3_vm[s] for s in range(ep)],
            seg3,
            ep=ep,
            g=g,
            replicas=replicas,
            cost=copy_cost,
            tile_m=tile_m,
        )
        for s, x in enumerate(rows):
            r3_vm[s] = x
    t = _tables(r3_vm[...], seg3, me, ep=ep, g=g, n_pre=n_pre, tile_m=tile_m,
                light_prepush=light_prepush)  # fmt: skip
    if not replicas:
        return t, None
    rb, mb, run = t["plan"]
    pull = functools.partial(_pull_moved, moved=moved, ep=ep, g=g, replicas=replicas)
    t["plan"] = (pull(rb), pull(mb), run)
    return t, _moved_flags(moved, ep=ep, replicas=replicas)


def _run_starts(r3_vm, me, *, ep, g):
    """Shard me's segment starts [d, 128] (lane e of row d: its pairs on
    experts before d * g + e, the expert-sorted local order's run starts),
    from its own count section r3_vm[me]."""
    lane = lax.broadcasted_iota(jnp.int32, (ep, LANES), 1)
    row = lax.broadcasted_iota(jnp.int32, (ep, LANES), 0)
    mine = _sel(lane < g, r3_vm[me])
    totals = jnp.sum(mine, 1, keepdims=True)  # [d, 1]
    above = jnp.zeros((ep, 1), jnp.int32)
    for d in range(ep - 1):
        above = above + _sel(row[:, :1] > d, totals[d : d + 1])
    return _sel(lane < g, above + _lane_excl_cumsum(mine))


def _tables_after_exchange(
    me, out_hbm, dst_hbm, seg3_vm, outs, csem, gsem, cnt_vm, r3_vm, *, g,
    replicas=0, moved_o=None, padded_plan=False, **kw
):  # fmt: skip
    """Every peer's row has landed in out_hbm; the row copies may still be in
    flight, and the tables are built meanwhile from the exchanged counts.
    `kw`: count_at and _tables' ep, n_pre, tile_m, light_prepush. With
    `replicas` moved_o [1, 128] gets the copy choice's flags (see
    exchange_tables_values)."""
    count_at = kw.pop("count_at")
    ep = kw["ep"]
    r_lo, n_cnt = count_rows(count_at, ep, g)
    cp = pltpu.make_async_copy(out_hbm.at[:, pl.ds(r_lo, n_cnt), :], cnt_vm, csem)
    cp.start()
    cp.wait()
    t, flags = exchange_tables_values(
        me, cnt_vm[...], seg3_vm, r3_vm, count_at=count_at - r_lo * LANES,
        g=g, replicas=replicas, **kw,
    )  # fmt: skip
    if replicas:
        moved_o[...] = flags
    _store_tables(t, outs, ep=ep, g=g, padded_plan=padded_plan)
    if dst_hbm is not None:
        pltpu.make_async_copy(dst_hbm, dst_hbm, gsem).wait()


def _table_scratch(ep, n_cnt):
    """The count words and their re-laned [s, d, 128] form."""
    return (
        pltpu.VMEM((ep, n_cnt, LANES), jnp.int32),
        pltpu.VMEM((ep, ep, LANES), jnp.int32),
    )


@functools.cache
def _build_exchange_rows_tables(
    ep,
    width,
    n_rows,
    count_at,
    g,
    n_pre,
    tile_m,
    light_prepush=0,
    single_barrier=False,
    scatter_rows=False,
    replicas=0,
    copy_rows=True,
    copy_cost=False,
):
    slab_rows = tx._slab_rows(width)
    n_cnt = count_rows(count_at, ep, g)[1]
    table_kw = dict(
        g=g,
        count_at=count_at,
        ep=ep,
        n_pre=n_pre,
        tile_m=tile_m,
        light_prepush=light_prepush,
        replicas=replicas,
        copy_cost=copy_cost,
    )
    n_outs = N_TABLE_OUTS + bool(replicas)

    def kernel(rank_sm, idx_sm, x_hbm, *refs):
        if copy_rows:
            src_hbm, seg3_vm, out_hbm, dst_hbm, *rest = refs
        else:
            seg3_vm, out_hbm, *rest = refs
            src_hbm = dst_hbm = None
        outs = rest[:N_TABLE_OUTS]
        moved_o = rest[N_TABLE_OUTS] if replicas else None
        send_sem, recv_sem, lsem, gsem, csem, cnt_vm, r3_vm = rest[n_outs:]
        me = rank_sm[0]
        tx._exchange(
            ep,
            me,
            x_hbm,
            out_hbm,
            send_sem,
            recv_sem,
            lsem,
            (
                (
                    lambda: _issue_row_copies(
                        src_hbm, dst_hbm, idx_sm, gsem, n_rows, scatter_rows
                    )
                )
                if copy_rows
                else (lambda: None)
            ),
            single_barrier=single_barrier,
        )
        _tables_after_exchange(
            me, out_hbm, dst_hbm, seg3_vm, outs, csem, gsem, cnt_vm, r3_vm,
            moved_o=moved_o, **table_kw,
        )  # fmt: skip

    def fn(packed, rank, rows, idx, seg_start_local):
        idx = idx.astype(jnp.int32).reshape(-1)
        r, slab = tx._payload(packed, rank, width)
        vmem = pl.BlockSpec(memory_space=pltpu.MemorySpace.VMEM)
        gathered_shape = (
            (jax.ShapeDtypeStruct((n_rows, *rows.shape[1:]), rows.dtype),)
            if copy_rows
            else ()
        )
        out, *tables = pl.pallas_call(
            kernel,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=2,
                in_specs=[tx._HBM] * (1 + copy_rows) + [vmem],
                out_specs=(tx._HBM,) * (1 + copy_rows) + (vmem,) * n_outs,
                scratch_shapes=(pltpu.SemaphoreType.DMA,) * 5
                + _table_scratch(ep, n_cnt),
                grid=(),
            ),
            out_shape=(jax.ShapeDtypeStruct((ep, slab_rows, LANES), jnp.int32),)
            + gathered_shape
            + _table_out_shapes(ep, g)
            + _moved_out_shapes(replicas),
            compiler_params=tx._compiler_params(),
            name=_exchange_name(
                ep,
                width,
                n_rows,
                light_prepush,
                single_barrier,
                ("" if copy_rows else "_norows") + ("_cc" if copy_cost else ""),
                scatter_rows=scatter_rows,
                replicas=replicas,
            ),
        )(r, idx, slab, *((rows,) if copy_rows else ()), _seg3(seg_start_local, ep, g))
        gathered = tables.pop(0) if copy_rows else None
        moved = (tables.pop(),) if replicas else ()
        # The raw [ep, rows, 128] payload, for build_pair_tables, then the
        # copy choice's flags with `replicas`.
        return (
            (tx._unpad(out, ep, width), gathered)
            + _unpack_tables(tables)
            + (out,)
            + moved
        )

    return fn


def build_exchange_rows_tables(
    *,
    ep,
    width,
    n_rows,
    count_at,
    e_total,
    n_pre,
    tile_m,
    light_prepush=0,
    single_barrier=False,
    scatter_rows=False,
    replicas=0,
    copy_rows=True,
    copy_cost=False,
):
    """tc_exchange.build_tc_exchange_all_gather_rows' kernel that also builds
    build_push_tables' tables from the exchanged counts (words
    [count_at, count_at + e_total) of every rank's payload), while its row
    copies finish. fn(packed, rank, rows, idx, seg_start_local) ->
    (exchange, rows[idx], *build_push_tables(...), raw payload); with
    `scatter_rows`, idx is build_local_ranks' row map and the rows are the
    ones it maps. With `replicas` (spare slots per rank, see replica_layout)
    the tables follow `_copy_choice`, the plan's arrival and mirror bases are
    per primary slot, and a last output [1, 128] holds the moved flags
    (`_moved_flags`, build_pair_tables' `moved`); `copy_cost` picks them by
    visit cost, onto empty copies only (`_copy_choice`). With `copy_rows=False` the
    kernel copies no rows and returns None in their place: the caller copies
    them elsewhere (the fused shared expert, layer.fused_ep_moe_push's
    `shared_row_copies`)."""
    g = e_total // ep
    if g > LANES or ep > LANES or 2 * g + 3 > LANES:
        raise ValueError(f"the table kernel takes g_local, ep <= {LANES}")
    return _build_exchange_rows_tables(
        ep,
        width,
        n_rows,
        count_at,
        g,
        int(n_pre),
        int(tile_m),
        int(light_prepush),
        bool(single_barrier),
        bool(scatter_rows),
        _replicas(replicas, ep, g),
        bool(copy_rows),
        bool(copy_cost),
    )


_SEM = pl.BlockSpec(memory_space=pltpu.MemorySpace.SEMAPHORE)
# The split kernels' DMA semaphores: send, recv, local row, row copies.
_N_SPLIT_SEMS = 4


@functools.cache
def _build_exchange_rows_tables_split(
    ep,
    width,
    n_rows,
    count_at,
    g,
    n_pre,
    tile_m,
    light_prepush=0,
    single_barrier=False,
    scatter_rows=False,
    replicas=0,
    dispatch_slab=None,
    payload_pair_rows=1,
    copy_cost=False,
    route=None,
):
    slab_rows = tx._slab_rows(width)
    n_cnt = count_rows(count_at, ep, g)[1]
    table_kw = dict(
        g=g,
        count_at=count_at,
        ep=ep,
        n_pre=n_pre,
        tile_m=tile_m,
        light_prepush=light_prepush,
        replicas=replicas,
        copy_cost=copy_cost,
    )
    pair_rows = not scatter_rows

    def start_kernel(rank_sm, idx_vm, x_hbm, src_hbm, out_hbm, dst_hbm, sems, *rest):
        # The dispatch slab and its receive semaphores, if asked for, are
        # only allocated here (see build_exchange_rows_tables_split).
        idx_sm, isem = rest[-2:]
        # The row indices arrive in VMEM and are copied to SMEM here, not
        # scalar-prefetched: a prefetch is waited before the body starts, and
        # would hold this shard's barrier signals -- which release every peer
        # when this shard arrives last -- behind the copy.
        idx_copy = pltpu.make_async_copy(idx_vm, idx_sm, isem)
        idx_copy.start()
        send_sem, recv_sem, lsem, gsem = (sems.at[i] for i in range(_N_SPLIT_SEMS))

        def row_copies():
            idx_copy.wait()
            _issue_row_copies(src_hbm, dst_hbm, idx_sm, gsem, n_rows, scatter_rows)

        tx._exchange_start(
            ep,
            rank_sm[0],
            x_hbm,
            out_hbm,
            send_sem,
            recv_sem,
            lsem,
            row_copies,
            single_barrier=single_barrier,
        )

    def routed_start_kernel(rank_sm, *refs):
        # start_kernel with build_local_route's work in it: the payload is
        # built into the x output (VMEM, live until done) and the row order
        # into SMEM while this shard waits on its peers' barrier signals.
        r_topk, r_t_local, r_e_total, r_layout, r_bits = route
        n_in = 3 if r_bits else 2
        (pairs_vm, *bits), src_hbm = refs[: n_in - 1], refs[n_in - 1]
        x_vm, out_hbm, dst_hbm, sems, *rest = refs[n_in:]
        idx_sm, isem, packed_vm, tok_vm, seg_vm = rest[-5:]
        send_sem, recv_sem, lsem, gsem = (sems.at[i] for i in range(_N_SPLIT_SEMS))
        idx_copy = pltpu.make_async_copy(tok_vm.at[0], idx_sm, isem)

        def route_payload():
            _local_route_kernel(
                pairs_vm, bits[0] if bits else None, packed_vm, tok_vm, seg_vm,
                n=n_rows, topk=r_topk, t_local=r_t_local, e_total=r_e_total,
                layout=r_layout,
            )  # fmt: skip
            idx_copy.start()
            p_rows = packed_vm.shape[0]
            x_vm[0, pl.ds(0, p_rows), :] = packed_vm[...]
            if p_rows < slab_rows:
                x_vm[0, pl.ds(p_rows, slab_rows - p_rows), :] = jnp.zeros(
                    (slab_rows - p_rows, LANES), jnp.int32
                )

        def row_copies():
            idx_copy.wait()
            _issue_row_copies(src_hbm, dst_hbm, idx_sm, gsem, n_rows, scatter_rows)

        tx._exchange_start(
            ep,
            rank_sm[0],
            x_vm,
            out_hbm,
            send_sem,
            recv_sem,
            lsem,
            row_copies,
            single_barrier=single_barrier,
            while_signalled=route_payload,
        )

    def done_kernel(rank_sm, x_hbm, src_hbm, out_in, dst_in, sems, seg3_vm, *rest):
        # src_hbm is only kept live for the row copies still reading it;
        # out_in and dst_in are out_hbm and dst_hbm (aliased).
        del src_hbm, out_in, dst_in
        out_hbm, dst_hbm = rest[:2]
        outs = rest[2 : 2 + N_TABLE_OUTS]
        rest = rest[2 + N_TABLE_OUTS :]
        if pair_rows:
            pay_o, *rest = rest
        moved_o = None
        if replicas:
            moved_o, *rest = rest
        if pair_rows:
            psem, *rest = rest
        csem, cnt_vm, r3_vm = rest
        send_sem, recv_sem, lsem, gsem = (sems.at[i] for i in range(_N_SPLIT_SEMS))
        me = rank_sm[0]
        tx._exchange_wait(ep, me, x_hbm, out_hbm, send_sem, recv_sem, lsem)
        if pair_rows:
            pay = pltpu.make_async_copy(
                out_hbm.at[:, pl.ds(0, pay_o.shape[1]), :], pay_o, psem
            )
            pay.start()
        _tables_after_exchange(
            me, out_hbm, dst_hbm, seg3_vm, outs, csem, gsem, cnt_vm, r3_vm,
            moved_o=moved_o, padded_plan=dispatch_slab is not None, **table_kw,
        )  # fmt: skip
        if pair_rows:
            pay.wait()

    dispatch_shapes = ()
    if dispatch_slab is not None:
        slab_shape, slab_dtype, n_dsems = dispatch_slab
        dispatch_shapes = (
            jax.ShapeDtypeStruct(slab_shape, jnp.dtype(slab_dtype)),
            pltpu.SemaphoreType.DMA((n_dsems,)),
        )

    def start(packed, rank, rows, idx):
        idx = idx.astype(jnp.int32).reshape(-1)
        r, slab = tx._payload(packed, rank, width)
        out, gathered, sems, *dispatch = pl.pallas_call(
            start_kernel,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                in_specs=[
                    pl.BlockSpec(memory_space=pltpu.MemorySpace.VMEM),
                    tx._HBM,
                    tx._HBM,
                ],
                out_specs=(tx._HBM, tx._HBM, _SEM)
                + ((tx._HBM, _SEM) if dispatch_shapes else ()),
                scratch_shapes=(
                    pltpu.SMEM((n_rows,), jnp.int32),
                    pltpu.SemaphoreType.DMA,
                ),
                grid=(),
            ),
            out_shape=(
                jax.ShapeDtypeStruct((ep, slab_rows, LANES), jnp.int32),
                jax.ShapeDtypeStruct((n_rows, *rows.shape[1:]), rows.dtype),
                pltpu.SemaphoreType.DMA((_N_SPLIT_SEMS,)),
            )
            + dispatch_shapes,
            compiler_params=tx._compiler_params(),
            name=_exchange_name(
                ep,
                width,
                n_rows,
                light_prepush,
                single_barrier,
                "_start" + ("_ds" if dispatch_shapes else ""),
                scatter_rows,
            ),
        )(r, idx, slab, rows)
        return (r, slab, out, gathered, sems), tuple(dispatch)

    def routed_start(pairs, scale_bits, rank, rows):
        """start(packed, rank, rows, idx) of build_local_route(pairs,
        scale_bits, ...)'s packed and tok, built in the same call."""
        r_topk, r_t_local, r_e_total, r_layout, r_bits = route
        if (scale_bits is not None) != r_bits:
            raise ValueError("scale_bits come with a route built for them")
        lanes = _align(n_rows, LANES)
        args = [
            jnp.pad(
                pairs.astype(jnp.int32), (0, lanes - n_rows), constant_values=r_e_total
            ).reshape(1, lanes)
        ]
        if r_bits:
            bits = scale_bits.astype(jnp.int32)
            args.append(
                jnp.pad(bits, (0, _align(r_t_local, LANES) - r_t_local)).reshape(1, -1)
            )
        r = jnp.asarray(rank).astype(jnp.int32).reshape(-1)[:1]
        vmem = pl.BlockSpec(memory_space=pltpu.MemorySpace.VMEM)
        x_slab, out, gathered, sems, *dispatch = pl.pallas_call(
            routed_start_kernel,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                in_specs=[vmem] * len(args) + [tx._HBM],
                out_specs=(vmem, vmem, tx._HBM, _SEM)
                + ((tx._HBM, _SEM) if dispatch_shapes else ()),
                scratch_shapes=(
                    pltpu.SMEM((lanes,), jnp.int32),
                    pltpu.SemaphoreType.DMA,
                    pltpu.VMEM((r_layout[2] // LANES, LANES), jnp.int32),
                    pltpu.VMEM((1, lanes), jnp.int32),
                    pltpu.VMEM((1, _align(r_e_total, LANES)), jnp.int32),
                ),
                grid=(),
            ),
            out_shape=(
                pltpu.VMEM((1, slab_rows, LANES), jnp.int32),
                pltpu.VMEM((ep, slab_rows, LANES), jnp.int32),
                jax.ShapeDtypeStruct((n_rows, *rows.shape[1:]), rows.dtype),
                pltpu.SemaphoreType.DMA((_N_SPLIT_SEMS,)),
            )
            + dispatch_shapes,
            compiler_params=tx._compiler_params(),
            name=_exchange_name(
                ep,
                width,
                n_rows,
                light_prepush,
                single_barrier,
                "_start_rt" + ("_ds" if dispatch_shapes else ""),
                scatter_rows,
            ),
        )(r, *args, rows)
        return (r, x_slab, out, gathered, sems), tuple(dispatch)

    def done(handle, rows, seg_start_local):
        (r, slab, out, gathered, sems), _ = handle
        vmem = pl.BlockSpec(memory_space=pltpu.MemorySpace.VMEM)
        out, gathered, *tables = pl.pallas_call(
            done_kernel,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                in_specs=[tx._HBM, tx._HBM, tx._HBM, tx._HBM, _SEM, vmem],
                out_specs=(tx._HBM, tx._HBM)
                + (vmem,) * (N_TABLE_OUTS + pair_rows + bool(replicas)),
                scratch_shapes=(pltpu.SemaphoreType.DMA,) * (1 + pair_rows)
                + _table_scratch(ep, n_cnt),
                grid=(),
            ),
            out_shape=(
                jax.ShapeDtypeStruct(out.shape, out.dtype),
                jax.ShapeDtypeStruct(gathered.shape, gathered.dtype),
            )
            + _table_out_shapes(ep, g, padded_plan=dispatch_slab is not None)
            + (
                (jax.ShapeDtypeStruct((ep, payload_pair_rows + 1, LANES), jnp.int32),)
                if pair_rows
                else ()
            )
            + _moved_out_shapes(replicas),
            input_output_aliases={3: 0, 4: 1},
            compiler_params=pltpu.CompilerParams(
                disable_bounds_checks=True, disable_semaphore_checks=True
            ),
            name=_exchange_name(
                ep,
                width,
                n_rows,
                light_prepush,
                single_barrier,
                "_done" + ("_cc" if copy_cost else ""),
                scatter_rows,
                replicas,
            ),
        )(r, slab, rows, out, gathered, sems, _seg3(seg_start_local, ep, g))
        moved = (tables.pop(),) if replicas else ()
        # The payload last: for build_pair_tables, its pair and scale rows,
        # copied into VMEM beside the table build (XLA would otherwise stage
        # the whole HBM payload right before that kernel); for the wide path's
        # build_pair_rows, which reads every row, the raw [ep, rows, 128].
        pay = tables.pop() if pair_rows else out
        return (
            (tx._unpad(out, ep, width), gathered)
            + _unpack_tables(tables)
            + (pay,)
            + moved
        )

    if route is not None:
        if scatter_rows or dispatch_slab is None:
            raise ValueError("route serves the fused decode exchange (dispatch_slab)")

        def routed_done(handle, rows, seg_start_local):
            raise ValueError(
                "a routed start's handle holds VMEM buffers: only "
                "exchange_done_side(x_in_vmem=True) takes it"
            )

        return routed_start, routed_done
    return start, done


def build_exchange_rows_tables_split(
    *,
    ep,
    width,
    n_rows,
    count_at,
    e_total,
    n_pre,
    tile_m,
    light_prepush=0,
    single_barrier=False,
    scatter_rows=False,
    replicas=0,
    dispatch_slab=None,
    payload_pair_rows=1,
    copy_cost=False,
    route=None,
):
    """build_exchange_rows_tables' kernel as two calls, so independent work
    can run while its rows are in flight: start(packed, rank, rows, idx) ->
    handle (barrier, every push and row copy issued, none waited);
    done(handle, rows, seg_start_local) -> build_exchange_rows_tables'
    outputs, the last one (the raw payload) cut to the first
    `payload_pair_rows` + 1 rows (pairs, then row-scale bits: what
    build_pair_tables reads) unless `scatter_rows`. `rows` goes to both,
    keeping it live for the copies reading it.
    The handle holds buffers peers are still writing: it is opaque, and goes
    to done once and to nothing else (a copy of it would read rows mid-flight).
    `replicas` and `copy_cost`: as build_exchange_rows_tables, the moved
    flags last. `dispatch_slab` = (shape, dtype, n): start also allocates,
    and returns as handle[1], the expert kernel's dispatch slab and n DMA
    semaphores for
    the rows landing in it, and done returns the plan's bases lane-tiled
    (`_table_out_shapes`' padded_plan), as the expert kernel reads them.
    Neither is touched here: allocated before the exchange barrier, they are
    live on every shard a peer can reach after it, so the expert kernel may
    push rows (and signal their semaphores) before its own barrier.
    `route` = (topk, t_local, e_total, layout, has scale bits), with
    `dispatch_slab`: start is routed_start(pairs, scale_bits, rank, rows),
    which builds build_local_route's payload and row order itself while it
    waits on the barrier, the payload into a VMEM buffer the handle holds;
    the peers' payloads land in VMEM too (exchange_done_side reads both
    there: x_in_vmem; the expert kernel copies its pair rows from there:
    payload_in_vmem)."""
    g = e_total // ep
    if g > LANES or ep > LANES or 2 * g + 3 > LANES:
        raise ValueError(f"the table kernel takes g_local, ep <= {LANES}")
    return _build_exchange_rows_tables_split(
        ep,
        width,
        n_rows,
        count_at,
        g,
        int(n_pre),
        int(tile_m),
        int(light_prepush),
        bool(single_barrier),
        bool(scatter_rows),
        _replicas(replicas, ep, g),
        None if dispatch_slab is None else tuple(dispatch_slab),
        int(payload_pair_rows),
        bool(copy_cost),
        None
        if route is None
        else (int(route[0]), int(route[1]), int(route[2]))
        + (tuple(int(v) for v in route[3]), bool(route[4])),
    )


# build_exchange_rows_tables_split's start builds the routing payload and row
# order itself where the expert kernel builds the pair tables (`route`).
ROUTE_IN_EXCHANGE_START = True


# pair_tables_values builds the scale slab with each source's pairs on lanes
# (_scale_slab_lanes, MXU one-hots in place of lane reductions) wherever that
# build is exact; the column build stays for the rest.
SLAB_PAIRS_ON_LANES = True
# The chip-pair gate_up kernel's scoped VMEM when its side work hands the
# expert kernel its gate/up slots (`w1_prefetch`).
PAIR_SIDE_SLOTS_VMEM = 16 * 1024 * 1024


def handover_fits(hidden, shared_inter):
    """Whether exchange_done_side's handover (`w1_prefetch`) suits a chip-pair
    shared gate_up of these dims: its part after the last weight window is
    the body's third, so the kernel runs three windows from PAIR_SIDE_AT on,
    and its weight windows (fp8) fit PAIR_SIDE_SLOTS_VMEM beside its other
    scratch."""
    width = shared_expert.PAIR_WIDTH
    windows = shared_inter // width
    window_bytes = min(shared_expert.PAIR_DEPTH, windows) * hidden * width
    return (
        windows - shared_expert.PAIR_SIDE_AT == 3
        and window_bytes + (4 << 20) <= PAIR_SIDE_SLOTS_VMEM
    )


def down_fits_slots(slots, w2):
    """Whether exchange_done_side's `staged_down` of the FP8 weight w2 fits
    slot 1 of a W1Prefetch's gate/up slots ((shape, dtype)) as u32 words."""
    (nbuf, rows, cols), dtype = slots
    k, n = w2.shape
    return (
        w2.dtype == jnp.float8_e4m3fn
        and jnp.dtype(dtype) == jnp.uint32
        and nbuf >= 2
        and shared_expert.resident_down_fits(k, n)
        and k // 4 <= rows
        and n <= cols
    )


def exchange_done_side(
    handle, rows, *, ep, count_at, e_total, tile_m, light_prepush=0, replicas=0,
    copy_cost=False, w1_prefetch=None, staged_down=None, x_in_vmem=False,
):  # fmt: skip
    """build_exchange_rows_tables_split's done call (with `dispatch_slab`) as
    work for the chip-pair shared gate_up kernel to run while it waits on its
    weight windows (shared_expert.PairSideWork): it waits the exchange,
    builds the tables and copies each into an HBM output, in the layout an
    expert kernel built with `tables_in_hbm` copies into SMEM itself
    (kernel_table_shapes). The done call's tables were VMEM outputs, which XLA
    evicts to HBM by a copy each for the expert kernel's scalar prefetch.
    Takes start's `handle` once, like done. Returns (the side work, unpack):
    unpack(its outputs) -> (the copied rows, the eleven tables, the pair
    tables' operands: the exchanged payload, the plan's arrival / mirror /
    run bases and, with `replicas`, the copy choice's flags).
    `w1_prefetch` = (w1, spec, priority), spec the kernel.W1Prefetch of a
    `w1_prefetch` expert kernel: the eleven tables go to SMEM outputs, where
    that kernel reads them, and right after the pair kernel's last weight
    window the gate half of visit 0's gate/up slab of w1 (this shard's
    experts) is started into slot 0 of that kernel's gate/up slots, which
    unpack also returns, with their semaphores. `staged_down` (with
    `w1_prefetch`: the shared expert's down weight, FP8) is copied at the
    pair kernel's entry into slot 1 of those slots, which the expert kernel
    fills only once it runs (shared_expert.fp8_down_resident reads it there);
    unpack returns its semaphore, last. Holding the slots in VMEM leaves no
    room for a VMEM copy of its own in the full decode program.
    `x_in_vmem`: the handle's payload and exchanged rows are the VMEM buffers
    of a `route` start; the counts are read in place."""
    g = e_total // ep
    if g > LANES or ep > LANES or 2 * g + 3 > LANES:
        raise ValueError(f"the table kernel takes g_local, ep <= {LANES}")
    replicas = _replicas(replicas, ep, g)
    (_, x_slab, out, gathered, sems), dispatch = handle
    r_lo, n_cnt = count_rows(count_at, ep, g)
    first, rest = kernel_table_shapes(ep, g)
    plan = _table_out_shapes(ep, g, padded_plan=True)[-3:]
    tables = first + rest + plan + _moved_out_shapes(replicas)
    hbm = pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM)
    vmem = pl.BlockSpec(memory_space=pltpu.MemorySpace.VMEM)
    kw = dict(
        count_at=count_at - r_lo * LANES,
        ep=ep,
        g=g,
        n_pre=0,
        tile_m=tile_m,
        light_prepush=light_prepush,
        replicas=replicas,
        copy_cost=copy_cost,
    )

    handover = w1_prefetch is not None
    dispatching = handover and w1_prefetch[1].dispatch is not None
    # The slots and their semaphores (and the dispatch's send semaphore).
    n_pre = (3 + dispatching) if handover else 0
    n_first = len(first)

    def first_gate_half(ins, outs, first_copies):
        """Starts the gate half of visit 0's gate/up slab into slot 0
        (`w1_prefetch`) once the visit list and counts (`first_copies`, into
        the SMEM outputs) have landed."""
        _, spec, priority = w1_prefetch
        slots, sems, up_sems = outs[len(outs) - n_pre :][:3]
        visit_sm, counts_sm = outs[2 : 2 + n_first]
        w1 = ins[5].bitcast(jnp.uint32) if spec.packed4 else ins[5]

        def start():
            for c in first_copies:
                c.wait()
            n_visit = counts_sm[COUNT_VISITS, 0]
            for d in range(1, ep):
                n_visit = n_visit + counts_sm[COUNT_VISITS, d]

            @pl.when(n_visit > 0)
            def _():
                spec.slot_copy(w1, slots, sems, up_sems, visit_sm[0], 0, 0).start(
                    priority=priority
                )

        return start

    def body(me, ins, outs, scratch):
        """A generator (PairSideWork): the counts' copy is left in flight
        across a weight window, the tables' copies to HBM across another."""
        if staged:
            # The kernel's entry (PairSideWork.at_entry): behind its windows.
            w2_words = ins[-1].bitcast(jnp.uint32)
            rows, cols = w2_words.shape
            slots = outs[len(outs) - 1 - n_pre]
            pltpu.make_async_copy(
                w2_words, slots.at[1, pl.ds(0, rows), pl.ds(0, cols)], outs[-1]
            ).start(priority=shared_expert.PAIR_WEIGHT_PRIORITY)
            ins, outs = ins[:-1], outs[:-1]
            yield
        x_hbm = ins[0]
        out_hbm, dst_hbm, *tabs = outs[: len(outs) - n_pre]  # ins[2:4], aliased
        cnt_vm, r3_vm, *stage, csem, tsem = scratch[: len(scratch) - handover]
        send_sem, recv_sem, lsem, gsem = (ins[4].at[i] for i in range(_N_SPLIT_SEMS))
        tx._exchange_wait(ep, me, x_hbm, out_hbm, send_sem, recv_sem, lsem)
        if not x_in_vmem:
            cp = pltpu.make_async_copy(
                out_hbm.at[:, pl.ds(r_lo, n_cnt), :], cnt_vm, csem
            )
            cp.start()
        yield
        if x_in_vmem:
            # The exchanged counts are read where the peers wrote them.
            cnt = out_hbm[:, pl.ds(r_lo, n_cnt), :]
        else:
            cp.wait()
            cnt = cnt_vm[...]
        t, flags = exchange_tables_values(me, cnt, None, r3_vm, **kw)
        store_kernel_tables(
            t,
            stage[:n_first],
            stage[n_first : n_first + len(rest)],
            stage[n_first + len(rest) : n_first + len(rest) + 3],
            stage[-1] if replicas else None,
            flags,
            ep=ep,
            g=g,
        )
        # With the handover the visit list and counts on a semaphore of their
        # own: their waits must not be met by the other tables' bytes.
        copies = [
            pltpu.make_async_copy(
                a, b, scratch[-1] if handover and k < n_first else tsem
            )
            for k, (a, b) in enumerate(zip(stage, tabs))
        ]
        for c in copies:
            c.start()
        if handover:
            start_gate_half = first_gate_half(ins, outs, copies[:n_first])
        yield
        if handover:
            # Right after the last window's dot (PairSideWork.after_windows,
            # three windows: handover_fits): under the windows it would delay
            # them, and in the drain it would land after the kernel.
            start_gate_half()
            if dispatching:
                # The expert kernel's first dispatch window, from this
                # shard's rows once they and the tables have landed.
                for c in copies[n_first:]:
                    c.wait()
                pltpu.make_async_copy(dst_hbm, dst_hbm, gsem).wait()
                window, end = w1_prefetch[1].dispatch
                dpairs_sm = tabs[n_first + REST_SEG]
                dmeta_sm = tabs[n_first + REST_META]
                window(
                    dpairs_sm, dmeta_sm, dst_hbm, ins[6], ins[7], outs[-1], me, 0,
                    jnp.minimum(end, dmeta_sm[0]),
                )  # fmt: skip
            yield
        if not dispatching:
            for c in copies[n_first if handover else 0 :]:
                c.wait()
            pltpu.make_async_copy(dst_hbm, dst_hbm, gsem).wait()

    # Pinned in HBM, where start left them: XLA would stage an operand that
    # fits into VMEM by a copy of its own. The two buffers peers and copies
    # are still writing are aliased to outputs, which keeps them in place.
    pin = functools.partial(pltpu.with_memory_space_constraint, memory_space=pltpu.HBM)
    pre_in, pre_spec, pre_out, pre_out_spec, pre_scratch = (), (), (), (), ()
    # The tables in HBM, where the expert kernel copies them from: XLA places
    # a plain output in VMEM and evicts it by a copy. With the handover the
    # kernel tables go to SMEM, where XLA keeps them for the expert kernel.
    n_kernel_tables = len(first) + len(rest)
    tab_out = [pltpu.HBM(t.shape, t.dtype) for t in tables]
    tab_spec = [hbm] * len(tables)
    if handover:
        w1, spec, _ = w1_prefetch
        pre_in, pre_spec = (pin(w1),), (hbm,)
        slot_sems = pltpu.SemaphoreType.DMA((spec.nbuf,))
        pre_out = (pltpu.VMEM(*spec.slots), slot_sems, slot_sems)
        pre_out_spec = (pl.BlockSpec(memory_space=pltpu.MemorySpace.VMEM), _SEM, _SEM)
        pre_scratch = (pltpu.SemaphoreType.DMA,)  # the visit list and counts
        if dispatching:
            # The dispatch slab (written only by remote pushes, here and in
            # the expert kernel) and its receive semaphores.
            pre_in += (pin(dispatch[0]), dispatch[1])
            pre_spec += (hbm, _SEM)
            pre_out += (pltpu.SemaphoreType.DMA,)
            pre_out_spec += (_SEM,)
        smem = pl.BlockSpec(memory_space=pltpu.MemorySpace.SMEM)
        for k in range(n_kernel_tables):
            tab_out[k] = pltpu.SMEM(tables[k].shape, tables[k].dtype)
            tab_spec[k] = smem
    staged = staged_down is not None
    if staged and not handover:
        raise ValueError("staged_down comes with w1_prefetch")
    staged_in = (pin(staged_down),) if staged else ()
    staged_out = (pltpu.SemaphoreType.DMA,) if staged else ()
    side = shared_expert.PairSideWork(
        operands=(
            pltpu.with_memory_space_constraint(x_slab, pltpu.VMEM)
            if x_in_vmem
            else pin(x_slab),
            pin(rows),
            pltpu.with_memory_space_constraint(out, pltpu.VMEM) if x_in_vmem else out,
            gathered,
            sems,
        )
        + pre_in
        + staged_in,
        in_specs=(vmem if x_in_vmem else hbm,)
        + (hbm,)
        + (vmem if x_in_vmem else hbm,)
        + (hbm,)
        + (_SEM,)
        + pre_spec
        + (hbm,) * staged,
        out_shape=(
            (pltpu.VMEM if x_in_vmem else jax.ShapeDtypeStruct)(out.shape, out.dtype),
            jax.ShapeDtypeStruct(gathered.shape, gathered.dtype),
        )
        + tuple(tab_out)
        + pre_out
        + staged_out,
        out_specs=(vmem if x_in_vmem else hbm, hbm)
        + tuple(tab_spec)
        + pre_out_spec
        + (_SEM,) * staged,
        scratch=(
            pltpu.VMEM((ep, n_cnt, LANES), jnp.int32),
            pltpu.VMEM((ep, ep, LANES), jnp.int32),
            *(pltpu.VMEM(t.shape, t.dtype) for t in tables),
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA,
        )
        + pre_scratch,
        aliases={2: 0, 3: 1},
        body=body,
        # The gate/up slots (26 MB at the served dims) stay in VMEM past the
        # kernel: a smaller claim leaves room for XLA's staging of the shared
        # down weight beside it.
        vmem_limit_bytes=PAIR_SIDE_SLOTS_VMEM if handover else None,
        proj_in_vmem=handover,
        after_windows=handover,
        at_entry=staged,
    )

    def unpack(side_out):
        """With `w1_prefetch`, also (gate/up slots, their semaphores, their up
        halves' semaphores); with `staged_down`, then its semaphore; last."""
        side_out = tuple(side_out)
        staged_sem = side_out[len(side_out) - staged :]
        side_out = side_out[: len(side_out) - staged]
        out_o, gathered_o, *tabs = side_out[: len(side_out) - n_pre]
        n = len(first) + len(rest)
        prefetched = tuple(side_out[len(side_out) - n_pre :])
        return (
            (gathered_o, tuple(tabs[:n]), (out_o, *tabs[n:]))
            + ((prefetched,) if n_pre else ())
            + staged_sem
        )

    return side, unpack


def _local_route_kernel(
    pairs_ref, bits_ref, packed_ref, tok_ref, seg_ref, *, n, topk, t_local, e_total,
    layout,
):  # fmt: skip
    """See build_local_route. pairs_ref [1, L] (lanes past n hold e_total),
    bits_ref [1, B] or None; packed_ref [width / 128, 128], tok_ref [1, L],
    seg_ref [1, E]."""
    i32 = jnp.int32
    scale_at, count_at, width = layout
    p_row = pairs_ref[...]
    lanes = p_row.shape[1]
    lane = lax.broadcasted_iota(i32, (1, lanes), 1)
    # The pairs down the sublanes too: [L, 1].
    p_col = jnp.broadcast_to(p_row, (8, lanes)).T[:, :1]
    sub = lax.broadcasted_iota(i32, (lanes, 1), 0)
    # Stable order by (expert, pair index): unique keys.
    rank = jnp.sum(
        (p_row * lanes + lane < p_col * lanes + sub).astype(i32), 1, keepdims=True
    )
    e_lanes = seg_ref.shape[1]
    e = lax.broadcasted_iota(i32, (1, e_lanes), 1)
    counts = jnp.sum((p_col == e).astype(i32), 0, keepdims=True)
    counts = jnp.where(e < e_total, counts, 0)
    seg_ref[...] = jnp.sum((p_col < e).astype(i32), 0, keepdims=True)
    n_valid = jnp.sum(counts)
    tok = jnp.sum(jnp.where(rank == lane, sub // topk, 0), 0, keepdims=True)
    tok_ref[...] = jnp.where(lane < n_valid, tok, i32(t_local - 1))
    # The flat payload, one 128-word row at a time: pairs, row-scale bits,
    # counts, zero past each.
    rows = []
    for r in range(width // LANES):
        lo = r * LANES
        if lo < scale_at:
            row = p_row[:, lo : lo + LANES]
            row = jnp.where(lane[:, :LANES] + lo < n, row, 0)
        elif lo < count_at:
            off = lo - scale_at
            row = jnp.zeros((1, LANES), i32)
            if bits_ref is not None and off < bits_ref.shape[1]:
                row = bits_ref[:, off : off + LANES]
                row = jnp.where(lane[:, :LANES] + off < t_local, row, 0)
        else:
            off = lo - count_at
            row = jnp.zeros((1, LANES), i32)
            if off < e_lanes:
                row = counts[:, off : off + LANES]
        rows.append(row)
    packed_ref[...] = jnp.concatenate(rows, axis=0)


def local_route_applies(t_local, topk, layout):
    """Whether build_local_route serves this shard's routing."""
    scale_at, count_at, _ = layout
    n = t_local * topk
    return (
        n <= LOCAL_ROUTE_MAX_PAIRS
        and scale_at == _align(n, LANES)
        and (count_at - scale_at in (0, _align(t_local, LANES)))
    )


# The kernel's [pairs, pairs] and [pairs, experts] compares grow
# quadratically; decode buckets of up to 64 rows at top-6/8 fit.
LOCAL_ROUTE_MAX_PAIRS = 512


@functools.cache
def _build_local_route(n, topk, t_local, e_total, layout, has_bits, interpret=False):
    lanes = _align(n, LANES)
    e_lanes = _align(e_total, LANES)
    kern = functools.partial(
        _local_route_kernel, n=n, topk=topk, t_local=t_local, e_total=e_total,
        layout=layout,
    )  # fmt: skip
    if not has_bits:
        base = kern

        def kern(pairs_ref, *outs):
            return base(pairs_ref, None, *outs)

    vmem = pl.BlockSpec(memory_space=pltpu.MemorySpace.VMEM)
    return pl.pallas_call(
        kern,
        in_specs=[vmem] * (1 + has_bits),
        out_specs=(vmem,) * 3,
        out_shape=(
            jax.ShapeDtypeStruct((layout[2] // LANES, LANES), jnp.int32),
            jax.ShapeDtypeStruct((1, lanes), jnp.int32),
            jax.ShapeDtypeStruct((1, e_lanes), jnp.int32),
        ),
        compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
        interpret=interpret,
        name=f"moe_push_local_route_n{n}_e{e_total}",
    )


def build_local_route(pairs, scale_bits, *, topk, e_total, layout, interpret=False):
    """This shard's routing payload and local sort in one kernel, for decode
    buckets (local_route_applies).

    pairs [t_local * topk]: the shard's selections, token-major (e_total =
    routes nowhere); scale_bits [t_local] i32 or None; layout = the payload's
    (scale offset, count offset, width). Returns (packed [width],
    tok [t_local * topk], seg_start [e_total]) equal to layer
    _pack_routing_exchange(pairs, scale_bits, counts, layout) and
    host.local_sort_tokens(pairs, counts) with counts the per-expert pair
    counts. In XLA these are some fifteen small fusions whose fixed cost per
    op dominates at decode sizes."""
    n = pairs.shape[0]
    t_local = n // topk
    lanes = _align(n, LANES)
    p = jnp.pad(pairs.astype(jnp.int32), (0, lanes - n), constant_values=e_total)
    args = [p.reshape(1, lanes)]
    if scale_bits is not None:
        bits = scale_bits.astype(jnp.int32)
        args.append(jnp.pad(bits, (0, _align(t_local, LANES) - t_local)).reshape(1, -1))
    packed, tok, seg = _build_local_route(
        n, int(topk), t_local, int(e_total), tuple(int(v) for v in layout),
        scale_bits is not None, bool(interpret),
    )(*args)  # fmt: skip
    return packed.reshape(-1), tok[0, :n], seg[0, :e_total]


# Most routed pairs a shard build_pair_tables takes: its pair-against-pair
# compares grow with the square of the pair rows (decode buckets up to 64
# tokens a shard at top-6).
PAIR_TABLES_MAX_PAIRS = 3 * LANES


def pair_payload_rows(t_local, topk):
    """Payload rows holding a shard's routed pairs (its row scales follow)."""
    return -(-t_local * topk // LANES)


def pair_tables_apply(t_local, topk, scale_at, scale_rows):
    """Whether build_pair_tables serves this step: every shard's routed pairs
    in the payload's first pair_payload_rows rows, its row scales in the
    next, and an f32 scale slab."""
    n = t_local * topk
    return (
        n <= PAIR_TABLES_MAX_PAIRS
        and scale_at == pair_payload_rows(t_local, topk) * LANES
        and t_local <= LANES
        and scale_rows > 0
    )


def pair_tables_values(
    me, pay, rb, mb, run, moved, *, ep, g, t_local, topk, block, e_total,
    scale_rows, replicas=0, parts=("pos", "slab"),
):  # fmt: skip
    """build_pair_tables' arithmetic on loaded values, for any kernel to run:
    `pay` [ep, R + 1, 128] (payload rows: R = pair_payload_rows of pairs,
    then the row-scale bits), `rb`/`mb` [1, 128 * c] or [c, 128] the arrival and
    mirror bases, `run` [ep, 128] the run bases, `moved` [1, 128] the
    copy-choice flags (with `replicas`, else None). Returns (pos [R, 128],
    mirror [R, 128]) i32, pair q at [q // 128, q % 128], and the scale slab
    f32 [scale_rows, 128]; a part left out of `parts` comes back None."""
    n = t_local * topk
    n_rows = pair_payload_rows(t_local, topk)
    a_rows = -(-4 * scale_rows // 16) * 16
    hot0, rep0 = replica_layout(g, replicas)
    i32, bf16, f32 = jnp.int32, jnp.bfloat16, jnp.float32
    # [s, q] per pair row c: source s's pair c * 128 + q's expert.
    pairs = [pay[:, c, :] for c in range(n_rows)]
    sbits = pay[:, n_rows, :]  # [s, t]: source s's token t's row-scale bits
    pairs_t = [_transpose(p) for p in pairs]  # [q, s]
    shape = (LANES, LANES)
    sub = lax.broadcasted_iota(i32, shape, 0)  # the pair q (rows)
    lane = lax.broadcasted_iota(i32, shape, 1)
    earlier = lane < sub  # [q, q']: q' before q, in one pair row
    row8 = lax.broadcasted_iota(i32, (ep, LANES), 0)

    def col(x, s):
        """Column s of a [q, s] tile, as [q, 1]."""
        return jnp.sum(_sel(lane == s, x), 1, keepdims=True)

    def lookup(table_row, idx):
        """table_row[0, idx[q]] for an [1, 128] table, [q, 1] -> [q, 1]."""
        return jnp.sum(_sel(idx == lane, table_row), 1, keepdims=True)

    def lookup_wide(table, idx):
        """Word idx[q] of a [1, 128 * c] (or [c, 128]) table laid end to end."""
        if table.shape[0] > 1:
            chunks = [table[c : c + 1] for c in range(table.shape[0])]
        else:
            chunks = [table[:, c * LANES : (c + 1) * LANES]
                      for c in range(table.shape[1] // LANES)]  # fmt: skip
        return sum(lookup(t, idx - c * LANES) for c, t in enumerate(chunks))

    def count_before(e_col, rows, c, extra=None):
        """Per pair q of pair row c ([q, 1] experts e_col): how many of the
        pairs before it in `rows` (one [1, 128] row per pair row) have its
        expert, optionally also `extra(c2)` ([q, q'] masks)."""
        total = None
        for c2 in range(c + 1):
            hit = e_col == rows[c2]
            if c2 == c:
                hit = hit & earlier
            if extra is not None:
                hit = hit & extra(c2)
            part = jnp.sum(hit.astype(i32), 1, keepdims=True)
            total = part if total is None else total + part
        return total

    # With replicas the payload carries primary slots. Every pair of a
    # moved expert moved, so ranks among a source's pairs (taken on the
    # primary ids) are unchanged; only where a moved hot expert's pairs
    # land changes: rank (me - 1 - k)'s hot slot k onto this shard's copy
    # slot k, this shard's own hot slot k away.
    moves = []
    if replicas:
        flags = moved
        lane1 = lax.broadcasted_iota(i32, (1, LANES), 1)

        def flag(i):
            return jnp.sum(jnp.where(lane1 == i, flags, 0), 1, keepdims=True) > 0

        for k in range(replicas):
            src = lax.rem(me + ep - 1 - k, ep)
            moves.append(
                (
                    flag(src * replicas + k),
                    src * g + hot0 + k,
                    flag(me * replicas + k),
                )
            )

    def local_slot(e):
        """The slot of this shard pair id e computes on, or < 0 / >= g."""
        loc = e - me * g
        for k, (moved_in, e_in, moved_out) in enumerate(moves):
            loc = jnp.where(moved_in & (e == e_in), rep0 + k, loc)
            loc = jnp.where(moved_out & (loc == hot0 + k), -1, loc)
        return loc

    pos_rows = (None, None)
    if "pos" in parts:
        pos_rows = _own_pair_rows(
            me, pairs, pairs_t, rb, mb, lookup_wide, count_before, sub=sub,
            lane=lane, row8=row8, block=block, e_total=e_total,
        )  # fmt: skip
    if "slab" not in parts:
        return (*pos_rows, None)

    # The scale slab: source s's pair q on one of this shard's experts
    # lands on run_base[s, e - first] plus its rank among the source's
    # pairs on that expert, and carries its token's row-scale bits. Built
    # as layer._scale_slab_onehot builds it (same exactness argument),
    # with the operand rows ordered byte-major per source.
    r_a = lax.broadcasted_iota(i32, (a_rows, LANES), 0)
    # Operand row r holds byte r // scale_rows of slab row r % scale_rows.
    byte_of = sum((r_a >= b * scale_rows).astype(i32) for b in range(1, 4))
    hi_of = r_a - byte_of * scale_rows
    # The lanes build pays from two pair rows on, where the column build's
    # work doubles and sits exposed in the expert kernel's head (at one row it
    # hides visit 0's row-tile load, and the full decode program ran its
    # neighbours slower with the lanes build there); it keeps its counts and
    # run-base bytes exact in bf16 up to three pair rows and 2^16 slab words.
    if SLAB_PAIRS_ON_LANES and 2 <= n_rows <= 3 and scale_rows * LANES <= 1 << 16:
        slab = _scale_slab_lanes(
            pairs, sbits, run, local_slot, r_a=r_a, byte_of=byte_of, hi_of=hi_of,
            ep=ep, g=g, n=n, topk=topk, scale_rows=scale_rows,
        )  # fmt: skip
        return (*pos_rows, slab)
    acc = jnp.zeros((a_rows, LANES), f32)
    for c in range(n_rows):
        q = sub + c * LANES  # the pair's index among the source's
        token_of = (q >= lane * topk) & (q < (lane + 1) * topk)  # [q, t]
        for s in range(ep):
            e_s = col(pairs_t[c], s)
            loc = local_slot(e_s)
            mine = (loc >= 0) & (loc < g) & (q[:, :1] < n)
            rank = count_before(e_s, [p[s : s + 1] for p in pairs], c)
            row = lookup(run[s : s + 1], loc) + rank
            row = jnp.where(mine, row, scale_rows * LANES)  # off the slab: dropped
            bits = jnp.sum(_sel(token_of, sbits[s : s + 1]), 1, keepdims=True)
            hi = row >> 7
            lo = row & (LANES - 1)
            cols = jnp.where(lane == 0, hi, 0)
            for b in range(4):
                cols = jnp.where(lane == 1 + b, (bits >> (8 * b)) & 255, cols)
            rows = cols.T  # row 0: hi, rows 1-4: the bytes
            byte = jnp.zeros((a_rows, LANES), i32)
            for b in range(4):
                byte = jnp.where(byte_of == b, rows[1 + b : 2 + b], byte)
            a = _sel((hi_of == rows[0:1]) & (r_a < 4 * scale_rows), byte)
            onehot = (lo == lane).astype(bf16)  # [q, lane]
            acc = acc + jnp.dot(a.astype(bf16), onehot, preferred_element_type=f32)
    words = acc.astype(i32)
    w = words[0:scale_rows]
    for b in range(1, 4):
        w = w | (words[b * scale_rows : (b + 1) * scale_rows] << (8 * b))
    return (*pos_rows, lax.bitcast_convert_type(w, f32))


def _scale_slab_lanes(
    pairs, sbits, run, local_slot, *, r_a, byte_of, hi_of, ep, g, n, topk,
    scale_rows,
):  # fmt: skip
    """pair_tables_values' scale slab, bit for bit, with each source's pairs
    on lanes ([1, 128] rows) instead of sublanes, so that every per-pair
    lookup is a one-hot [slot, pair] product on the MXU instead of lane
    reductions and lane broadcasts: the pair's rank among its source's
    earlier pairs on its slot (the one-hot times a triangular matrix, then a
    sublane sum); its run base and its source's pairs on its slot in earlier
    pair rows (rows of bytes times the one-hot); its token's scale bytes (one
    matmul for every source); its slab cell (a transposed one-hot). The
    payload carries primary slots, so distinct experts take distinct slots,
    and the plan's run bases lie on the slab (below scale_rows * 128, which
    the caller keeps within 2^16); every integer stays below 2^16 and every
    product sum has a single nonzero term, so it is exact in f32."""
    i32, bf16, f32 = jnp.int32, jnp.bfloat16, jnp.float32
    shape = (LANES, LANES)
    sub = lax.broadcasted_iota(i32, shape, 0)
    lane = lax.broadcasted_iota(i32, shape, 1)
    earlier = (sub < lane).astype(bf16)  # [q', q]: q' before q
    q1 = lax.broadcasted_iota(i32, (1, LANES), 1)
    nt = (((1,), (1,)), ((), ()))  # contract both operands' lanes
    # [4 * ep, t]: byte b of source s's token t's row-scale bits at row b * ep + s.
    sbytes = jnp.concatenate([(sbits >> (8 * b)) & 255 for b in range(4)]).astype(bf16)
    run_hi, run_lo = (run >> 8).astype(bf16), (run & 255).astype(bf16)
    zero8 = jnp.zeros((8, LANES), bf16)
    ones8 = jnp.ones((8, LANES), bf16)
    seen = [None] * ep  # [1, slot]: a source's pairs on the slot in earlier pair rows
    acc = jnp.zeros(r_a.shape, f32)
    for c, e_c in enumerate(pairs):
        tok = (sub == (lane + c * LANES) // topk).astype(bf16)  # [t, q]
        pb = jnp.dot(sbytes, tok, preferred_element_type=f32).astype(i32)  # [4 ep, q]
        loc_c = local_slot(e_c)  # [s, q]
        mine_c = (loc_c >= 0) & (loc_c < g) & (q1 + c * LANES < n)
        for s in range(ep):
            on = (sub == loc_c[s : s + 1]) & mine_c[s : s + 1]  # [slot, q]
            onb = on.astype(bf16)
            before = jnp.dot(onb, earlier, preferred_element_type=f32)
            rank = jnp.sum(jnp.where(on, before, 0.0), 0, keepdims=True)  # [1, q]
            lhs = [run_hi[s : s + 1], run_lo[s : s + 1]]
            lhs += [] if seen[s] is None else [seen[s]]
            lhs = jnp.concatenate(lhs + [zero8[: 8 - len(lhs)]])
            m = jnp.dot(lhs, onb, preferred_element_type=f32)  # [8, q]: the slot's
            row = m[0:1] * 256 + m[1:2] + rank
            if seen[s] is not None:
                row = row + m[2:3]
            if c + 1 < len(pairs):
                part = lax.dot_general(ones8, onb, nt, preferred_element_type=f32)[0:1]
                seen[s] = (part if seen[s] is None else seen[s] + part).astype(bf16)
            row = jnp.where(mine_c[s : s + 1], row.astype(i32), scale_rows * LANES)
            byte = jnp.zeros(r_a.shape, i32)
            for b in range(4):
                byte = jnp.where(byte_of == b, pb[b * ep + s : b * ep + s + 1], byte)
            a = _sel((hi_of == row >> 7) & (r_a < 4 * scale_rows), byte)
            cell = (sub == (row & (LANES - 1))).astype(bf16)  # [lane, q]
            acc = acc + lax.dot_general(
                a.astype(bf16), cell, nt, preferred_element_type=f32
            )
    words = acc.astype(i32)
    w = words[0:scale_rows]
    for b in range(1, 4):
        w = w | (words[b * scale_rows : (b + 1) * scale_rows] << (8 * b))
    return lax.bitcast_convert_type(w, f32)


def _own_pair_rows(
    me, pairs, pairs_t, rb, mb, lookup_wide, count_before, *, sub, lane, row8,
    block, e_total,
):  # fmt: skip
    """pair_tables_values' arrival row and mirror position of this shard's
    own pairs, [R, 128] each. A pair routed nowhere keeps the plan's rank
    within its routing block."""
    me_pairs = [jnp.sum(_sel(row8 == me, p), 0, keepdims=True) for p in pairs]
    blk = pow2_shift(block, "the routing block")
    pos_rows, mir_rows = [], []
    for c, p_t in enumerate(pairs_t):
        e_me = jnp.sum(_sel(lane == me, p_t), 1, keepdims=True)
        before = count_before(e_me, me_pairs, c)
        in_block = count_before(
            e_me, me_pairs, c,
            lambda c2, c=c: ((sub + c * LANES) >> blk) == ((lane + c2 * LANES) >> blk),
        )  # fmt: skip
        # With replicas the bases are already per primary slot (the table
        # kernel's `_pull_moved`).
        base = lookup_wide(rb, e_me)
        mbase = lookup_wide(mb, e_me)
        routed = (e_me >= 0) & (e_me < e_total)
        pos = jnp.where(routed, base + before, in_block)
        mir = jnp.where(routed, mbase + before, in_block)
        both = jnp.where(lane == 0, pos, jnp.where(lane == 1, mir, 0)).T
        pos_rows.append(both[0:1, :])
        mir_rows.append(both[1:2, :])
    return jnp.concatenate(pos_rows), jnp.concatenate(mir_rows)


@functools.cache
def _build_pair_tables(
    ep, g, t_local, topk, block, e_total, scale_rows, interpret, replicas=0
):
    n_pay = pair_payload_rows(t_local, topk) + 1

    def kernel(me_sm, out_hbm, rb_ref, mb_ref, run_ref, *rest):
        moved_ref = None
        if replicas:
            moved_ref, *rest = rest
        pos_o, mir_o, slab_o, pay_vm, slab_vm, sem = rest
        cp = pltpu.make_async_copy(out_hbm.at[:, pl.ds(0, n_pay), :], pay_vm, sem)
        cp.start()
        cp.wait()
        pos, mir, slab = pair_tables_values(
            me_sm[0], pay_vm[...], rb_ref[...], mb_ref[...], run_ref[...],
            None if moved_ref is None else moved_ref[...], ep=ep, g=g,
            t_local=t_local, topk=topk, block=block, e_total=e_total,
            scale_rows=scale_rows, replicas=replicas,
        )  # fmt: skip
        pos_o[...] = pos
        mir_o[...] = mir
        slab_vm[...] = slab
        out = pltpu.make_async_copy(slab_vm, slab_o, sem)
        out.start()
        out.wait()

    vmem = pl.BlockSpec(memory_space=pltpu.MemorySpace.VMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM)
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[hbm, vmem, vmem, vmem] + [vmem] * bool(replicas),
            out_specs=(vmem, vmem, hbm),
            scratch_shapes=(
                pltpu.VMEM((ep, n_pay, LANES), jnp.int32),
                pltpu.VMEM((scale_rows, LANES), jnp.float32),
                pltpu.SemaphoreType.DMA,
            ),
            grid=(),
        ),
        out_shape=(
            jax.ShapeDtypeStruct((n_pay - 1, LANES), jnp.int32),
            jax.ShapeDtypeStruct((n_pay - 1, LANES), jnp.int32),
            jax.ShapeDtypeStruct((scale_rows, LANES), jnp.float32),
        ),
        interpret=interpret,
        name=f"moe_push_pair_tables_ep{ep}_t{t_local}_k{topk}"
        + (f"_rep{replicas}" if replicas else ""),
    )


def build_pair_tables(
    exchange_out, recv_base, mirror_base, run_base, me, *, ep, t_local, topk,
    block, e_total, scale_rows, replicas=0, moved=None, interpret=False,
):  # fmt: skip
    """routing_pairs_from_tables' arrival rows and mirror positions for this
    shard's pairs, and the activation scale slab its routed pairs fill, in one
    kernel straight from the exchanged payload (`exchange_out`, the exchange
    kernel's [ep, rows, 128] output or its first pair_payload_rows + 1 rows:
    the pairs, then the row-scale bits). `recv_base`/`mirror_base` [e_total]
    and `run_base` [ep, g] are the table kernel's plan tables. Same integers as
    host.routing_pairs_from_tables and the scale slab's drop-mode scatter
    (every routed pair has a slab row of its own). With `replicas` the
    payload carries primary slots and `moved` [1, 128] is the exchange
    kernel's copy choice (`_moved_flags`), the plan tables its per-primary
    bases. Returns (pos [t_local, topk], mirror_pos, scale slab f32
    [scale_rows, 128])."""
    g = e_total // ep
    pad = (-e_total) % LANES
    replicas = _replicas(replicas, ep, g)
    if bool(replicas) != (moved is not None):
        raise ValueError("replicas and the moved flags come together")
    call = _build_pair_tables(
        ep, g, t_local, topk, block, e_total, scale_rows, interpret, replicas
    )
    slot_args = () if moved is None else (moved.astype(jnp.int32).reshape(1, LANES),)
    # No with_memory_space_constraint on the payload or the slab (unlike the
    # decode combine): pinning them made the kernel wait on the payload's HBM
    # read (layer bench: 3.3 vs 1.95 us).
    pos, mir, slab = call(
        jnp.asarray(me, jnp.int32).reshape(1),
        exchange_out,
        jnp.pad(recv_base.astype(jnp.int32), (0, pad)).reshape(1, -1),
        jnp.pad(mirror_base.astype(jnp.int32), (0, pad)).reshape(1, -1),
        jnp.pad(run_base.astype(jnp.int32), ((0, 0), (0, LANES - g))),
        *slot_args,
    )
    n = t_local * topk
    return (
        pos.reshape(-1)[:n].reshape(t_local, topk),
        mir.reshape(-1)[:n].reshape(t_local, topk),
        slab,
    )


# Largest step build_local_ranks / build_pair_rows take: their words pack
# a pair's sorted row or rank in 16 bits (below 2**15, so the sign is clear),
# and they unroll one loop body per 1024 pairs.
WIDE_PAIRS_MAX = 1 << 14


def wide_pair_tables_apply(t_local, topk, block):
    """Whether build_local_ranks / build_pair_rows serve this step: more
    than a payload row of routed pairs, at most WIDE_PAIRS_MAX, in whole-lane
    routing blocks and whole [8, 128] tiles of pairs (so never a step
    build_pair_tables takes: at most PAIR_TABLES_MAX_PAIRS < 8 * 128)."""
    n = t_local * topk
    return (
        LANES < n <= WIDE_PAIRS_MAX
        and block in (LANES, 2 * LANES)
        and n % (8 * LANES) == 0
    )


def _align(v, m):
    return -(-v // m) * m


def _lookup_rows(table, idx):
    """table[r, idx[r, l]] per element of an int32 [8, 128] tile, for [8, k]
    tables (k a multiple of 128) and 0 <= idx: in-register lane gathers,
    one per 128 entries; an index past the table reads 0."""
    out = jnp.zeros(idx.shape, table.dtype)
    for t in range(table.shape[1] // LANES):
        got = jnp.take_along_axis(
            table[:, t * LANES : (t + 1) * LANES],
            idx & (LANES - 1),
            axis=1,
            mode="promise_in_bounds",
        )
        out = jnp.where((idx >> 7) == t, got, out)
    return out


def _lookup(table, idx):
    """_lookup_rows with one [1, k] table for every row."""
    return _lookup_rows(jnp.broadcast_to(table, (idx.shape[0], table.shape[1])), idx)


@functools.cache
def _build_local_ranks(n, e_total, topk, block, interpret):
    i32, bf16, f32 = jnp.int32, jnp.bfloat16, jnp.float32
    nc = n // LANES  # 128-pair chunks, 8 to a tile
    ncp = _align(nc, LANES)
    kp = _align(e_total + 1, LANES)  # expert bins, nowhere (e_total) included
    cpb = block // LANES
    t_local = n // topk

    def kernel(pairs_ref, counts_o, seg_o, rowmap_o, words_o, hist_vm, carry_vm):
        sub = lax.broadcasted_iota(i32, (8, LANES), 0)
        lane = lax.broadcasted_iota(i32, (8, LANES), 1)

        def experts(i):
            rows = pl.ds(pl.multiple_of(8 * i, 8), 8)
            return rows, jnp.minimum(pairs_ref[rows, :], e_total)

        # Pass 1: a tile's 8 chunk histograms in one matmul over its pairs:
        # [(high bits h, chunk j), (chunk j', pair)] one-hot (j == j') times
        # the low 7 bits' one-hot [128, (chunk j', pair)] transposed counts
        # bin 128 * h + l of chunk j in row 8 * h + j, lane l.
        n_high = kp // LANES
        hj = lax.broadcasted_iota(i32, (8 * n_high, LANES), 0)
        sub_sq = lax.broadcasted_iota(i32, (LANES, LANES), 0)

        def count(i, carry):
            rows, e = experts(i)
            high = jnp.concatenate(
                [
                    ((hj & 7) == j) & ((hj >> 3) == (e[j : j + 1] >> 7))
                    for j in range(8)
                ],
                1,
            ).astype(bf16)
            low = jnp.concatenate(
                [sub_sq == (e[j : j + 1] & (LANES - 1)) for j in range(8)], 1
            ).astype(bf16)
            h = lax.dot_general(
                high, low, (((1,), (1,)), ((), ())), preferred_element_type=f32
            )
            hist_vm[rows, :] = jnp.concatenate(
                [h[8 * t : 8 * (t + 1)] for t in range(n_high)], 1
            )
            return carry

        hist_vm[...] = jnp.zeros((ncp, kp), f32)
        lax.fori_loop(0, nc // 8, count, 0, unroll=True)
        # Each expert's pairs in earlier chunks: a strictly-lower-triangular
        # matmul over counts <= 128 (exact in bf16), sums <= n exact in f32.
        r = lax.broadcasted_iota(i32, (ncp, ncp), 0)
        before = (lax.broadcasted_iota(i32, (ncp, ncp), 1) < r).astype(bf16)
        hist = hist_vm[...]
        carry_vm[...] = jnp.dot(
            before, hist.astype(bf16), preferred_element_type=f32
        ).astype(i32)
        total = jnp.sum(hist, 0, keepdims=True).astype(i32)  # [1, kp]
        # Segment starts; nowhere's run follows every routed pair.
        seg, start = [], jnp.zeros((1, 1), i32)
        for t in range(kp // LANES):
            cnt = total[:, t * LANES : (t + 1) * LANES]
            seg.append(_lane_excl_cumsum(cnt) + start)
            start = start + jnp.sum(cnt, 1, keepdims=True)
            w = min(LANES, e_total - t * LANES)
            if w > 0:
                counts_o[pl.ds(t * LANES, w)] = cnt[0, :w]
                seg_o[pl.ds(t * LANES, w)] = seg[-1][0, :w]
        seg = jnp.concatenate(seg, 1)

        # Pass 2: a pair's rank is its chunk's carry for its expert (a lane
        # gather per sublane) plus the same-expert pairs before it in the
        # chunk (a pairwise compare).
        earlier = lax.broadcasted_iota(i32, (LANES, LANES), 0) < lax.broadcasted_iota(
            i32, (LANES, LANES), 1
        )

        def place(i, carry):
            rows, e = experts(i)
            carry_rows = carry_vm[rows, :]
            e_t = _transpose(e)  # [pair, chunk]
            w = jnp.zeros((8, LANES), i32)
            for j in range(8):
                other = jnp.broadcast_to(e_t[:, j : j + 1], (LANES, LANES))
                same = other == jnp.broadcast_to(e[j : j + 1], (LANES, LANES))
                w_j = jnp.sum((same & earlier).astype(i32), 0, keepdims=True)
                w = jnp.where(sub == j, w_j, w)
            rank = _lookup_rows(carry_rows, e) + w
            # A pair routed nowhere keeps the plan's rank within its routing
            # block: less the nowhere pairs before the block.
            at_nowhere = _lookup_rows(carry_rows, jnp.full(e.shape, e_total, i32))
            blk0 = jnp.take_along_axis(
                at_nowhere, sub - sub % cpb, axis=0, mode="promise_in_bounds"
            )
            nowhere = e == e_total
            # p // topk in f32: |error| < n * 2**-23, far inside the 0.5 / topk
            # margin to the next integer.
            p = ((8 * i + sub) * LANES + lane).astype(f32) + 0.5
            src = jnp.where(nowhere, t_local - 1, (p * (1.0 / topk)).astype(i32))
            rowmap_o[rows, :] = (_lookup(seg, e) + rank) | (src << 16)
            words_o[rows, :] = e | (jnp.where(nowhere, rank - blk0, rank) << 16)
            return carry

        lax.fori_loop(0, nc // 8, place, 0, unroll=True)

    vmem = pl.BlockSpec(memory_space=pltpu.MemorySpace.VMEM)
    return pl.pallas_call(
        kernel,
        in_specs=[vmem],
        out_specs=(vmem,) * 4,
        out_shape=(
            jax.ShapeDtypeStruct((e_total,), i32),
            jax.ShapeDtypeStruct((e_total,), i32),
            jax.ShapeDtypeStruct((nc, LANES), i32),
            jax.ShapeDtypeStruct((nc, LANES), i32),
        ),
        scratch_shapes=(
            pltpu.VMEM((ncp, kp), f32),
            pltpu.VMEM((ncp, kp), i32),
        ),
        interpret=interpret,
        name=f"moe_push_local_ranks_n{n}_e{e_total}",
    )


def build_local_ranks(local_pairs, *, e_total, topk, block, interpret=False):
    """This shard's routed pairs ranked in one kernel, for a step
    wide_pair_tables_apply admits. `local_pairs` [t_local * topk] are expert
    ids in [0, e_total], e_total routing nowhere. Returns (counts [e_total],
    seg_start [e_total] (host.local_sort_tokens'), row_map [n], words [n]):
    row_map[p] = the expert-sorted row of pair p | its source token << 16,
    the token host.local_sort_tokens puts on that row (the exchange kernel's
    `scatter_rows` map), and words[p] = its expert | its rank << 16, the
    payload word build_pair_rows reads: the rank among this shard's earlier
    pairs on its expert or, routed nowhere, within its routing block."""
    n = local_pairs.shape[0]
    counts, seg, row_map, words = _build_local_ranks(
        n, e_total, topk, block, interpret
    )(local_pairs.astype(jnp.int32).reshape(n // LANES, LANES))
    return counts, seg, row_map.reshape(n), words.reshape(n)


@functools.cache
def _build_pair_rows(ep, g, n, e_total, off_shard, shard_stride, interpret, replicas=0):
    i32 = jnp.int32
    nc = n // LANES
    tiles = nc // 8
    hot0, rep0 = replica_layout(g, replicas) if replicas else (0, 0)

    def kernel(me_sm, *refs):
        if replicas:
            moved_sm, pay_vm, rb_ref, mb_ref, run_ref, pos_o, mir_o, slab_o = refs
        else:
            pay_vm, rb_ref, mb_ref, run_ref, pos_o, mir_o, slab_o = refs
        me = me_sm[0]
        rb, mb = rb_ref[...], mb_ref[...]

        def local(i, carry):
            rows = pl.ds(pl.multiple_of(8 * i, 8), 8)
            w = pay_vm[me, rows, :]
            e, r = w & 0xFFFF, w >> 16
            pos_o[rows, :] = r + _lookup(rb, e)
            mir_o[rows, :] = r + _lookup(mb, e)
            return carry

        lax.fori_loop(0, tiles, local, 0, unroll=True)

        # A pair on one of this shard's experts lands on its (source, expert)
        # run's slab row plus its rank among the source's pairs on that expert.
        # Under the copy choice a moved hot slot's pairs compute on its copy:
        # this shard's own moved hot slots are not its, and the hot slot whose
        # copy it holds (rank me - 1 - k's hot slot k) lands on its copy slot
        # k (rb and mb are per payload slot already).
        first = me * g
        off = off_shard - me * shard_stride
        moves = []
        for k in range(replicas):
            d_in = me + (ep - 1 - k)
            d_in = jnp.where(d_in >= ep, d_in - ep, d_in)
            moves.append(
                (moved_sm[me * replicas + k] != 0, moved_sm[d_in * replicas + k] != 0,
                 d_in * g + hot0 + k)
            )  # fmt: skip
        run = jnp.concatenate([run_ref[...], jnp.zeros((ep, LANES - g), i32)], 1)
        for s in range(ep):

            def slab(i, carry, s=s):
                w = pay_vm[s, pl.ds(pl.multiple_of(8 * i, 8), 8), :]
                e = w & 0xFFFF
                loc = e - first
                mine = (loc >= 0) & (loc < g)
                for k, (out_k, in_k, slot_in) in enumerate(moves):
                    mine = mine & ~(out_k & (loc == hot0 + k))
                    came = in_k & (e == slot_in)
                    loc = jnp.where(came, rep0 + k, loc)
                    mine = mine | came
                got = _lookup(run[s : s + 1], jnp.where(mine, loc, 0)) + (w >> 16)
                at = pl.ds(pl.multiple_of(s * nc + 8 * i, 8), 8)
                slab_o[at, :] = jnp.where(mine, got, off)
                return carry

            lax.fori_loop(0, tiles, slab, 0, unroll=True)

    vmem = pl.BlockSpec(memory_space=pltpu.MemorySpace.VMEM)
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1 + bool(replicas),
            in_specs=[vmem] * 4,
            out_specs=(vmem, vmem, vmem),
            grid=(),
        ),
        out_shape=(
            jax.ShapeDtypeStruct((nc, LANES), i32),
            jax.ShapeDtypeStruct((nc, LANES), i32),
            jax.ShapeDtypeStruct((ep * nc, LANES), i32),
        ),
        interpret=interpret,
        name=f"moe_push_pair_rows_ep{ep}_n{n}"
        + (f"_rep{replicas}" if replicas else ""),
    )


def build_pair_rows(
    exchange_out, recv_base, mirror_base, run_base, me, *, ep, t_local, topk,
    e_total, shard_stride, interpret=False, replicas=0, moved=None,
):  # fmt: skip
    """host.routing_pairs_from_tables' (pos, mirror_pos, slab_row) for a step
    wide_pair_tables_apply admits, in one kernel: from the exchanged payload
    (`exchange_out`, the exchange kernel's raw [ep, rows, 128] output, every
    source's build_local_ranks words in its leading rows) and the table
    kernel's plan tables (`recv_base`/`mirror_base` [e_total], `run_base`
    [ep, g]). Same integers. With `replicas` and the copy choice's `moved`
    flags ([1, 128], `_moved_flags`), the slab rows follow the pairs of moved
    hot slots onto their copies, as `chosen_slots` places them; the bases are
    per payload slot already (`_pull_moved`)."""
    g = e_total // ep
    n = t_local * topk
    ke = _align(e_total, LANES)
    replicas = _replicas(replicas, ep, g) if moved is not None else 0
    call = _build_pair_rows(
        ep, g, n, e_total, off_shard_slab_row(shard_stride, ep), shard_stride,
        interpret, replicas,
    )  # fmt: skip
    pad = ((0, ke - e_total),)
    flags = (moved.reshape(-1)[: ep * replicas].astype(jnp.int32),) if replicas else ()
    pos, mir, slab_row = call(
        jnp.asarray(me, jnp.int32).reshape(1),
        *flags,
        exchange_out,
        jnp.pad(recv_base.astype(jnp.int32), pad).reshape(1, ke),
        jnp.pad(mirror_base.astype(jnp.int32), pad).reshape(1, ke),
        run_base.astype(jnp.int32),
    )
    return pos.reshape(t_local, topk), mir.reshape(t_local, topk), slab_row.reshape(-1)
