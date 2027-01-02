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
"""Fused MoE decode kernel: routed experts, shared expert and all-reduce in one call.

Under MoE tensor parallelism every rank holds all experts with the
intermediate dimension sharded, so each expert's local slice is small (for
Qwen3.5-397B at TP8: i = 128, 1.5 MiB of FP8 per expert) and rows per expert
at decode are ~1-3. The GMM path pays a fixed cost per active expert in each
of its two kernels plus a permute/sort/combine around them.

This kernel visits each active expert once. Its w13/w2 slices stream from HBM
through a ring of VMEM slots while the previous expert computes on ALL tokens
in their original order; the route weight zeroes rows the expert does not
own. The first matmul of expert j+1 is issued in step j, ahead
of expert j's elementwise chain and second matmul, so the MXU stays busy while
the VPU quantizes. Nothing is permuted and no intermediate goes to HBM.
Experts too large for three whole-expert slots (GLM-5.2 at EP16: 37.7 MB of
FP8 each) stream instead in blocks of the intermediate dimension, each block a
ring unit (blocked mode, plan_weight_ring).

The same call also runs the layer's shared expert slice and the TP
all-reduce, so one kernel replaces the whole MoE block after the router
(served by layers/adapter/fused_moe_decode.py). With expert parallelism and
TP attention a rank holds whole experts instead of slices and the call is the
same, restricted to the rank's expert range.

Numerics: hidden states are quantized to FP8 once per call with one scale per
row per 512 columns, as gmm_v2 quantizes them with the kernel off; the
activated intermediate likewise per row per 512 columns of the expert (per row
per block in blocked mode). Both matmuls are FP8 x FP8; each 512-column block's
partial is scaled and summed in FP32, into an FP32 VMEM accumulator.
Router top-k stays with the caller.

Derived from moe_dense_expert.py, which admits 128-aligned intermediate widths
at least the hardware MXU column width, including TP slices, when native FP8
support and the remaining admission requirements hold.
"""

import functools
import math

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Output columns per second-matmul step. Each step computes an f32 block of
# [tokens, _N_CHUNK] and adds it into the accumulator, so this bounds the live
# f32 result. It is a compile-time constant: keep it a multiple of 128 (the
# lane width) that divides the hidden size. Smaller lowers register and VMEM
# pressure at large token counts and issues more, shorter matmuls.
_N_CHUNK = 512
# Upper bound on the weight ring depth. The depth one call uses is picked by
# _weight_ring_depth: the most slots, at most this and at least 3, whose expert
# weights fit in half of VMEM. One slot holds the expert whose first matmul is
# in flight, so depth - 2 weight transfers run ahead of compute. For
# Qwen3.5-397B at 8 ranks this bound sets the depth with TP experts (6 slots of
# 1.5 MiB); with EP experts (12 MiB per slot) VMEM caps it at 3. A deeper ring
# hides more DMA latency when experts are small, but the VMEM it takes lowers
# the token cap vmem_bytes allows.
_NUM_BUFFERS = 6
# Columns per FP8 activation scale: each row of the hidden states (and of the
# activated intermediate) gets one scale per block of this many columns, the
# block gmm_v2 uses on the GMM path, so one outlier channel coarsens only its
# own block. Each block's partial product is scaled before it is summed.
_Q_BLOCK = 512
# Compact mode: from this many padded tokens on, each expert runs on its routed
# rows only, gathered into tiles of _COMPACT_ROWS rows (one tile per expert
# unless more rows route to it), instead of on every row with zero route
# weights. At 256 rows an expert sees ~7 routed rows under top-8 of 288, so
# the dense loop's MXU rows and VPU epilogue are ~97% padding. At 64 rows the
# dense loop already streams weights as fast as the compact one would (each
# unit's epilogue on 64 rows hides under its weight transfer), so the gather
# and write-back would only add work; 128 is the first padded size where the
# dense epilogue stops hiding (one GLM-5.3-Flash rank: 334 -> 327 us).
_COMPACT_MIN_TOKENS = 128
_COMPACT_ROWS = 32
# Padded tokens from which the TP all-reduce runs chip-paired (see _kernel's
# chip_paired): GLM-5.3-Flash's EP8 call on a 2x2x1 slice (8-device chained
# clock, the all-reduce alone) took 58.7 -> 44.9 us at 256 rows and 26.0 ->
# 20.5 us at 128, where the two hops are bound by the bytes that cross
# between chips.
_PAIRED_AR_MIN_TOKENS = 128


# The expert loop, plus the layer's shared expert (its TP slice, gated by
# sigmoid(x . w_g) or ungated) and the TP all-reduce, in one call per rank under
# shard_map. The all-reduce is latency bound at decode sizes, so it runs once
# at the end, as a direct all-to-all with a local sum (reduce-scatter
# semantics, see all_to_all_sum) followed by an all-gather; the barrier it
# needs is signalled at entry and waited only before the all-to-all, so the
# expert loop hides it. bf16 on the wire, FP32 sum of the slots.


class _Either:
    """One of several same-shaped DMAs, picked at run time: `conds` select
    exactly one (None: a single copy, always). A wait reads only the
    destination and semaphore the copies share, so it waits on the first."""

    def __init__(self, copies, conds):
        self.copies, self.conds = copies, conds

    def start(self):
        if self.conds[0] is None:
            self.copies[0].start()
            return
        for copy, cond in zip(self.copies, self.conds):
            pl.when(cond)(copy.start)

    def wait(self):
        self.copies[0].wait()


def _either(copy_lists, conds):
    return [
        _Either([copies[k] for copies in copy_lists], conds)
        for k in range(len(copy_lists[0]))
    ]


def replica_source_block(holder, j, n_ranks):
    """Expert block whose local expert j the rank holding block `holder` keeps
    in its replica slot j. With replicas, local expert j < R of block b is also
    held by block (b + 1 + j % (n - 1)) % n, so each rank's R replicas come
    from up to n - 1 different ranks."""
    return (holder + n_ranks - 1 - j % (n_ranks - 1)) % n_ranks


def replica_holder_block(block, j, n_ranks):
    """The block that also holds local expert j of `block` (j < R)."""
    return (block + 1 + j % (n_ranks - 1)) % n_ranks


# Greedy passes of the replica assignment (_assign_replicas). On uniform top-8
# routing of 32 tokens over 8 x 36 experts with 9 replicas per rank, the
# busiest rank's excess over the mean falls from 4.2 touched experts to 0.93
# after one pass, 0.70 after two and 0.67 after three (Monte Carlo, 1000 steps).
_REPLICA_PASSES = 2


def _balance_replicas(touched, loads, *, n, r):
    """The replica moves of one step: flags[b][j] = 1 where block b's
    replicated expert j runs on its replica holder instead of block b.
    touched[b][j] (bool scalars): a token routes to local expert j < r of
    block b; loads[b] (int32 scalars): touched experts per block, all at their
    own block. A replicated expert moves to (or back from) its other holder
    when that leaves the two holders' loads closer: each move lowers the
    larger load.

    The passes are unrolled into straight-line scalar code: every visit's
    expert and holders are static, so the loads stay in scalar registers and
    a move is a select, with no loop, division or branch per visit (this runs
    before any routed weight transfer is issued). Its code grows with
    _REPLICA_PASSES * n * r."""
    loads = list(loads)
    flags = [[jnp.int32(0)] * r for _ in range(n)]
    for _ in range(_REPLICA_PASSES):
        for b in range(n):
            for j in range(r):
                other = replica_holder_block(b, j, n)
                away = flags[b][j] != 0
                src = jnp.where(away, loads[other], loads[b])
                dst = jnp.where(away, loads[b], loads[other])
                move = touched[b][j] & (dst + 1 < src)
                # +1 to block b when the expert comes back, -1 when it leaves.
                delta = jnp.where(move, jnp.where(away, 1, -1), 0).astype(jnp.int32)
                loads[b] = loads[b] + delta
                loads[other] = loads[other] - delta
                flags[b][j] = jnp.where(move, 1 - flags[b][j], flags[b][j])
    return flags


# Greedy passes of the block-granular replica assignment
# (_balance_replica_blocks). On sigma-1.2 log-normal top-8 routing over 8 x 36
# experts with 18 replicas per rank, in 8 blocks per expert, the busiest rank
# streams 0.07-0.21 experts fewer after three passes than a balance that moves
# half experts, from 1 to 64 tokens (0.03-0.15 fewer after two).
_BLOCK_PASSES = 3
# Padded tokens up to which the routed kernel's dense loop reorders its work
# (block-granular balance, a lead expert streamed before the balance); from
# _COMPACT_MIN_TOKENS the compact loop keeps whole experts in slot order, and
# a dense loop forced there keeps its numerics.
_DENSE_REORDER_MAX_TOKENS = 64


def _balance_replica_blocks(touched, loads, caps, *, n, r, nblk):
    """_balance_replicas in intermediate blocks: moved[b][j] of the nblk
    blocks of block b's replicated expert j run on its holder, its last ones
    (the owner keeps blocks 0 .. nblk - moved[b][j] - 1), at most caps[b][j].
    Each visit moves the blocks (either way) that bring the two holders'
    loads, in blocks, closest together: half their difference, rounded down,
    within what the expert holds. touched and loads as _balance_replicas'."""
    loads = [nblk * load for load in loads]
    moved = [[0] * r for _ in range(n)]
    for _ in range(_BLOCK_PASSES):
        for b in range(n):
            for j in range(r):
                other = replica_holder_block(b, j, n)
                # Floored, not truncated: a difference of -1 may move a block
                # back, which leaves the pair as even and costs fewer scalar
                # ops per visit than rounding toward 0.
                want = lax.shift_right_arithmetic(loads[b] - loads[other], 1)
                delta = jnp.minimum(
                    jnp.maximum(want, -moved[b][j]), caps[b][j] - moved[b][j]
                )
                delta = jnp.where(touched[b][j], delta, 0).astype(jnp.int32)
                loads[b] = loads[b] - delta
                loads[other] = loads[other] + delta
                moved[b][j] = moved[b][j] + delta
    return moved


def _assign_replicas(touched_ref, rank_ref, load_ref, active_ref, moved, *, e, r, n):
    """Which of this rank's e + r expert slots compute this step, into
    active_ref. Every rank runs the same scalar code on the same inputs, so
    all agree on one holder per touched expert; this needs the routing to be
    bitwise identical on every rank (TP attention gives each rank the same
    tokens), or an expert could run on both holders or on neither.

    touched_ref [n e] int32: 1 where a token routes to global expert g.
    load_ref [n] int32: touched experts per block, all at their own block.
    moved [n r] (scratch): _balance_replicas' flags."""
    me = rank_ref[1]
    flags = _balance_replicas(
        [[touched_ref[b * e + j] != 0 for j in range(r)] for b in range(n)],
        [load_ref[b] for b in range(n)],
        n=n,
        r=r,
    )
    for b in range(n):
        for j in range(r):
            moved[b * r + j] = flags[b][j]
    for s in range(e):
        own = touched_ref[me * e + s]
        if s < r:
            own = jnp.where(moved[me * r + s] != 0, 0, own)
        active_ref[s] = own
    for j in range(r):
        b = replica_source_block(me, j, n)
        active_ref[e + j] = jnp.where(moved[b * r + j] != 0, touched_ref[b * e + j], 0)


def _replica_kernel(
    touched_ref,
    rank_ref,
    load_ref,
    x_ref,
    coeff_ref,
    shared_gate_ref,
    w1_hbm,
    w2_hbm,
    w1_scale_hbm,
    w2_scale_hbm,
    rw1_hbm,
    rw2_hbm,
    rw1_scale_hbm,
    rw2_scale_hbm,
    shared_w1_hbm,
    shared_w1_scale_hbm,
    shared_w2_hbm,
    shared_w2_scale_hbm,
    out_ref,
    *scratch,
    replicas,
    local_experts,
    **kwargs,
):
    """_kernel over a rank's own experts plus `replicas` replica slots: each
    touched replicated expert runs on one of its two holders, picked per step
    to balance the experts each rank streams (_assign_replicas).

    Scalar prefetch: touched_ref [n E] int32, rank_ref [2] int32 (mesh index,
    expert block), load_ref [n] int32. Inputs as _kernel's, with the replica
    slots' weights rw1/rw2/rw1_scale/rw2_scale [R, ...] after the experts'.
    Scratch: _kernel's, then active [E + R] and moved [n R] (SMEM)."""
    *body_scratch, active_ref, moved = scratch
    _kernel(
        active_ref,
        rank_ref,
        x_ref,
        coeff_ref,
        shared_gate_ref,
        w1_hbm,
        w2_hbm,
        w1_scale_hbm,
        w2_scale_hbm,
        shared_w1_hbm,
        shared_w1_scale_hbm,
        shared_w2_hbm,
        shared_w2_scale_hbm,
        out_ref,
        *body_scratch,
        replica_hbm=(rw1_hbm, rw2_hbm, rw1_scale_hbm, rw2_scale_hbm),
        local_experts=local_experts,
        prologue=functools.partial(
            _assign_replicas,
            touched_ref,
            rank_ref,
            load_ref,
            active_ref,
            moved,
            e=local_experts,
            r=replicas,
            n=kwargs["n_ranks"],
        ),
        **kwargs,
    )


# Clamp floor of the router's top-k (kernels/router_topk.py): below any routing
# score and above the mask of a selected expert.
_ROUTE_NEG = -3.0e38


# Rows the in-kernel router takes: it picks the routes 128 tokens at a time.
ROUTED_MAX_ROWS = 256


def _top_k_routes(choice, scores, topk):
    """The routes of moe_routing.select_experts' noaux top-k: per token the
    topk experts with the largest `choice` (ties to the lowest id, a NaN or
    -inf choice clamped to _ROUTE_NEG, as kernels/router_topk.py picks), each
    with its `scores` entry as the route weight.

    choice, scores: [m, n] f32 (m <= 128). Picked with tokens on lanes and
    experts on sublanes, so each route's max is a reduction over sublanes,
    not a serial cross-lane one. Returns k ids [1, 128] int32 and k weights
    [1, 128] f32, token t in lane t."""
    f32 = jnp.float32
    m, n = choice.shape
    n_pad = -(-n // 128) * 128
    masked = jnp.finfo(f32).min

    def lanes(a, fill):  # [m, n] -> [n_pad, 128]
        if n_pad > n:
            a = jnp.concatenate([a, jnp.full((m, n_pad - n), fill, f32)], axis=1)
        if m < 128:
            a = jnp.concatenate([a, jnp.full((128 - m, n_pad), fill, f32)], axis=0)
        return a.T

    keys = lanes(jnp.where(choice > _ROUTE_NEG, choice, _ROUTE_NEG), masked)
    vals = lanes(scores, 0.0)
    row = lax.broadcasted_iota(jnp.int32, keys.shape, 0)
    ids, weights = [], []
    for _ in range(topk):
        best = jnp.max(keys, axis=0, keepdims=True)
        idx = jnp.min(jnp.where(keys == best, row, n - 1), axis=0, keepdims=True)
        hit = row == idx
        ids.append(idx)
        weights.append(jnp.sum(jnp.where(hit, vals, 0.0), axis=0, keepdims=True))
        keys = jnp.where(hit, masked, keys)
    return ids, weights


def _sublane_columns(rows, m):
    """k arrays [1, 128] (token t in lane t) -> k columns [m, 1] (token t in
    row t), through one transpose."""
    k = len(rows)
    pad = -(-k // 8) * 8 - k
    stacked = jnp.concatenate(rows + [jnp.zeros((pad, 128), rows[0].dtype)] * bool(pad))
    cols = stacked.T[:m]
    return [cols[:, r : r + 1] for r in range(k)]


def _scalar_bits(flags, lane, lo, count):
    """flags [1, L] f32 of 0/1 -> one int32 scalar whose bit j is flags[lo + j],
    j < count <= 16 (a vector reduces to a scalar; an element cannot be read
    as one)."""
    inside = (lane >= lo) & (lane < lo + count)
    bit = jnp.left_shift(jnp.int32(1), jnp.where(inside, lane - lo, 0)).astype(
        jnp.float32
    )
    return jnp.sum(jnp.where(inside, flags * bit, 0.0)).astype(jnp.int32)


def _routed_kernel(
    rank_hbm,
    x_ref,
    choice_hbm,
    scores_hbm,
    *refs,
    m,
    experts,
    n_ranks,
    topk,
    tokens,
    renormalize,
    route_scale,
    routed_scale,
    replicas=0,
    local_experts=None,
    blocks=False,
    early=False,
    **kwargs,
):
    """_kernel (or _replica_kernel's balanced slots) behind an in-kernel
    router: the call takes the router's scores and correction bias as they
    are, and picks, weighs and balances the routes itself, in place of the
    XLA top-k, weight gather, renormalization and the scalar-prefetch and
    route-weight operands built from them.

    Inputs: rank [2] int32 (mesh index, expert block), in HBM; x [m, h] bf16,
    in VMEM; choice [m, n E] f32 (the routing choice, scores plus the noaux
    correction bias) and scores [m, n E] f32 (the scoring function's output
    over all n E global experts), in HBM. The HBM ones are copied in by this
    kernel at entry. Then _kernel's weights (with replicas, the replica slots'
    after the experts'), output and scratch, the replica scratch (active
    [E + R], moved [n R]; active [E] alone without replicas), then coeff [m,
    slots padded to 128], shared gate [m, 128] (an ungated shared expert:
    ones), choice, scores, rank and their DMA semaphores [3]; at m =
    _ONE_HOP_M rows, then the one-hop all-reduce's pack [m, w] and receive
    [n, m, w] buffers (_kernel's one_hop; w = h _ONE_HOP_ROWS[-1] / m), for
    steps whose live rows (rows with a route) are few.

    Each route weight is moe_routing.select_experts' (the score at the pick,
    renormalized over the token's routes when asked, times route_scale)
    rounded to bf16 as the GMM path hands it over, then times routed_scale,
    as fused_moe_decode folds it. Rows from `tokens` on (padding) route
    nowhere."""
    n_hbm = 12 if replicas else 8
    w_hbm, out_ref, scratch = refs[:n_hbm], refs[n_hbm], refs[n_hbm + 1 :]
    one_hop = None
    if m == _ONE_HOP_M:
        *scratch, pack, recv1 = scratch
        one_hop = (pack, recv1, lambda: routes["live"])
    if replicas:
        *body, active_ref, moved = scratch[:-6]
    else:
        *body, active_ref = scratch[:-6]
    coeff_ref, gate_ref, choice_ref, scores_ref, rank_ref, io_sem = scratch[-6:]
    copies = [
        pltpu.make_async_copy(src, dst, io_sem.at[k])
        for k, (src, dst) in enumerate(
            [
                (rank_hbm, rank_ref),
                (choice_hbm, choice_ref),
                (scores_hbm, scores_ref),
            ]
        )
    ]
    for copy in copies:
        copy.start()
    f32, i32 = jnp.float32, jnp.int32
    e_local = experts - replicas
    n_global = scores_ref.shape[1]

    # The routes (and live rows), kept for the replica balance and the
    # all-reduce after them, which _kernel traces inline (under no pl.when or
    # loop), so the values are in scope there.
    routes = {}

    def route():
        """Waits for the routing inputs, picks the routes (into `routes`) and
        fills coeff_ref; returns the slot flags [1, lanes] (1.0 where a token
        routes)."""
        for copy in copies[:3]:
            copy.wait()
        # Up to 128 tokens on the lanes at a time: one pass per 128 rows.
        id_blocks, w_blocks = [], []
        for r0 in range(0, m, 128):
            rows = min(128, m - r0)
            ids, weights = _top_k_routes(
                choice_ref[pl.ds(r0, rows), :], scores_ref[pl.ds(r0, rows), :], topk
            )
            if renormalize:
                total = weights[0]
                for w in weights[1:]:
                    total = total + w
                total = jnp.maximum(total, 1e-20)
                weights = [w / total for w in weights]
            if route_scale != 1.0:
                weights = [w * f32(route_scale) for w in weights]
            valid = lax.broadcasted_iota(i32, (1, 128), 1) < tokens - r0
            weights = [
                jnp.where(valid, w.astype(x_ref.dtype).astype(f32), 0.0)
                for w in weights
            ]
            if routed_scale != 1.0:
                weights = [w * f32(routed_scale) for w in weights]
            id_blocks.append(_sublane_columns([i.astype(f32) for i in ids], rows))
            w_blocks.append(_sublane_columns(weights, rows))
        id_cols = [
            jnp.concatenate([b[k] for b in id_blocks]).astype(i32) for k in range(topk)
        ]
        w_cols = [jnp.concatenate([b[k] for b in w_blocks]) for k in range(topk)]
        routes.update(id_cols=id_cols, w_cols=w_cols)
        if one_hop is not None:
            # Rows with a route: the live prefix (padding rows route nowhere).
            routed = functools.reduce(
                jnp.maximum, [jnp.where(w != 0, 1.0, 0.0) for w in w_cols]
            )
            row = lax.broadcasted_iota(i32, (m, 1), 0).astype(f32)
            routes["live"] = jnp.max(jnp.where(routed != 0, row + 1, 0.0)).astype(i32)

        block = rank_ref[1]
        lanes = lax.broadcasted_iota(i32, (1, coeff_ref.shape[1]), 1)
        # Global expert each slot (lane) computes: own experts, then replicas.
        target = jnp.where(lanes < e_local, block * e_local + lanes, -1)
        for j in range(replicas):
            source = replica_source_block(block, j, n_ranks)
            target = jnp.where(lanes == e_local + j, source * e_local + j, target)
        coeff = jnp.zeros((m, coeff_ref.shape[1]), f32)
        for e, w in zip(id_cols, w_cols):
            coeff = coeff + jnp.where(e == target, w, 0.0)
        coeff_ref[...] = coeff
        return jnp.max(jnp.where(coeff != 0, 1.0, 0.0), axis=0, keepdims=True)

    def first_slot():
        """The own slot whose first units stream before the replica balance,
        or -1: the lowest unreplicated slot (replicas .. e_local - 1) a token
        routes to, which never moves; with none, in block balance, the lowest
        replicated one, whose first units the balance keeps home (its caps).
        Either way the lowest of them in the compaction order."""
        routes["slot_flags"] = slot_flags = route()
        lanes = lax.broadcasted_iota(i32, slot_flags.shape, 1)
        touched = (lanes < e_local) & (slot_flags != 0)
        fixed = touched & (lanes >= replicas)
        # Replicated slots rank after every unreplicated one.
        none = 2 * e_local
        key = jnp.where(fixed, lanes, jnp.where(touched, lanes + e_local, none))
        if not blocks:
            key = jnp.where(fixed, key, none)
        first = jnp.min(key.astype(f32))
        first = jnp.where(first < e_local, first, first - e_local)
        return jnp.where(first < e_local, first, -1.0).astype(i32)

    def prologue():
        slot_flags = routes["slot_flags"] if early else route()
        block = rank_ref[1]
        lanes = lax.broadcasted_iota(i32, (1, coeff_ref.shape[1]), 1)
        own = [
            _scalar_bits(slot_flags, lanes, lo, min(16, experts - lo))
            for lo in range(0, experts, 16)
        ]

        def slot_bit(s):
            return lax.shift_right_logical(own[s // 16], i32(s % 16)) & 1

        if not replicas:
            for s in range(experts):
                active_ref[s] = slot_bit(s)
            return
        g = lax.broadcasted_iota(i32, (1, -(-n_global // 128) * 128), 1)
        touched = jnp.zeros((m, g.shape[1]), f32)
        for e, w in zip(routes["id_cols"], routes["w_cols"]):
            touched = jnp.maximum(touched, jnp.where((e == g) & (w != 0), 1.0, 0.0))
        touched = jnp.max(touched, axis=0, keepdims=True)
        loads, replicated = [], []
        for b in range(n_ranks):
            inside = (g >= b * e_local) & (g < (b + 1) * e_local)
            loads.append(jnp.sum(jnp.where(inside, touched, 0.0)).astype(i32))
            bits = [
                _scalar_bits(touched, g, b * e_local + lo, min(16, replicas - lo))
                for lo in range(0, replicas, 16)
            ]
            replicated.append(
                [
                    (lax.shift_right_logical(bits[j // 16], i32(j % 16)) & 1) != 0
                    for j in range(replicas)
                ]
            )
        if blocks:
            nblk = kwargs["i"] // kwargs["ib"]
            n_early = min(kwargs["nb"], nblk)
            caps = []
            for b in range(n_ranks):
                # Block b's first_slot when it is replicated (no unreplicated
                # expert of b is touched): its first n_early units are
                # streaming before this balance runs, so they stay home.
                inside = (g >= b * e_local) & (g < b * e_local + replicas)
                touched_replicated = jnp.sum(jnp.where(inside, touched, 0.0)).astype(
                    i32
                )
                seen = loads[b] > touched_replicated
                row = []
                for j in range(replicas):
                    lead = replicated[b][j] & jnp.logical_not(seen)
                    row.append(jnp.where(lead, nblk - n_early, nblk).astype(i32))
                    seen = seen | replicated[b][j]
                caps.append(row)
            moved_blocks = _balance_replica_blocks(
                replicated, loads, caps, n=n_ranks, r=replicas, nblk=nblk
            )
            for b in range(n_ranks):
                for j in range(replicas):
                    moved[b * replicas + j] = moved_blocks[b][j]
            # active_ref[s] = lo << 8 | hi: slot s streams blocks lo .. hi - 1.
            for s in range(e_local):
                hi = nblk * slot_bit(s)
                if s < replicas:
                    hi = jnp.where(hi != 0, nblk - moved[block * replicas + s], 0)
                active_ref[s] = hi
            for j in range(replicas):
                away = moved[replica_source_block(block, j, n_ranks) * replicas + j]
                active_ref[e_local + j] = jnp.where(
                    away > 0, lax.shift_left(nblk - away, 8) | nblk, 0
                )
            return
        flags = _balance_replicas(replicated, loads, n=n_ranks, r=replicas)
        for b in range(n_ranks):
            for j in range(replicas):
                moved[b * replicas + j] = flags[b][j]
        for s in range(e_local):
            bit = slot_bit(s)
            if s < replicas:
                bit = jnp.where(moved[block * replicas + s] != 0, 0, bit)
            active_ref[s] = bit
        for j in range(replicas):
            source = replica_source_block(block, j, n_ranks)
            active_ref[e_local + j] = jnp.where(
                moved[source * replicas + j] != 0, slot_bit(e_local + j), 0
            )

    def x_ready():
        gate_ref[...] = jnp.ones(gate_ref.shape, f32)

    _kernel(
        active_ref,
        rank_ref,
        x_ref,
        coeff_ref,
        gate_ref,
        *w_hbm[:4],
        *w_hbm[n_hbm - 4 :],
        out_ref,
        *body,
        m=m,
        experts=experts,
        n_ranks=n_ranks,
        replica_hbm=tuple(w_hbm[4:8]) if replicas else None,
        local_experts=local_experts,
        blocks=blocks,
        first_slot=first_slot if early else None,
        prologue=prologue,
        x_ready=x_ready,
        one_hop=one_hop,
        **kwargs,
    )


def _compact_routes(coeff_ref, tok_v, tok, sem, *, m):
    """Compact mode's route table (see _kernel's compact_scratch) from the
    route weights coeff_ref [m, 128]: tok_v[p, s] the p-th routed token of slot
    s (ascending), row m the per-slot counts. Starts its copy to SMEM, only
    the rows some slot fills; returns a function that waits for it."""
    f32, i32 = jnp.float32, jnp.int32
    routed = coeff_ref[...] != 0
    row = lax.broadcasted_iota(i32, (m, m), 0)
    col = lax.broadcasted_iota(i32, (m, m), 1)
    # Routed tokens before each token, per slot: 0/1 operands, exact in f32.
    before = jnp.dot(
        (col < row).astype(jnp.bfloat16),
        routed.astype(jnp.bfloat16),
        preferred_element_type=f32,
    )
    pos = jnp.where(routed, before, -1.0)
    counts = jnp.sum(routed.astype(f32), axis=0, keepdims=True)
    tok_v[pl.ds(m, 8), :] = jnp.broadcast_to(counts, (8, counts.shape[1])).astype(i32)
    token = lax.broadcasted_iota(i32, routed.shape, 0).astype(f32)
    most = jnp.max(counts).astype(i32)

    def fill(p, carry):
        hit = pos == p.astype(f32)
        tok_v[pl.ds(p, 1), :] = jnp.sum(
            jnp.where(hit, token, 0.0), axis=0, keepdims=True
        ).astype(i32)
        return carry

    lax.fori_loop(0, most, fill, 0)
    chunks = (most + 7) // 8

    def rows(r0):
        return pltpu.make_async_copy(tok_v.at[pl.ds(r0, 8)], tok.at[pl.ds(r0, 8)], sem)

    def start(j, carry):
        rows(pl.multiple_of(j * 8, 8)).start()
        return carry

    def wait(j, carry):
        rows(pl.multiple_of(j * 8, 8)).wait()
        return carry

    rows(m).start()
    lax.fori_loop(0, chunks, start, 0)

    def copied():
        rows(m).wait()
        lax.fori_loop(0, chunks, wait, 0)

    return copied


def _lane_block_adder(ref, r0, n_rows):
    """add(n, chunk) for accumulate into ref [h / 128, rows, 128]: chunk [n_rows,
    _N_CHUNK] holds output columns [n, n + _N_CHUNK) of rows r0 .. r0 + n_rows."""

    def add(n, chunk):
        for c in range(_N_CHUNK // 128):
            ref[n // 128 + c, pl.ds(r0, n_rows), :] += chunk[:, c * 128 : (c + 1) * 128]

    return add


def _run_compact(
    count,
    units,
    ids_ref,
    acc_ref,
    coeff_ref,
    xs_ref,
    w1_ring,
    w2_ring,
    w1_scale_ring,
    w2_scale_ring,
    buffers,
    transfers,
    first_matmul,
    accumulate,
    *,
    m,
    h,
    nb,
    nblk,
    rc,
    weight_dtype,
):
    """_kernel's routed loop in compact mode: the dense loop's ring, unit order
    and one-unit-ahead first matmul, on each expert's routed rows (tile 0 is
    the one carried ahead; further tiles of a unit run in place). An expert's
    rows are gathered before its first unit and written back after its last,
    so each accumulator row receives the same additions in the same order as
    in the dense loop. Tile rows past an expert's routed count hold an earlier
    expert's rows (or uninitialized VMEM): they are computed on row by row and
    never written back. buffers: (x3, xg, xg_s, cg, yg, tok) of
    compact_scratch."""
    x3, xg, xg_s, cg, yg, tok = buffers
    cols = lax.broadcasted_iota(jnp.int32, (rc, cg.shape[1]), 1)

    def each_row(k, copy_row):
        e = ids_ref[k]

        def row(r, carry):
            copy_row(r, tok[r, e])
            return carry

        lax.fori_loop(0, tok[m, e], row, 0)

    def gather_x(k):
        def copy_row(r, t):
            for c in range(h // 128):
                xg[c, pl.ds(r, 1), :] = x3[c, pl.ds(t, 1), :]
            for b in range(h // _Q_BLOCK):
                xg_s[b, pl.ds(r, 1), :] = xs_ref[b, pl.ds(t, 1), :]

        each_row(k, copy_row)

    def gather_acc(k):
        def copy_row(r, t):
            for c in range(h // 128):
                yg[c, pl.ds(r, 1), :] = acc_ref[c, pl.ds(t, 1), :]
            cg[pl.ds(r, 1), :] = coeff_ref[pl.ds(t, 1), :]

        each_row(k, copy_row)

    def scatter(k):
        def copy_row(r, t):
            for c in range(h // 128):
                acc_ref[c, pl.ds(t, 1), :] = yg[c, pl.ds(r, 1), :]

        each_row(k, copy_row)

    def first_row(j):
        return 0 if isinstance(j, int) else pl.multiple_of(j * rc, rc)

    def tile_matmul(j, slot):
        r0 = first_row(j)

        def lhs(k):
            blocks = [
                xg[k // 128 + c, pl.ds(r0, rc), :] for c in range(_Q_BLOCK // 128)
            ]
            return jnp.concatenate(blocks, axis=1).astype(weight_dtype)

        return first_matmul(w1_ring.at[slot], lhs, lambda b: xg_s[b, pl.ds(r0, rc), :])

    def tile_finish(step, j, acc1):
        slot = step % nb
        e = ids_ref[step // nblk]
        r0 = first_row(j)
        coeff = jnp.sum(
            jnp.where(cols == e, cg[pl.ds(r0, rc), :], 0.0), axis=1, keepdims=True
        )
        accumulate(
            acc1,
            coeff,
            w1_scale_ring[slot],
            w2_ring.at[slot],
            w2_scale_ring[slot],
            _lane_block_adder(yg, r0, rc),
        )

    def extra_tiles(step):
        def tile(j, carry):
            tile_finish(step, j, tile_matmul(j, step % nb))
            return carry

        lax.fori_loop(1, (tok[m, ids_ref[step // nblk]] + rc - 1) // rc, tile, 0)

    @pl.when(count > 0)
    def run():
        gather_x(0)
        gather_acc(0)
        for copy in transfers(jnp.int32(0)):
            copy.wait()

        def unit(step, acc1):
            # As the dense loop's expert_body; the next expert's hidden rows
            # are gathered once this expert's last tile matmul has read xg, its
            # accumulator rows once this expert's rows are written back.
            nxt = step + 1
            k = step // nblk
            last = step % nblk == nblk - 1
            extra_tiles(step)
            pl.when(last)(functools.partial(gather_x, k + 1))
            for copy in transfers(nxt):
                copy.wait()
            acc1_next = tile_matmul(0, nxt % nb)
            tile_finish(step, 0, acc1)

            @pl.when(last)
            def next_expert():
                scatter(k)
                gather_acc(k + 1)

            @pl.when(step + nb < units)
            def refill():
                for copy in transfers(step + nb):
                    copy.start()

            return acc1_next

        acc1 = lax.fori_loop(0, units - 1, unit, tile_matmul(0, 0))
        extra_tiles(units - 1)
        tile_finish(units - 1, 0, acc1)
        scatter(count - 1)


def _kernel(
    active_ref,
    rank_ref,
    x_ref,
    coeff_ref,
    shared_gate_ref,
    w1_hbm,
    w2_hbm,
    w1_scale_hbm,
    w2_scale_hbm,
    shared_w1_hbm,
    shared_w1_scale_hbm,
    shared_w2_hbm,
    shared_w2_scale_hbm,
    out_ref,
    w1_ring,
    w2_ring,
    w1_scale_ring,
    w2_scale_ring,
    shared_w1_vmem,
    shared_w1_scale_vmem,
    shared_w2_vmem,
    shared_w2_scale_vmem,
    xq_ref,
    xs_ref,
    acc_ref,
    acc_bf16,
    recv,
    red,
    ids_ref,
    sem_ref,
    shared_sem,
    a2a_send,
    a2a_recv,
    ag_send,
    ag_recv,
    pair_recv,
    *compact_scratch,
    m,
    h,
    i,
    experts,
    nb,
    n_ranks,
    weight_dtype,
    rows=None,
    ib=None,
    compact=None,
    swiglu_limit=None,
    replica_hbm=None,
    local_experts=None,
    blocks=False,
    first_slot=None,
    prologue=None,
    x_ready=None,
    one_hop=None,
):
    """One rank's MoE block. Shapes use m tokens (padded to 16), h hidden, i
    and i_s the routed and shared intermediate sizes of this rank's slice, E
    local experts, nb ring slots, n ranks and c = h // n.

    Scalar prefetch (SMEM):
      active_ref [E] int32: 1 where at least one token routes to local expert e.
      rank_ref [1] int32: this rank's mesh index.
    Inputs in VMEM:
      x_ref [m, h] bf16: hidden states.
      coeff_ref [m, E padded to 128] f32: route weight of token t for local
        expert e, 0 where t does not route to e.
      shared_gate_ref [m, 128] f32: sigmoid(x . w_g) per token, repeated over
        lanes; 1 for an ungated shared expert.
    Inputs in HBM (weights in `weight_dtype`, scales f32 per output channel):
      w1_hbm [E, h, 2 i] and w1_scale_hbm [E, 1, 1, 2 i]: gate and up projections.
      w2_hbm [E, i, h] and w2_scale_hbm [E, 1, 1, h]: down projection.
      shared_w1_hbm [h, 2 i_s], shared_w1_scale_hbm [1, 2 i_s],
      shared_w2_hbm [i_s, h], shared_w2_scale_hbm [1, h]: the shared expert.
    Output:
      out_ref [m, h] bf16: shared + routed output summed over the n ranks.
        With `rows` set (DP attention), [r_pad, h]: only this rank's `rows`
        token rows of that sum, r_pad = rows padded to the sublane tile.
    Scratch:
      w1_ring [nb, h, 2 i], w2_ring [nb, i, h], w1_scale_ring [nb, 1, 2 i],
        w2_scale_ring [nb, 1, h]: weight ring, one expert per slot. In
        blocked mode one unit per slot, with ib in place of i.
      shared_w1_vmem, shared_w1_scale_vmem, shared_w2_vmem,
        shared_w2_scale_vmem: the shared expert, loaded once.
      xq_ref [m, h] weight_dtype: hidden states quantized per row per
        _Q_BLOCK columns.
      xs_ref [h / _Q_BLOCK, m, 128] f32: their scales, one [m, 128] plane per
        column block, repeated over lanes.
      acc_ref [m, h] f32: this rank's partial sum ([h / 128, m, 128] in
        compact mode, see compact below).
      acc_bf16 [n, m, c] bf16: the same, as the all-reduce source, index d
        holding rank d's column chunk (with `rows` set, see below).
      recv [n, m, c] bf16: all-to-all receive slots, one per sending rank.
      red [m, c] bf16: this rank's reduced column chunk.
      With `rows` set, acc_bf16 and recv are [n, r_pad, h] (index d holds
      peer d's tokens, the send slice for peer d) and red is unused.
      ids_ref [E] int32 (SMEM): active expert ids, compacted.
      sem_ref DMA [nb, 4]: ring slot transfers (w1, w2, w1 scale, w2 scale);
        [nb, 6] in blocked mode (gate and up blocks of w1 and w1 scale apart).

    ib (static): None streams whole experts, one ring slot per expert; an int
    streams each expert as i // ib units of ib intermediate columns (gate
    block | matching up block of w13, the matching rows of w2). Every block
    adds its down-projection partial into the same f32 accumulator, which is
    exact because SiLU(gate) * up is elementwise in the intermediate and the
    down projection sums over it.
      shared_sem DMA [4]: shared expert transfers.
      compact_scratch (compact mode only, see compact below): x3 [h / 128, m,
        128] f32, the quantizer's scaled hidden states (xq before its cast);
        xg [h / 128, c, 128] f32, x3 rows of the expert's routed tokens; xg_s
        [h / _Q_BLOCK, c, 128] f32, their xs_ref rows; cg [c, 128] f32, their
        coeff rows; yg [h / 128, c, 128] f32, their accumulator rows;
        tok_v [m + 8, 128] int32 and tok [m + 8, 128] int32 (SMEM) with a
        DMA semaphore: tok[p, s] is the p-th routed token of slot s, row m the
        slots' routed-token counts; c = m rounded up to compact.

    compact (static): None runs every expert on all m rows. An int runs each
    active expert on its routed rows only, in tiles of `compact` rows: the
    rows' hidden states and accumulator rows are gathered at the expert's
    first unit and written back after its last, each row's partial sums added
    in the same order as on all rows. acc_ref is then [h / 128, m, 128] (a
    lane-wide last dim lets a scalar token index address one row).
      a2a_send DMA [n], a2a_recv DMA: all-to-all.
      ag_send DMA [n], ag_recv DMA: all-gather.
      pair_recv DMA [2]: the chip-paired all-reduce's second and fourth steps.

    swiglu_limit (static): None applies SiLU(gate) * up; a float L applies
    SiLU(min(gate, L)) * clip(up, -L, L) (clamped SwiGLU) in the shared and
    the routed experts alike.

    replica_hbm: with replicated experts (see _replica_kernel), the (w1, w2,
    w1 scale, w2 scale) HBM refs of this rank's replica slots; expert slots
    local_experts .. experts - 1 stream from them, slot e - local_experts.

    blocks (static, blocked dense mode): the replica balance assigns blocks
    (_balance_replica_blocks), so active_ref[e] holds lo << 8 | hi, slot e
    streaming blocks lo .. hi - 1 (0: none), and ids_ref, past its E
    compacted slot ids, holds the ring units themselves, e nblk + block each.

    one_hop: (pack [m, w], recv [n, m, w] bf16 refs, live) for the TP
    all-reduce of a step whose live rows (the int32 scalar live(), read after
    the prologue) fit in _ONE_HOP_ROWS[-1]: the live rows' partials, packed
    into whole tiles, go to every peer in one hop and each rank sums all n
    in rank order, as the two-hop all-reduce sums a chunk; the rows past the
    sent ones (live rounded up to a bucket) come out 0.

    first_slot (with replica slots): called once the barrier is signalled and
    the shared expert's transfers are started; returns an int32 own slot that
    computes this step whatever the replica balance decides, or -1. The ring
    streams its first units before prologue runs, and active slots compute in
    slot order except that the rank's unreplicated own slots (local_experts -
    replicas of them, from `replicas` on) come first.

    prologue, x_ready: called once the barrier is signalled and the shared
    expert's transfers are started (after first_slot), and once the routed
    ring is primed: prologue fills active_ref (and whatever else the ring and
    loop read), x_ready makes shared_gate_ref valid.
    """
    nblk = 1 if ib is None else i // ib
    if rows is None and (h // n_ranks) % 128:
        raise ValueError(f"hidden size {h} must split into {n_ranks} chunks of lanes")
    paired = (
        rows is None and m >= _PAIRED_AR_MIN_TOKENS and n_ranks % 2 == 0 and n_ranks > 2
    )
    if blocks and (ib is None or compact is not None):
        raise ValueError("block balance needs blocked, dense mode")
    if compact is not None:
        x3, xg, xg_s, cg, yg, tok_v, tok, tok_sem = compact_scratch
    qmax = float(jnp.finfo(weight_dtype).max)
    chunk = h // n_ranks
    barrier = pltpu.get_barrier_semaphore()
    for d in range(n_ranks):
        pl.semaphore_signal(
            barrier,
            inc=1,
            device_id=(jnp.int32(d),),
            device_id_type=pl.DeviceIdType.MESH,
        )

    shared_copies = [
        pltpu.make_async_copy(shared_w1_hbm, shared_w1_vmem, shared_sem.at[0]),
        pltpu.make_async_copy(shared_w2_hbm, shared_w2_vmem, shared_sem.at[1]),
        pltpu.make_async_copy(
            shared_w1_scale_hbm, shared_w1_scale_vmem, shared_sem.at[2]
        ),
        pltpu.make_async_copy(
            shared_w2_scale_hbm, shared_w2_scale_vmem, shared_sem.at[3]
        ),
    ]
    for copy in shared_copies:
        copy.start()

    def unit_slot(step):
        """(expert slot, block index) of blocked ring unit `step`."""
        if not blocks:
            return ids_ref[step // nblk], step % nblk
        unit = ids_ref[experts + step]
        return unit // nblk, unit % nblk

    def sources(e):
        """[(expert index, (w1, w2, w1 scale, w2 scale) HBM refs, condition)]
        for slot e: the rank's own experts, then its replica slots."""
        own = (w1_hbm, w2_hbm, w1_scale_hbm, w2_scale_hbm)
        if replica_hbm is None:
            return [(e, own, None)]
        last = local_experts - 1
        return [
            (jnp.minimum(e, last), own, e <= last),
            (jnp.maximum(e - local_experts, 0), replica_hbm, e > last),
        ]

    def transfers(step):
        if ib is not None:
            return block_transfers(step)
        e, slot = ids_ref[step], step % nb
        return _either(
            [
                [
                    pltpu.make_async_copy(
                        w1.at[x], w1_ring.at[slot], sem_ref.at[slot, 0]
                    ),
                    pltpu.make_async_copy(
                        w2.at[x], w2_ring.at[slot], sem_ref.at[slot, 1]
                    ),
                    pltpu.make_async_copy(
                        w1s.at[x, 0], w1_scale_ring.at[slot], sem_ref.at[slot, 2]
                    ),
                    pltpu.make_async_copy(
                        w2s.at[x, 0], w2_scale_ring.at[slot], sem_ref.at[slot, 3]
                    ),
                ]
                for x, (w1, w2, w1s, w2s), _ in sources(e)
            ],
            [cond for _, _, cond in sources(e)],
        )

    def block_transfers(step):
        """Unit `step`: a block of an active expert (unit_slot)."""
        assert ib is not None
        (e, blk), slot = unit_slot(step), step % nb
        return _either(
            [
                unit_copies(x, slot, blk, w1, w2, w1s, w2s)
                for x, (w1, w2, w1s, w2s), _ in sources(e)
            ],
            [cond for _, _, cond in sources(e)],
        )

    def unit_copies(e, slot, blk, w1_src, w2_src, w1_scale_src, w2_scale_src):
        gate = pl.multiple_of(blk * ib, ib)
        up = pl.multiple_of(i + blk * ib, ib)
        copies = []
        for dst, src in ((0, gate), (ib, up)):
            copies.append(
                pltpu.make_async_copy(
                    w1_src.at[e, :, pl.ds(src, ib)],
                    w1_ring.at[slot, :, pl.ds(dst, ib)],
                    sem_ref.at[slot, len(copies)],
                )
            )
            copies.append(
                pltpu.make_async_copy(
                    w1_scale_src.at[e, 0, :, pl.ds(src, ib)],
                    w1_scale_ring.at[slot, :, pl.ds(dst, ib)],
                    sem_ref.at[slot, len(copies)],
                )
            )
        copies.append(
            pltpu.make_async_copy(
                w2_src.at[e, pl.ds(gate, ib)], w2_ring.at[slot], sem_ref.at[slot, 4]
            )
        )
        copies.append(
            pltpu.make_async_copy(
                w2_scale_src.at[e, 0], w2_scale_ring.at[slot], sem_ref.at[slot, 5]
            )
        )
        return copies

    order, n_early = list(range(experts)), 0
    if first_slot is not None:
        assert compact is None, "the compact loop keeps slot order"
        n_rep = experts - local_experts
        order = order[n_rep:local_experts] + order[:n_rep] + order[local_experts:]
        first = first_slot()
        # Its units lead the ring (the compaction below puts it first, with
        # its blocks from 0): stream them now.
        n_early = 1 if ib is None else min(nb, nblk)
        if blocks:
            for k in range(n_early):
                ids_ref[experts + k] = first * nblk + k
        else:
            ids_ref[0] = first

        @pl.when(first >= 0)
        def prime_first():
            for unit in range(n_early):
                for copy in transfers(jnp.int32(unit)):
                    copy.start()

    if prologue is not None:
        prologue()
    cols = lax.broadcasted_iota(jnp.int32, coeff_ref.shape, 1)

    # Compact the active slot ids, unrolled and branch-free: each slot id is
    # stored at the next free position, which only an active slot claims.
    count = jnp.int32(0)
    for e in order:
        ids_ref[count] = jnp.int32(e)
        count = count + (active_ref[e] != 0).astype(jnp.int32)
    # Ring units: one per active expert, or its blocks (blocked).
    units = count if ib is None else count * nblk
    if blocks:

        def list_units(k, total):
            """Append slot ids_ref[k]'s blocks to the ring units."""
            e = ids_ref[k]
            lo = lax.shift_right_logical(active_ref[e], 8)
            hi = active_ref[e] & 255
            # Branch-free: all nblk stores, the ones past hi overwritten by
            # the next slot's (ids_ref has nblk entries of slack).
            for b in range(nblk):
                ids_ref[experts + total + b] = e * nblk + lo + b
            return total + hi - lo

        units = lax.fori_loop(0, count, list_units, jnp.int32(0))

    def first_matmul(w1, lhs=None, scales=None):
        """xq @ w1 ([h, 2 width] ref) in f32, each _Q_BLOCK-row slab of w1
        against its column block of the hidden states, scaled by that block's
        row scales before the sum. lhs(k) and scales(b) give another row set's
        quantized column block k and scale plane b (default: all m rows)."""
        acc = None
        for k in range(0, h, _Q_BLOCK):
            part = jnp.matmul(
                xq_ref[:, k : k + _Q_BLOCK] if lhs is None else lhs(k),
                w1[k : k + _Q_BLOCK, :],
                preferred_element_type=jnp.float32,
            )
            xs = xs_ref[k // _Q_BLOCK] if scales is None else scales(k // _Q_BLOCK)
            part = part * jnp.concatenate([xs] * (part.shape[1] // 128), axis=1)
            acc = part if acc is None else acc + part
        return acc

    def accumulate(acc1, coeff, w1_scale, w2, w2_scale, add=None):
        """Finish one expert from its first-matmul result acc1 [m, 2 width]
        (x scales applied): dequantize, SiLU(gate) * up weighted by coeff
        [m, 1], quantize per row per _Q_BLOCK columns, and add the second
        matmul with w2 [width, h] into acc_ref (add(n, chunk) adds output
        columns [n, n + _N_CHUNK) elsewhere)."""
        width = acc1.shape[1] // 2  # the routed or the shared intermediate size
        acc1 = acc1 * w1_scale
        gate, up = acc1[:, :width], acc1[:, width:]
        if swiglu_limit is not None:
            gate = jnp.minimum(gate, swiglu_limit)
            up = jnp.clip(up, -swiglu_limit, swiglu_limit)
        mid = jnp.where(coeff != 0, jax.nn.silu(gate) * up * coeff, 0.0)
        qa = min(_Q_BLOCK, width)
        blocks = []
        for k in range(0, width, qa):
            blk = mid[:, k : k + qa]
            ms = jnp.max(jnp.abs(blk), axis=1, keepdims=True) / qmax
            blocks.append(
                ((blk * jnp.where(ms == 0, 0.0, 1.0 / ms)).astype(weight_dtype), ms)
            )
        for n in range(0, h, _N_CHUNK):
            acc2 = None
            for b, (mq, ms) in enumerate(blocks):
                part = jnp.matmul(
                    mq,
                    w2[b * qa : (b + 1) * qa, n : n + _N_CHUNK],
                    preferred_element_type=jnp.float32,
                )
                part = part * ms
                acc2 = part if acc2 is None else acc2 + part
            if add is None:
                acc_ref[:, n : n + _N_CHUNK] += acc2 * w2_scale[:, n : n + _N_CHUNK]
            else:
                add(n, acc2 * w2_scale[:, n : n + _N_CHUNK])

    # Prime the weight ring: start the weight transfers of the first
    # min(units, nb) ring units (active experts, or their blocks) into slots
    # 0 .. nb - 1 now, so they stream from HBM while the shared expert below
    # computes. The expert loop then waits on slot step % nb and refills it
    # with unit step + nb.
    @pl.when(count > 0)
    def prime_routed():
        for initial in range(nb):
            todo = units > initial
            if initial < n_early:  # streaming already (first_slot)
                todo = todo & (first < 0)

            @pl.when(todo)
            def prime(*, initial=initial):
                for copy in transfers(jnp.int32(initial)):
                    copy.start()

    if compact is not None:
        routes_copied = _compact_routes(coeff_ref, tok_v, tok, tok_sem, m=m)
    if x_ready is not None:
        x_ready()
    acc_ref[...] = jnp.zeros(acc_ref.shape, jnp.float32)
    # K blocks lead xs_ref so each block's scales are one contiguous [m, 128]
    # plane (as in moe_dense_expert.py); K between tokens and lanes relayouts.
    for k in range(0, h, _Q_BLOCK):
        x = x_ref[:, k : k + _Q_BLOCK].astype(jnp.float32)
        xsc = jnp.max(jnp.abs(x), axis=1, keepdims=True) / qmax
        scaled = x * jnp.where(xsc == 0, 0.0, 1.0 / xsc)
        xq_ref[:, k : k + _Q_BLOCK] = scaled.astype(weight_dtype)
        xs_ref[k // _Q_BLOCK] = jnp.broadcast_to(xsc, (m, 128))
        if compact is not None:
            for c in range(_Q_BLOCK // 128):
                x3[k // 128 + c] = scaled[:, c * 128 : (c + 1) * 128]

    # Shared expert first; its weights were issued at entry with the routed primes.
    for copy in shared_copies:
        copy.wait()
    shared_coeff = jnp.max(shared_gate_ref[...], axis=1, keepdims=True)
    accumulate(
        first_matmul(shared_w1_vmem),
        shared_coeff,
        shared_w1_scale_vmem[...],
        shared_w2_vmem,
        shared_w2_scale_vmem[...],
        None if compact is None else _lane_block_adder(acc_ref, 0, m),
    )

    if compact is not None:
        routes_copied()
        _run_compact(
            count,
            units,
            ids_ref,
            acc_ref,
            coeff_ref,
            xs_ref,
            w1_ring,
            w2_ring,
            w1_scale_ring,
            w2_scale_ring,
            (x3, xg, xg_s, cg, yg, tok),
            transfers,
            first_matmul,
            accumulate,
            m=m,
            h=h,
            nb=nb,
            nblk=nblk,
            rc=compact,
            weight_dtype=weight_dtype,
        )

    def run_routed():
        for copy in transfers(jnp.int32(0)):
            copy.wait()

        def finish(step, acc1):
            slot = step % nb
            e = ids_ref[step] if ib is None else unit_slot(step)[0]
            coeff = jnp.sum(
                jnp.where(cols == e, coeff_ref[...], 0.0), axis=1, keepdims=True
            )
            accumulate(
                acc1, coeff, w1_scale_ring[slot], w2_ring.at[slot], w2_scale_ring[slot]
            )

        def expert_body(step, acc1):
            # Unit step + 1 exists: the last unit is finished after the loop,
            # so no step issues a first matmul on a slot nothing fills.
            nxt = step + 1
            for copy in transfers(nxt):
                copy.wait()
            acc1_next = first_matmul(w1_ring.at[nxt % nb])
            finish(step, acc1)

            @pl.when(step + nb < units)
            def refill():
                for copy in transfers(step + nb):
                    copy.start()

            return acc1_next

        last = lax.fori_loop(0, units - 1, expert_body, first_matmul(w1_ring.at[0]))
        finish(units - 1, last)

    if compact is None:
        pl.when(count > 0)(run_routed)

    # Read here, not at entry: a prologue may fill rank_ref by DMA.
    me = rank_ref[0]

    def all_to_all_sum(send_slice, dst):
        """Reduce-scatter semantics by a direct all-to-all and a local sum,
        which both output modes end with. send_slice(d) is this rank's partial
        of the slice rank d keeps; one remote copy per peer sends it straight
        to rank d's recv[me]. Each rank then sums the n slots it received in FP32
        into dst. There is no ring and no per-hop reduction: a single hop of n
        concurrent copies, where a ring needs n - 1 dependent steps for the
        same bytes, which suits the latency-bound sizes of decode."""
        # Every peer has entered this call, so its receive buffer is live.
        pl.semaphore_wait(barrier, n_ranks)
        copies = [
            pltpu.make_async_remote_copy(
                send_slice(d),
                recv.at[me],
                a2a_send.at[d],
                a2a_recv,
                device_id=(jnp.int32(d),),
                device_id_type=pl.DeviceIdType.MESH,
            )
            for d in range(n_ranks)
        ]
        for copy in copies:
            copy.start()
        pltpu.make_async_copy(recv, recv, a2a_recv).wait()
        acc = recv[0].astype(jnp.float32)
        for s in range(1, n_ranks):
            acc = acc + recv[s].astype(jnp.float32)
        dst[...] = acc.astype(dst.dtype)
        for copy in copies:
            copy.wait_send()

    if rows is not None:
        # DP attention: all-to-all + local sum over token rows, no all-gather.
        # Send slice d is this rank's partial of tokens [d * rows, (d + 1) *
        # rows), the rows rank d keeps. Each send slice is a whole leading
        # index of acc_bf16 / recv, so it is tile aligned for any rows.
        for d in range(n_ranks):
            acc_bf16[d, :rows, :] = acc_ref[d * rows : (d + 1) * rows, :].astype(
                acc_bf16.dtype
            )
        all_to_all_sum(lambda d: acc_bf16.at[d], out_ref)
        return

    # TP attention, all-reduce: all-to-all + local sum over column chunks (rank
    # d keeps columns [d * chunk, (d + 1) * chunk) of every token), then an
    # all-gather of the reduced chunks.
    def partial_to_bf16():
        """acc_bf16 [n, m, chunk]: each rank's column chunk one contiguous
        leading index."""
        lanes_per = chunk // 128
        for d in range(n_ranks):
            if compact is None:
                acc_bf16[d] = acc_ref[:, d * chunk : (d + 1) * chunk].astype(
                    acc_bf16.dtype
                )
            else:
                for c in range(lanes_per):
                    acc_bf16[d, :, c * 128 : (c + 1) * 128] = acc_ref[
                        d * lanes_per + c
                    ].astype(acc_bf16.dtype)

    def columns(d):
        return pl.ds(pl.multiple_of(d * chunk, chunk), chunk)

    def remote(src, dst, send_sem, recv_sem, device):
        return pltpu.make_async_remote_copy(
            src,
            dst,
            send_sem,
            recv_sem,
            device_id=(device,),
            device_id_type=pl.DeviceIdType.MESH,
        )

    def chip_paired():
        """The all-reduce for steps whose partial is large enough to be bound
        by the bytes that cross between chips (_PAIRED_AR_MIN_TOKENS). Ranks
        2 c and 2 c + 1 (the two cores of a chip, the EP mesh holding devices
        in ascending id order) first sum their partials of the chunks their
        parity reduces (chunk d is reduced on rank d, as in the two hops);
        the four same-parity ranks then reduce-scatter those pair sums and
        all-gather the results, and each rank hands its parity's chunks to
        its partner. Each core sends 3 chunks each way across chips instead
        of 6 (its partner's share crosses the die, not the ICI links). The
        pair sums round to bf16 before they travel: one rounding more than
        the two hops."""
        q = me % 2
        partner = me + 1 - 2 * q
        chip = me // 2
        mine = [2 * k + q for k in range(n_ranks // 2)]  # chunks this parity reduces
        theirs = [2 * k + 1 - q for k in range(n_ranks // 2)]
        pl.semaphore_wait(barrier, n_ranks)
        # 1. This rank's partial of the partner's chunks -> partner's recv[d].
        to_partner = [
            remote(acc_bf16.at[d], recv.at[d], a2a_send.at[partner], a2a_recv, partner)
            for d in theirs
        ]
        for copy in to_partner:
            copy.start()
        for d in mine:
            pltpu.make_async_copy(recv.at[d], recv.at[d], a2a_recv).wait()
        for d in mine:
            acc_bf16[d] = (
                acc_bf16[d].astype(jnp.float32) + recv[d].astype(jnp.float32)
            ).astype(acc_bf16.dtype)
        # 2. The pair sum of chunk d -> rank d, into the recv slot of this
        # chip's other-parity index (step 1 fills only the reducer's own
        # parity's slots).
        to_reducer = [
            remote(
                acc_bf16.at[d],
                recv.at[2 * chip + 1 - q],
                a2a_send.at[d],
                pair_recv.at[0],
                d,
            )
            for d in mine
        ]
        for d, copy in zip(mine, to_reducer):
            pl.when(d != me)(copy.start)
        for _ in range(n_ranks // 2 - 1):
            pltpu.make_async_copy(recv.at[0], recv.at[0], pair_recv.at[0]).wait()
        total = None
        for k, slot in enumerate(theirs):  # chip order
            pair = jnp.where(k == chip, acc_bf16[me], recv[slot]).astype(jnp.float32)
            total = pair if total is None else total + pair
        red[...] = total.astype(red.dtype)
        # 3. All-gather the reduced chunks among the same-parity ranks.
        gather = [
            remote(red, out_ref.at[:, columns(me)], ag_send.at[d], ag_recv, d)
            for d in mine
        ]
        for copy in gather:
            copy.start()
        for _ in mine:
            pltpu.make_async_copy(red, red, ag_recv).wait()
        # 4. This parity's chunks -> the partner's out_ref.
        handoff = [
            remote(
                out_ref.at[:, columns(d)],
                out_ref.at[:, columns(d)],
                ag_send.at[partner],
                pair_recv.at[1],
                partner,
            )
            for d in mine
        ]
        for copy in handoff:
            copy.start()
        for _ in mine:
            pltpu.make_async_copy(red, red, pair_recv.at[1]).wait()
        for copy in to_partner + gather + handoff:
            copy.wait_send()
        for d, copy in zip(mine, to_reducer):
            pl.when(d != me)(copy.wait_send)

    def two_hop():
        partial_to_bf16()
        if paired:
            chip_paired()
            return
        all_to_all_sum(lambda d: acc_bf16.at[d], red)
        col = pl.multiple_of(me * chunk, chunk)
        gather = [
            pltpu.make_async_remote_copy(
                red,
                out_ref.at[:, pl.ds(col, chunk)],
                ag_send.at[d],
                ag_recv,
                device_id=(jnp.int32(d),),
                device_id_type=pl.DeviceIdType.MESH,
            )
            for d in range(n_ranks)
        ]
        for copy in gather:
            copy.start()
        pltpu.make_async_copy(out_ref, out_ref, ag_recv).wait()
        for copy in gather:
            copy.wait_send()

    if one_hop is None:
        two_hop()
        return
    assert compact is None, "one-hop all-reduce runs in the dense loop"
    pack, recv1, live_rows = one_hop
    # Every rank derives `live` from the same replicated routes, so all take
    # the same branch below; the routed rows are a prefix of the step.
    live = live_rows()

    def packed_one_hop(lb):
        """Rows 0 .. lb - 1, as m whole rows of w = h lb / m columns: row
        t q + p of the pack holds columns [p w, (p + 1) w) of token t."""
        w, q = h * lb // m, m // lb
        for t in range(lb):
            for p in range(q):
                pack[pl.ds(t * q + p, 1), pl.ds(0, w)] = acc_ref[
                    pl.ds(t, 1), pl.ds(p * w, w)
                ].astype(pack.dtype)
        pl.semaphore_wait(barrier, n_ranks)
        copies = [
            pltpu.make_async_remote_copy(
                pack.at[:, pl.ds(0, w)],
                recv1.at[me, :, pl.ds(0, w)],
                a2a_send.at[d],
                a2a_recv,
                device_id=(jnp.int32(d),),
                device_id_type=pl.DeviceIdType.MESH,
            )
            for d in range(n_ranks)
        ]
        for copy in copies:
            copy.start()
        received = recv1.at[:, :, pl.ds(0, w)]
        pltpu.make_async_copy(received, received, a2a_recv).wait()
        total = recv1[0, :, pl.ds(0, w)].astype(jnp.float32)
        for src in range(1, n_ranks):
            total = total + recv1[src, :, pl.ds(0, w)].astype(jnp.float32)
        total = total.astype(out_ref.dtype)
        out_ref[...] = jnp.zeros(out_ref.shape, out_ref.dtype)
        for t in range(lb):
            for p in range(q):
                out_ref[pl.ds(t, 1), pl.ds(p * w, w)] = total[t * q + p : t * q + p + 1]
        for copy in copies:
            copy.wait_send()

    below = jnp.int32(-1)
    # Packed rows a whole number of lane tiles wide.
    for lb in (lb for lb in _ONE_HOP_ROWS if (h * lb // m) % 128 == 0):
        pl.when((live > below) & (live <= lb))(functools.partial(packed_one_hop, lb))
        below = jnp.int32(lb)
    pl.when(live > below)(two_hop)


# Live-row counts (rounded up) whose partials the one-hop all-reduce sends;
# more live rows take the two hops. On GLM-5.3-Flash's EP8 call (8 ranks,
# 16-row bucket, bf16 [16, 4096] partials, chained 8-device clock) one hop
# took 5-10 us off a call at 1-4 live rows and 1.6-4 us at 5-8, while a
# one-hop of all 16 rows is slower than two hops (each rank sends 7 whole
# partials); packing L live rows cuts those bytes by 16 / L.
_ONE_HOP_ROWS = (1, 2, 4, 8)
# The bucket the routed kernel offers it in (packing needs m // L whole rows).
_ONE_HOP_M = 16


def _weight_ring_depth(h, i, weight_dtype):
    """Deepest weight ring (at most _NUM_BUFFERS slots, at least 3) whose slots
    fit in half of VMEM; one slot holds an expert's w1 and w2."""
    slot = 3 * h * i * jnp.dtype(weight_dtype).itemsize
    fit = pltpu.get_tpu_info().vmem_capacity_bytes // 2 // slot
    return max(3, min(_NUM_BUFFERS, fit))


# Blocked mode: candidate block widths in order of preference, and the VMEM
# held back from the weight ring for Mosaic's internal scratch. 256 first: on
# GLM-5.2 EP16 (2x2x2) it tied or beat 512 and 1024 at every token count
# measured (1-256), its deeper ring keeping more of the expert in flight.
_I_BLOCKS = (256, 128)
_VMEM_RESERVE = 8 << 20


def _unit_bytes(h, width, wt):
    """One ring slot: w13 [h, 2 width] + w2 [width, h] plus their f32 scales."""
    return 3 * h * width * wt + (2 * width + h) * 4


def _compact_bytes(m, h, rc):
    """compact_scratch's VMEM (acc_ref's [h / 128, m, 128] replaces [m, h])."""
    f32 = 4
    c = -(-m // rc) * rc
    return f32 * (
        m * h  # x3
        + 2 * c * h  # xg, yg
        + (h // _Q_BLOCK) * c * 128  # xg_s
        + c * 128  # cg
        + (m + 8) * 128  # tok_v
    )


def _token_side_bytes(m, h, i_s, experts, n_ranks, wt, rc=None):
    """Everything the call declares but the routed weight ring: the shared
    expert and the token-proportional buffers (with rc, compact mode's)."""
    f32, bf16 = 4, 2
    shared = _unit_bytes(h, i_s, wt) + (0 if rc is None else _compact_bytes(m, h, rc))
    rows = m * (
        h * bf16  # hidden
        + (experts + (-experts) % 128) * f32  # coeff
        + 128 * f32  # shared gate
        + h * bf16  # output
        + h * wt  # quantized hidden
        + (h // _Q_BLOCK) * 128 * f32  # per-block row scales, over lanes
        + h * f32  # accumulator
        + h * bf16  # accumulator in bf16, the all-reduce source
        + n_ranks * (h // n_ranks) * bf16  # all-to-all receive slots
        + (h // n_ranks) * bf16  # reduced chunk
    )
    return shared + rows


def _plan(m, h, i, i_s, experts, n_ranks, weight_dtype, i_block, rc):
    """plan_weight_ring with compact mode's tile rows rc (None: dense)."""
    wt = jnp.dtype(weight_dtype).itemsize
    capacity = pltpu.get_tpu_info().vmem_capacity_bytes
    if i_block is None:
        widths = [w for w in _I_BLOCKS if w < i and i % w == 0]
        if 3 * _unit_bytes(h, i, wt) <= capacity or not widths:
            return None, _weight_ring_depth(h, i, weight_dtype)
    elif i % i_block or i_block % 128:
        raise ValueError(f"i_block {i_block} must divide i={i} in lanes of 128")
    else:
        widths = [i_block]

    def fit(w):
        live = 2 * m * 2 * w * 4  # this unit's and the next's first-matmul result
        free = (
            capacity
            - _VMEM_RESERVE
            - live
            - _token_side_bytes(m, h, i_s, experts, n_ranks, wt, rc)
        )
        return free // _unit_bytes(h, w, wt)

    ib = next((w for w in widths if fit(w) >= 3), widths[-1])
    return ib, max(3, min(_NUM_BUFFERS, fit(ib)))


def compact_rows(
    m, h, i, i_s, experts, n_ranks, weight_dtype, i_block=None, scatter_rows=False
):
    """Compact mode's tile rows for m padded tokens, or None for the dense
    loop (see _kernel's compact). Compact mode needs the slots in one 128-lane
    coeff row, the TP all-reduce output, room in SMEM for its route table, and
    room in VMEM for its buffers that leaves the dense loop's weight ring as
    it is."""
    if m < _COMPACT_MIN_TOKENS or experts > 128 or scatter_rows:
        return None
    # The SMEM route table, [m + 8, 128] int32, beside the kernel's scalars.
    if (m + 8) * 128 * 4 > pltpu.get_tpu_info().smem_capacity_bytes // 2:
        return None
    plan = _plan(m, h, i, i_s, experts, n_ranks, weight_dtype, i_block, _COMPACT_ROWS)
    if plan != _plan(m, h, i, i_s, experts, n_ranks, weight_dtype, i_block, None):
        return None
    ib, nb = plan
    wt = jnp.dtype(weight_dtype).itemsize
    need = (
        nb * _unit_bytes(h, i if ib is None else ib, wt)
        + _token_side_bytes(m, h, i_s, experts, n_ranks, wt, _COMPACT_ROWS)
        + _VMEM_RESERVE
    )
    if need > pltpu.get_tpu_info().vmem_capacity_bytes:
        return None
    return _COMPACT_ROWS


def plan_weight_ring(
    m, h, i, i_s, experts, n_ranks, weight_dtype, i_block=None, scatter_rows=False
):
    """(ib, nb) for `m` padded tokens: the block width (None for whole
    experts) and the ring depth, chosen at trace time.

    Whole experts, depth _weight_ring_depth, whenever three whole-expert slots
    alone fit VMEM: the decision depends on the expert's size only, so small
    experts (Qwen3.5, GLM-5.2 at TP) never switch mode with the token count.
    Otherwise (or when i_block forces it) each expert streams in blocks of ib
    intermediate columns, ib the first of _I_BLOCKS narrower than and dividing
    i, the ring as deep as fits beside the token-side buffers (3 to
    _NUM_BUFFERS units). No such width: whole experts.
    """
    rc = compact_rows(
        m, h, i, i_s, experts, n_ranks, weight_dtype, i_block, scatter_rows
    )
    return _plan(m, h, i, i_s, experts, n_ranks, weight_dtype, i_block, rc)


def vmem_bytes(tokens, h, i, i_s, experts, n_ranks, weight_dtype):
    """VMEM the call declares for `tokens` rows: its VMEM operands, output and
    scratch (compiler temporaries excluded). The weight ring takes about half
    of VMEM, so the token-proportional buffers bound the rows one call takes."""
    m = tokens + (-tokens) % 16
    wt = jnp.dtype(weight_dtype).itemsize
    ib, nb = plan_weight_ring(m, h, i, i_s, experts, n_ranks, weight_dtype)
    rc = compact_rows(m, h, i, i_s, experts, n_ranks, weight_dtype)
    return nb * _unit_bytes(h, i if ib is None else ib, wt) + _token_side_bytes(
        m, h, i_s, experts, n_ranks, wt, rc
    )


def fused_moe_decode(
    rank,
    hidden,
    w1,
    w2,
    w1_scale,
    w2_scale,
    shared_w1,
    shared_w1_scale,
    shared_w2,
    shared_w2_scale,
    shared_gate_weight,
    topk_weights,
    topk_ids,
    *,
    n_ranks,
    expert_start=None,
    scatter_rows=False,
    routed_scale=1.0,
    i_block=None,
    swiglu_limit=None,
    replica_weights=None,
):
    """Per-rank body; call inside shard_map over the TP mesh.

    Returns the TP-all-reduced (shared + routed) MoE output, BF16 [tokens,
    hidden], identical on every rank (with scatter_rows, only this rank's
    rows; see below).

    Args:
      rank: this rank's mesh index, an int32 array of one element
        (partition-id cannot be exported through torch_tpu).
      hidden: [tokens, H] BF16 hidden states, the same on every rank.
      w1: [E, H, 2 i] this rank's gate and up projections of its E experts,
        concatenated on the last axis; i is the rank's intermediate slice.
      w2: [E, i, H] the down projections.
      w1_scale: [E, 1, 1, 2 i] FP32 per-output-channel scales of w1.
      w2_scale: [E, 1, 1, H] FP32 per-output-channel scales of w2.
      shared_w1: [H, 2 i_s] the shared expert's gate and up slice (i_s <= i).
      shared_w1_scale: [1, 2 i_s] FP32 scales of shared_w1.
      shared_w2: [i_s, H] the shared expert's down slice.
      shared_w2_scale: [1, H] FP32 scales of shared_w2.
      shared_gate_weight: [H, 1] the replicated shared_expert_gate; the shared
        expert's output is scaled by sigmoid(hidden @ shared_gate_weight)
        (Qwen3.5). None for an ungated shared expert (GLM-5.2, DeepSeek-V3).
      topk_weights: [tokens, k] route weights from the caller's router.
      topk_ids: [tokens, k] int32 expert ids of those routes.
      n_ranks: ranks in the mesh, the all-reduce width.
      expert_start: with expert parallelism, the global id of this rank's
        first expert; the rank holds experts [expert_start, expert_start + E)
        and topk_ids are global. Routes to other ranks' experts contribute
        nothing here and are summed in by the all-reduce. None for TP experts.
      scatter_rows: for DP attention. The caller all-gathered every rank's
        tokens and routing rank-major, so `hidden` holds the global batch.
        The all-reduce becomes an all-to-all + local sum over token rows
        (reduce-scatter semantics): rank r returns only its own rows
        [r * tokens / n_ranks, (r + 1) * tokens / n_ranks), [tokens / n_ranks,
        H], and no all-gather runs. Needs tokens
        % n_ranks == 0. The wire is BF16 when tokens / n_ranks is a multiple
        of 16, else FP32.
      routed_scale: multiplies the routed experts' sum only, never the shared
        expert, as vLLM's MoERunner applies routed_scaling_factor to the
        routed output before adding the shared one (GLM-5.2: 2.5). Folded
        into the route weights after their rounding to the activation dtype,
        where the GMM path rounds them.
      i_block: force blocked mode with this block width (tests); by default
        plan_weight_ring picks it for experts too large to stream whole.
      swiglu_limit: None for SiLU(gate) * up; L for the clamped SwiGLU
        SiLU(min(gate, L)) * clip(up, -L, L) in every expert, shared included
        (GLM-5.3: 10).
      replica_weights: with expert parallelism, (w1, w2, w1_scale, w2_scale)
        of R replica slots shaped as the experts' [R, ...]: slot j holds local
        expert j of block replica_source_block(this block, j, n_ranks), where
        this block is expert_start // E. Each step every touched replicated
        expert (local expert j < R of any block) runs on whichever of its two
        holders leaves the busiest rank least loaded; the all-reduce sums it
        in either way.

    The weights' dtype (FP8 in production) is also the dtype the kernel
    quantizes the hidden states and the activated intermediate to (one scale
    per row per 512 columns), so both matmuls run in it with FP32
    accumulation. The hidden size must be a multiple of 512.
    """
    tokens, h = hidden.shape
    if h % _Q_BLOCK:
        raise ValueError(f"hidden size {h} must be a multiple of {_Q_BLOCK}")
    if scatter_rows and tokens % n_ranks:
        raise ValueError(f"scatter_rows needs tokens % n_ranks == 0; got {tokens}")
    rows = tokens // n_ranks if scatter_rows else None
    experts, i, _ = w2.shape
    pad = (-tokens) % 16
    if pad:
        hidden = jnp.pad(hidden, ((0, pad), (0, 0)))
        topk_weights = jnp.pad(topk_weights, ((0, pad), (0, 0)))
        topk_ids = jnp.pad(topk_ids, ((0, pad), (0, 0)))
    m = tokens + pad
    weights = topk_weights.astype(hidden.dtype).astype(jnp.float32)
    if routed_scale != 1.0:
        weights = weights * jnp.float32(routed_scale)

    def route_weights(expert_ids):
        """[m, len] route weight of each token for each of the global ids."""
        coeff = jnp.zeros((m, expert_ids.shape[0]), jnp.float32)
        for route in range(topk_ids.shape[1]):
            selected = topk_ids[:, route : route + 1] == expert_ids[None, :]
            coeff = coeff + selected.astype(jnp.float32) * weights[:, route : route + 1]
        return coeff

    start = 0 if expert_start is None else expert_start
    coeff = route_weights(start + jnp.arange(experts, dtype=jnp.int32))
    replicas = 0 if replica_weights is None else replica_weights[0].shape[0]
    if replicas:
        if expert_start is None or scatter_rows:
            # Ranks must route the same tokens identically (_assign_replicas).
            raise ValueError("replica_weights needs EP experts and TP attention")
        block = expert_start // experts
        slots = jnp.arange(replicas, dtype=jnp.int32)
        source = replica_source_block(block, slots, n_ranks)
        coeff = jnp.concatenate(
            [coeff, route_weights(source * experts + slots)], axis=1
        )
        touched = jnp.any(
            route_weights(jnp.arange(n_ranks * experts, dtype=jnp.int32)) != 0,
            axis=0,
        ).astype(jnp.int32)
        scalars = (
            touched,
            jnp.stack([rank.reshape(()), block]).astype(jnp.int32),
            touched.reshape(n_ranks, experts).sum(axis=1),
        )
    else:
        scalars = (
            jnp.any(coeff != 0, axis=0).astype(jnp.int32),
            rank.reshape(1).astype(jnp.int32),
        )
    slots_total = experts + replicas
    coeff = jnp.pad(coeff, ((0, 0), (0, (-slots_total) % 128)))
    if shared_gate_weight is None:
        shared_gate = jnp.ones((m, 128), jnp.float32)
    else:
        shared_gate = jax.nn.sigmoid(
            jnp.dot(
                hidden,
                shared_gate_weight.astype(hidden.dtype),
                preferred_element_type=jnp.float32,
            )
        )
        shared_gate = jnp.broadcast_to(shared_gate, (m, 128))
    out = _launch(
        _replica_kernel if replicas else _kernel,
        scalars,
        (hidden, coeff, shared_gate),
        (pltpu.VMEM,) * 3,
        (w1, w2, w1_scale, w2_scale),
        replica_weights,
        (shared_w1, shared_w1_scale, shared_w2, shared_w2_scale),
        [],
        m=m,
        rows=rows,
        n_ranks=n_ranks,
        i_block=i_block,
        swiglu_limit=swiglu_limit,
        tag="",
        hidden_dtype=hidden.dtype,
    )
    if rows is not None:
        return out[:rows].astype(hidden.dtype)
    return out[:tokens] if pad else out


def fused_moe_decode_routed(
    rank,
    hidden,
    w1,
    w2,
    w1_scale,
    w2_scale,
    shared_w1,
    shared_w1_scale,
    shared_w2,
    shared_w2_scale,
    scores,
    score_bias,
    *,
    topk,
    renormalize,
    n_ranks,
    expert_start,
    route_scale=1.0,
    routed_scale=1.0,
    i_block=None,
    swiglu_limit=None,
    replica_weights=None,
):
    """fused_moe_decode with the router's top-k inside the kernel, for an EP
    layer with TP attention and an ungated shared expert (GLM-5.3).

    Takes the router's scores [tokens, n E] f32 over all global experts (the
    scoring function's output, e.g. sigmoid of the logits) and score_bias
    [n E] f32 (the noaux e_score_correction_bias; None for none) where
    fused_moe_decode takes top-k weights and ids. The routes are
    moe_routing.select_experts': per token the topk experts with the largest
    scores + bias, weighted by their scores, renormalized when asked, times
    route_scale (the routed layer's routed_scaling_factor). The rest is
    fused_moe_decode's: weights rounded to the activation dtype, times
    routed_scale, routed + shared experts and the all-reduce, replica slots
    balanced per step. expert_start: the rank's first global expert (a
    multiple of E). A row without a route (zero scores: a padding row) may
    come back 0 instead of the shared expert's output (the one-hop
    all-reduce of a 16-row step sends only the rows up to the last routed
    one)."""
    tokens, h = hidden.shape
    if h % _Q_BLOCK:
        raise ValueError(f"hidden size {h} must be a multiple of {_Q_BLOCK}")
    experts = w2.shape[0]
    n_global = scores.shape[1]
    if n_global != n_ranks * experts:
        raise ValueError(f"scores cover {n_global} experts, not {n_ranks} x {experts}")
    scores = scores.astype(jnp.float32)
    # The routing choice is formed here, where XLA fuses the add into the
    # op producing the scores, so no reshaped copy of the bias precedes the
    # call.
    choice = scores if score_bias is None else scores + score_bias.astype(jnp.float32)
    pad = (-tokens) % 16
    m = tokens + pad
    if m > ROUTED_MAX_ROWS:
        raise ValueError(
            f"in-kernel routing takes at most {ROUTED_MAX_ROWS} rows; got {m}"
        )
    if pad:
        hidden = jnp.pad(hidden, ((0, pad), (0, 0)))
        choice = jnp.pad(choice, ((0, pad), (0, 0)))
        scores = jnp.pad(scores, ((0, pad), (0, 0)))
    replicas = 0 if replica_weights is None else replica_weights[0].shape[0]
    slots_total = experts + replicas
    block = jnp.asarray(expert_start) // experts
    rank = jnp.stack([rank.reshape(()), block]).astype(jnp.int32)
    fold_scratch = [
        pltpu.VMEM((m, slots_total + (-slots_total) % 128), jnp.float32),
        pltpu.VMEM((m, 128), jnp.float32),
        pltpu.VMEM((m, n_global), jnp.float32),
        pltpu.VMEM((m, n_global), jnp.float32),
        pltpu.SMEM((2,), jnp.int32),
        pltpu.SemaphoreType.DMA((3,)),
    ]
    if not replicas:
        fold_scratch.insert(0, pltpu.SMEM((experts,), jnp.int32))
    if m == _ONE_HOP_M:
        packed = h * _ONE_HOP_ROWS[-1] // m
        fold_scratch += [
            pltpu.VMEM((m, packed), hidden.dtype),
            pltpu.VMEM((n_ranks, m, packed), hidden.dtype),
        ]
    out = _launch(
        _routed_kernel,
        (),
        (rank, hidden, choice, scores),
        # x straight from VMEM, where the step leaves it; the small routing
        # inputs are copied in at entry, beside the replica balance.
        (pltpu.HBM, pltpu.VMEM, pltpu.HBM, pltpu.HBM),
        (w1, w2, w1_scale, w2_scale),
        replica_weights,
        (shared_w1, shared_w1_scale, shared_w2, shared_w2_scale),
        fold_scratch,
        m=m,
        rows=None,
        n_ranks=n_ranks,
        i_block=i_block,
        swiglu_limit=swiglu_limit,
        tag="_routed",
        hidden_dtype=hidden.dtype,
        topk=topk,
        tokens=tokens,
        renormalize=renormalize,
        route_scale=route_scale,
        routed_scale=routed_scale,
    )
    return out[:tokens] if pad else out


def _launch(
    body,
    scalars,
    inputs,
    input_spaces,
    experts_hbm,
    replica_weights,
    shared_hbm,
    extra_scratch,
    *,
    m,
    rows,
    n_ranks,
    i_block,
    swiglu_limit,
    tag,
    hidden_dtype,
    **body_kwargs,
):
    """The pallas_call of either entry point: `body` (_kernel,
    _replica_kernel or _routed_kernel) over scalar prefetch `scalars`, the
    token-side `inputs` (each in its entry of `input_spaces`), the experts'
    (w1, w2, w1 scale, w2 scale) HBM refs, the replica slots' (or None) and
    the shared expert's, with _kernel's scratch, the replica scratch and then
    `extra_scratch`."""
    w1 = experts_hbm[0]
    experts, i, h = experts_hbm[1].shape
    replicas = 0 if replica_weights is None else replica_weights[0].shape[0]
    slots_total = experts + replicas
    i_s = shared_hbm[2].shape[0]
    weight_dtype = w1.dtype
    # The token-side buffers hold one column / SMEM entry per slot.
    ib, nb = plan_weight_ring(
        m, h, i, i_s, slots_total, n_ranks, weight_dtype, i_block, rows is not None
    )
    compact = compact_rows(
        m, h, i, i_s, slots_total, n_ranks, weight_dtype, i_block, rows is not None
    )
    w = i if ib is None else ib  # ring slot width
    chunk = h // n_ranks
    # In the routed kernel's dense loop a lead expert streams before the
    # replica balance runs (_kernel's first_slot), and the balance may split
    # an expert's blocks between its holders (blocks).
    reorder = (
        body is _routed_kernel
        and replicas > 0
        and compact is None
        and m <= _DENSE_REORDER_MAX_TOKENS
    )
    blocks = reorder and ib is not None
    # active_ref packs a block range into one word (lo << 8 | hi).
    assert not blocks or i // ib < 256, "block balance packs fewer than 256 blocks"
    # With blocks, ids_ref also lists the ring units (see _kernel).
    entries = slots_total + (slots_total + 1) * (i // ib) if blocks else slots_total
    if rows is None:
        out_rows, wire = m, hidden_dtype
        acc_bf16_shape = recv_shape = (n_ranks, m, chunk)
        red_shape = (m, chunk)
    else:
        # BF16 packs 16 rows per tile; smaller send slices go over the wire in
        # FP32.
        wire = hidden_dtype if rows % 16 == 0 else jnp.float32
        out_rows = rows if rows % 16 == 0 else -(-rows // 8) * 8
        acc_bf16_shape = recv_shape = (n_ranks, out_rows, h)
        red_shape = (8, 128)  # unused
    clamp = "" if swiglu_limit is None else f"-clamp_{swiglu_limit:g}".replace(".", "p")
    body = functools.partial(
        body,
        m=m,
        h=h,
        i=i,
        experts=slots_total,
        nb=nb,
        n_ranks=n_ranks,
        weight_dtype=weight_dtype,
        rows=rows,
        ib=ib,
        swiglu_limit=swiglu_limit,
        compact=compact,
        **body_kwargs,
    )
    if reorder:
        body = functools.partial(body, blocks=blocks, early=True)
    compact_scratch = []
    if compact is not None:
        c = -(-m // compact) * compact
        compact_scratch = [
            pltpu.VMEM((h // 128, m, 128), jnp.float32),
            pltpu.VMEM((h // 128, c, 128), jnp.float32),
            pltpu.VMEM((h // _Q_BLOCK, c, 128), jnp.float32),
            pltpu.VMEM((c, 128), jnp.float32),
            pltpu.VMEM((h // 128, c, 128), jnp.float32),
            pltpu.VMEM((m + 8, 128), jnp.int32),
            pltpu.SMEM((m + 8, 128), jnp.int32),
            pltpu.SemaphoreType.DMA(()),
        ]
    replica_scratch = []
    replica_operands = ()
    if replicas:
        body = functools.partial(body, replicas=replicas, local_experts=experts)
        replica_scratch = [
            pltpu.SMEM((slots_total,), jnp.int32),
            pltpu.SMEM((n_ranks * replicas,), jnp.int32),
        ]
        replica_operands = tuple(replica_weights)
    scratch = [
        pltpu.VMEM((nb, h, 2 * w), weight_dtype),
        pltpu.VMEM((nb, w, h), weight_dtype),
        pltpu.VMEM((nb, 1, 2 * w), jnp.float32),
        pltpu.VMEM((nb, 1, h), jnp.float32),
        pltpu.VMEM((h, 2 * i_s), weight_dtype),
        pltpu.VMEM((1, 2 * i_s), jnp.float32),
        pltpu.VMEM((i_s, h), weight_dtype),
        pltpu.VMEM((1, h), jnp.float32),
        pltpu.VMEM((m, h), weight_dtype),
        pltpu.VMEM((h // _Q_BLOCK, m, 128), jnp.float32),
        pltpu.VMEM((m, h) if compact is None else (h // 128, m, 128), jnp.float32),
        pltpu.VMEM(acc_bf16_shape, wire),
        pltpu.VMEM(recv_shape, wire),
        pltpu.VMEM(red_shape, wire),
        pltpu.SMEM((entries,), jnp.int32),
        pltpu.SemaphoreType.DMA((nb, 4 if ib is None else 6)),
        pltpu.SemaphoreType.DMA((4,)),
        pltpu.SemaphoreType.DMA((n_ranks,)),
        pltpu.SemaphoreType.DMA(()),
        pltpu.SemaphoreType.DMA((n_ranks,)),
        pltpu.SemaphoreType.DMA(()),
        pltpu.SemaphoreType.DMA((2,)),
        *compact_scratch,
        *replica_scratch,
        *extra_scratch,
    ]
    # The call declares what it allocates, the two first-matmul results the
    # ring loop keeps live and Mosaic's internal scratch (as plan_weight_ring
    # counts them), not all of VMEM, so XLA can keep this call's output and
    # the next ops' operands in VMEM across it.
    out_shape = jax.ShapeDtypeStruct((out_rows, h), wire)
    vmem_buffers = [s for s in scratch if s.memory_space == pltpu.VMEM]
    vmem_buffers += [out_shape]
    vmem_buffers += [a for a, space in zip(inputs, input_spaces) if space == pltpu.VMEM]
    declared_vmem = min(
        pltpu.get_tpu_info().vmem_capacity_bytes,
        sum(math.prod(b.shape) * jnp.dtype(b.dtype).itemsize for b in vmem_buffers)
        + 2 * m * 2 * w * 4
        + _VMEM_RESERVE,
    )
    return pl.pallas_call(
        body,
        out_shape=out_shape,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(scalars),
            in_specs=[pl.BlockSpec(memory_space=space) for space in input_spaces]
            + [pl.BlockSpec(memory_space=pltpu.HBM)] * (8 + len(replica_operands)),
            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
            scratch_shapes=scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=0,
            vmem_limit_bytes=declared_vmem,
            # Every DMA index is bounded by construction (slot ids come from
            # the compaction over [0, experts), ring slots are taken mod nb,
            # peers from range(n_ranks)) and every semaphore is waited as
            # often as it is signalled; the run-time checks are scalar work
            # in the issue path of every ring transfer.
            disable_bounds_checks=True,
            disable_semaphore_checks=True,
        ),
        name=f"fused_moe_decode{'_rs' if rows else ''}{tag}-e_{experts}-m_{m}-h_{h}"
        f"-i_{i}-is_{i_s}-n_{n_ranks}-buffers_{nb}{f'-ib_{ib}' if ib else ''}"
        f"{clamp}{f'-replicas_{replicas}' if replicas else ''}"
        f"{f'-compact_{compact}' if compact else ''}",
    )(
        *scalars,
        *(
            _in_hbm(a) if space == pltpu.HBM else a
            for a, space in zip(inputs, input_spaces)
        ),
        *map(_in_hbm, (*experts_hbm, *replica_operands, *shared_hbm)),
    )


def _in_hbm(a):
    """Pin an operand the call reads by its own DMAs to HBM: with VMEM left
    over beside the call, XLA would otherwise stage it into VMEM first."""
    return pltpu.with_memory_space_constraint(a, pltpu.HBM)
