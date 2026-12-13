# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""Slab rows of the routes and per-expert route counts by counting, not sorting.

The routing plan's slab order is the stable sort of the routes by expert, so
route ``(t, k)`` of expert ``e`` lands at::

    first[e] + (routes of e from tokens before t) + (routes of e at t before k)

where ``first`` is the exclusive cumsum of the per-expert counts. That is what
the plan's second sort (the inverse permutation of the first) computes, and it
needs no sort: one Pallas pass builds each token's expert incidence row
``[E]`` (bf16, routes per expert), its 256-token block prefix is one MXU
matmul with a strictly lower triangular matrix (counts stay exact: integers
below 2^8 in bf16, sums in f32), and each route reads its entry with a lane
gather. The third term is non-zero only when a token routes twice to one
expert (top-k selection never does); it runs only when the incidence shows it.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_LANES = 128
# Tokens per block: the in-block prefix is one [TB, TB] x [TB, E] matmul.
TOKEN_BLOCK = 256
# Tokens per gather step: [SUB, E] f32 prefix rows in registers.
_SUB = 64
# Low bits of a sort key that hold the route id (expert ids above).
_ROUTE_BITS = 20


def unsupported_reason(tokens: int, topk: int, experts: int) -> str | None:
    if tokens % (2 * TOKEN_BLOCK):
        return f"tokens={tokens} not a multiple of {2 * TOKEN_BLOCK}"
    if experts % _LANES or experts > 256:
        return f"experts={experts} not a multiple of {_LANES} up to 256 (bf16 ids)"
    if not 0 < topk <= _LANES:
        return f"topk={topk} not in (0, {_LANES}]"
    if tokens * topk % (8 * _LANES):
        return f"routes={tokens * topk} not whole [8, {_LANES}] tiles"
    # Incidence entries (<= topk) and block prefixes (< TB * topk) exact in
    # bf16 / f32; slab rows below 2^24 exact in f32; route ids in the key's
    # low _ROUTE_BITS.
    if topk > 256 or tokens * topk >= 1 << _ROUTE_BITS:
        return "route counts beyond exact float arithmetic"
    return None


def _bytes3(x):
    """Base-256 digits (high first) of integers below 2^24 held in f32."""
    hi = jnp.floor(x / 65536)
    mid = jnp.floor((x - 65536 * hi) / 256)
    return hi, mid, x - 65536 * hi - 256 * mid


def _kernel(
    e_ref,
    key_ref,
    xs_ref,
    slab_ref,
    token_ref,
    scale_ref,
    visit_expert_ref,
    visit_start_ref,
    visit_rows_ref,
    n_vis_ref,
    inc_ref,
    hist_ref,
    vis_expert_buf,
    vis_start_buf,
    vis_rows_buf,
    n_vis_buf,
    sems,
    *,
    zero_rows,
):
    tokens, topk = e_ref.shape
    experts = inc_ref.shape[1]
    blocks = tokens // TOKEN_BLOCK
    routes = tokens * topk
    f32, bf16 = jnp.float32, jnp.bfloat16
    # bf16 compares and sums: ids up to E <= 256 and counts up to topk are
    # exact, at half the vregs of int32.
    expert_iota = lax.broadcasted_iota(jnp.int32, (TOKEN_BLOCK, experts), 1)
    expert_iota = expert_iota.astype(bf16)
    ones = jnp.ones((8, TOKEN_BLOCK), bf16)
    one, zero_ = jnp.bfloat16(1), jnp.bfloat16(0)

    def incidence(b, peak):
        rows = pl.ds(pl.multiple_of(b * TOKEN_BLOCK, TOKEN_BLOCK), TOKEN_BLOCK)
        e = e_ref[rows, :].astype(f32).astype(bf16)
        inc = jnp.zeros((TOKEN_BLOCK, experts), bf16)
        # Invalid routes hold expert id E and match no column.
        for k in range(topk):
            inc = inc + jnp.where(e[:, k : k + 1] == expert_iota, one, zero_)
        inc_ref[rows, :] = inc
        hist_ref[pl.ds(b, 1), :] = jnp.dot(ones, inc, preferred_element_type=f32)[:1]
        # Elementwise over whole bf16 tiles; reduced once, after the loop.
        tiles = inc.reshape(TOKEN_BLOCK // 16, 16, experts)
        return jnp.maximum(peak, jnp.max(tiles, axis=0))

    # Unrolled by two (every bucket has an even block count) so the scheduler
    # overlaps one block's compares with the other's matmul and stores.
    peak = lax.fori_loop(0, blocks, incidence, jnp.zeros((16, experts), bf16), unroll=2)
    dup = jnp.max(peak.astype(f32)) > 1

    hist = hist_ref[...]
    counts = jnp.sum(hist[:blocks], axis=0, keepdims=True)
    # Exclusive cumsums over experts as exact bf16 matmuls (counts < 2^16):
    # each expert's first slab row, and its visit's slot among the active.
    upper = (
        lax.broadcasted_iota(jnp.int32, (experts, experts), 0)
        < lax.broadcasted_iota(jnp.int32, (experts, experts), 1)
    ).astype(bf16)
    active = (counts > 0).astype(f32)
    hi = jnp.floor(counts / 256)
    lo = counts - 256 * hi
    sums = jnp.dot(
        jnp.concatenate([hi, lo, active, jnp.zeros((5, experts), f32)]).astype(bf16),
        upper,
        preferred_element_type=f32,
    )
    first = 256 * sums[0:1] + sums[1:2]
    # Visit tables: each active expert's id, first slab row and row count at
    # its slot (the active experts before it), by a one-hot [slot, expert]
    # matmul (bf16 bytes times 0/1: exact); slots past the active count get
    # expert E, row 0, 0 rows. To the SMEM outputs by DMA, behind the slab
    # rows' vector work.
    slots = visit_expert_ref.shape[0]
    lanes = pl.cdiv(slots, _LANES) * _LANES
    slot = lax.broadcasted_iota(jnp.int32, (lanes, experts), 0).astype(f32)
    place = ((slot == sums[2:3]) & (active > 0)).astype(bf16)
    expert_ids = lax.broadcasted_iota(jnp.int32, (1, experts), 1).astype(f32)
    vals = jnp.concatenate(
        [expert_ids, *_bytes3(first), *_bytes3(counts), jnp.zeros((1, experts), f32)]
    ).astype(bf16)
    vis = lax.dot_general(
        vals, place, (((1,), (1,)), ((), ())), preferred_element_type=f32
    )
    n = jnp.sum(active)
    live = lax.broadcasted_iota(jnp.int32, (1, lanes), 1).astype(f32) < n
    tables = (
        jnp.where(live, vis[0:1], experts),
        jnp.where(live, (vis[1:2] * 256 + vis[2:3]) * 256 + vis[3:4], 0),
        jnp.where(live, (vis[4:5] * 256 + vis[5:6]) * 256 + vis[6:7], 0),
        jnp.broadcast_to(n, (1, lanes)),
    )
    outs = (visit_expert_ref, visit_start_ref, visit_rows_ref, n_vis_ref)
    copies = []
    bufs = (vis_expert_buf, vis_start_buf, vis_rows_buf, n_vis_buf)
    for i, (table, buf, out) in enumerate(zip(tables, bufs, outs)):
        buf[...] = table.astype(jnp.int32).reshape(-1)[: out.shape[0]]
        copies.append(pltpu.make_async_copy(buf, out, sems.at[i]))
        copies[-1].start()

    lower = (
        lax.broadcasted_iota(jnp.int32, (TOKEN_BLOCK, TOKEN_BLOCK), 1)
        < lax.broadcasted_iota(jnp.int32, (TOKEN_BLOCK, TOKEN_BLOCK), 0)
    ).astype(bf16)
    halves = experts // _LANES
    route_lane = lax.broadcasted_iota(jnp.int32, (_SUB, topk), 1)
    route_tok = lax.broadcasted_iota(jnp.int32, (_SUB, topk), 0)
    # Every gather step starts at a multiple of _SUB * topk routes; when the
    # zero rows divide that, each step's zero rows are the same.
    steady_zero = _SUB * topk % zero_rows == 0
    zero_step = routes + (route_tok * topk + route_lane) % zero_rows

    def rows_of(b, base):
        start = pl.multiple_of(b * TOKEN_BLOCK, TOKEN_BLOCK)
        inc = inc_ref[pl.ds(start, TOKEN_BLOCK), :]
        for s in range(TOKEN_BLOCK // _SUB):
            rows = pl.ds(start + s * _SUB, _SUB)
            prefix = jnp.dot(
                lower[s * _SUB : (s + 1) * _SUB], inc, preferred_element_type=f32
            )
            at = (prefix + base).astype(jnp.int32)
            e = e_ref[rows, :]
            idx = jnp.pad(e, ((0, 0), (0, _LANES - topk)))
            lane = idx & (_LANES - 1)
            row = jnp.take_along_axis(
                at[:, :_LANES], lane, axis=1, mode="promise_in_bounds"
            )
            for h in range(1, halves):
                got = jnp.take_along_axis(
                    at[:, h * _LANES : (h + 1) * _LANES],
                    lane,
                    axis=1,
                    mode="promise_in_bounds",
                )
                row = jnp.where((idx >> 7) == h, got, row)
            if steady_zero:
                zero = zero_step
            else:
                route = (start + s * _SUB + route_tok) * topk + route_lane
                zero = routes + route % zero_rows
            slab_ref[rows, :] = jnp.where(e == experts, zero, row[:, :topk])
        return base + hist_ref[pl.ds(b, 1), :]

    # Unrolled by four where the block count allows, two for the rest: the
    # steps are latency bound (matmul result, then gathers).
    main = blocks // 4 * 4
    base = lax.fori_loop(0, main, rows_of, first, unroll=4) if main else first
    if main < blocks:
        lax.fori_loop(main, blocks, rows_of, base, unroll=2)

    @pl.when(dup)
    def _():
        # Routes of a token to an expert it already routed to: each comes after
        # the token's earlier ones.
        def block(t, carry):
            rows = pl.ds(pl.multiple_of(t * _SUB, _SUB), _SUB)
            e = e_ref[rows, :]
            extra = jnp.zeros((_SUB, topk), jnp.int32)
            for k in range(topk - 1):
                same = (e[:, k : k + 1] == e) & (route_lane > k)
                extra = extra + same.astype(jnp.int32)
            slab_ref[rows, :] = slab_ref[rows, :] + jnp.where(e == experts, 0, extra)
            return carry

        lax.fori_loop(0, tokens // _SUB, block, 0)

    # Token and activation scale of each slab row, from the sorted keys: the
    # scale by lane gathers from each 128-token row of x_scale in turn.
    shift = topk.bit_length() - 1

    def gather(i, carry):
        rows = pl.ds(pl.multiple_of(i * 8, 8), 8)
        key = key_ref[rows, :] & jnp.uint32((1 << _ROUTE_BITS) - 1)
        order = lax.bitcast_convert_type(key, jnp.int32)
        tok = order >> shift if topk == 1 << shift else order // topk
        token_ref[rows, :] = tok
        lane = tok & (_LANES - 1)
        src_row = tok >> 7
        scale = jnp.zeros((8, _LANES), f32)
        for r in range(xs_ref.shape[0]):
            src = jnp.broadcast_to(xs_ref[pl.ds(r, 1), :], (8, _LANES))
            got = jnp.take_along_axis(src, lane, axis=1, mode="promise_in_bounds")
            scale = jnp.where(src_row == r, got, scale)
        scale_ref[rows, :] = scale
        return carry

    route_rows = routes // _LANES
    lax.fori_loop(0, route_rows // 8, gather, 0)
    for ref in (token_ref, scale_ref):
        tail = ref.shape[0] - route_rows
        ref[pl.ds(route_rows, tail), :] = jnp.zeros((tail, _LANES), ref.dtype)

    for copy in copies:
        copy.wait()


@functools.partial(
    jax.jit,
    static_argnames=("experts", "zero_rows", "token_rows", "scale_rows", "visit_slack"),
)
def routing_tables(
    route_expert,
    sorted_key,
    x_scale,
    *,
    experts: int,
    zero_rows: int,
    token_rows: int,
    scale_rows: int,
    visit_slack: int,
):
    """The one-core expert kernel's routing tables, by counting.

    ``route_expert [T, K]`` int32 holds each route's expert, ``experts`` for
    an invalid route; ``sorted_key [T * K]`` is ``sort_keys(route_expert)``
    sorted (the routes in stable expert order); ``x_scale [T]`` f32 is each
    token's activation scale. A valid route gets its row in the stable
    expert-major order of the valid routes (the plan's sort order); an
    invalid route ``r = t * K + k`` gets ``T * K + r % zero_rows``.

    Returns that ``[T, K]`` int32, the token ``[token_rows]`` int32 and
    scale ``[scale_rows, 128]`` f32 of each slab row (zero past the routes),
    and the visit tables of ``_visit_tables`` (each active expert in order,
    its first slab row and its rows, ``E + visit_slack`` entries each, unused
    entries expert E, row 0, 0 rows; the visit count ``[1]``).
    """
    tokens, topk = route_expert.shape
    routes = tokens * topk
    reason = unsupported_reason(tokens, topk, experts)
    if reason is not None:
        raise ValueError(reason)
    assert token_rows % _LANES == 0 and token_rows >= routes, token_rows
    assert scale_rows * _LANES >= routes, scale_rows
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    table = jax.ShapeDtypeStruct((experts + visit_slack,), jnp.int32)
    slab, row_token, row_scale, *visits = pl.pallas_call(
        functools.partial(_kernel, zero_rows=zero_rows),
        in_specs=[vmem] * 3,
        out_specs=[vmem] * 3 + [smem] * 4,
        out_shape=[
            jax.ShapeDtypeStruct((tokens, topk), jnp.int32),
            jax.ShapeDtypeStruct((token_rows // _LANES, _LANES), jnp.int32),
            jax.ShapeDtypeStruct((scale_rows, _LANES), jnp.float32),
            table,
            table,
            table,
            jax.ShapeDtypeStruct((1,), jnp.int32),
        ],
        scratch_shapes=[
            pltpu.VMEM((tokens, experts), jnp.bfloat16),
            pltpu.VMEM((pl.cdiv(tokens // TOKEN_BLOCK, 8) * 8, experts), jnp.float32),
            *[pltpu.VMEM((experts + visit_slack,), jnp.int32)] * 3,
            pltpu.VMEM((1,), jnp.int32),
            pltpu.SemaphoreType.DMA((4,)),
        ],
        name="moe_slab_rows",
    )(route_expert, sorted_key.reshape(-1, _LANES), x_scale.reshape(-1, _LANES))
    return (slab, row_token.reshape(-1), row_scale, *visits)


def sort_keys(route_expert):
    """``(expert << _ROUTE_BITS) | route`` per route ``[T * K]`` uint32: the
    route id breaks ties, so an unstable sort of the keys is the stable
    expert order."""
    routes = route_expert.size
    route = jnp.arange(routes, dtype=jnp.uint32)
    return (route_expert.reshape(-1).astype(jnp.uint32) << _ROUTE_BITS) | route
