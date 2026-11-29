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
"""Serving layer for the fused expert-parallel MoE kernel.

q38jax: the baseline's adaptive_fused_moe shard_map body (local_fn) as a
function called inside the caller's shard_map, FP8 format only, singleton
token-replica groups (sequence-parallel input), identity mesh order, no
Pallas plan/gather (Q38MM_MOE_PL_GATHER off in the job).
"""

import dataclasses
import functools
import os
from typing import cast

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from q38jax.baseline_kernels.moe.host import (
    HIDDEN_LANE_BLOCK,
    MAX_ROUTING_BLOCK,
    ROWBLK,
    GatheredPairs,
    ShardRoutingTables,
    WeightFormat,
    _lookup_per_pair,
    _rank_within_block,
    act_scale_slab_rows,
    align_up,
    arrival_mirror_rows,
    build_routing_tables_sharded,
    interpret_params,
    expert_visit_list,
    local_slab_rows,
    pair_block_hist,
    pow2_shift,
    ragged_stride_bound,
    routing_block,
    shard_count_vector,
    shard_expert_slabs,
    shard_push_tables_in_rows,
    shard_transport_tables_in_blocks,
    token_gather_window_rows,
)
from q38jax.baseline_kernels.moe.kernel import (
    FP8_PER_WORD,
    _quant_apply,
    _row_scale,
    _store_dense_rows,
    build_combine_kernel,
    build_fused_ep_moe_kernel,
    COMBINE_MIN_TOKENS,
    combine_step_tokens,
    rowquant_fp8,
)
from q38jax.baseline_kernels.moe.router_ops import pallas_select
from q38jax.env import env_choice
from q38jax.layout import DIAG_XOR, moe_diag
from q38jax.moe_combine import SharedTail, vmem_combine
from q38jax.moe_dispatch import assemble_slab, sort_by_slot


def _combine_arrivals(
    arrivals, arrival_scales, pos, mirror_pos, topk_weights, out_dtype, hidden=None,
    shared: SharedTail | None = None,
):
    """_combine_arrivals_routed, plus the shared tail when given (see SharedTail)."""
    routed = _combine_arrivals_routed(arrivals, arrival_scales, pos, mirror_pos, topk_weights,
                                      out_dtype, hidden)
    if shared is None:
        return routed
    w2 = shared.w2[shared.layer]
    tail = jnp.dot(shared.h, w2, preferred_element_type=jnp.float32) * shared.gate[:, None]
    return (routed.astype(jnp.float32) + tail).astype(out_dtype)


def _combine_arrivals_routed(
    arrivals, arrival_scales, pos, mirror_pos, topk_weights, out_dtype, hidden=None
):
    """Combine arrivals [rows, lane blocks, 128] into [t_local, hidden].

    Two tables index two different objects, so each owns its own clamp.
    `pos` is the arrival ROW: a row of `arrivals`, and on the kernel path
    below it is a DMA address. `mirror_pos` is a position in the wire's scale
    mirror, which is [sublanes, tile_m] because a transport can only address
    the mirror a sublane at a time and a sublane holds tile_m f32 whatever is
    written in it -- so a whole source TILE's scales are one sublane and the
    mirror position is NOT the arrival row.

    Where the kernel path applies (kernel.combine_step_tokens) the row gather
    and the weighted sum are one Mosaic call: XLA answers `arrivals[rows]`
    with a SparseCore gather whose output is in HBM at any size, so the rows
    are written out and read straight back before the sum sees them.
    Below COMBINE_MIN_TOKENS local tokens (small test chunks) the fused XLA epilogue
    below is the deliberate path; any other shape the kernel cannot step raises.

    Both paths fold the arrival row's scale and the router weight into one
    coefficient over K * t_local values, so each of the K * t_local * hidden
    elements is multiplied once rather than twice.
    """
    t_local, topk = pos.shape
    dense_words = 0
    if arrivals.ndim == 2:  # dense wire: a row is hidden / 512 u32 rows of 128 lanes
        lanes = arrivals.shape[1]
        dense_words = hidden // (4 * lanes)
        recv_rows, lane_blocks = arrivals.shape[0] // dense_words, 4 * dense_words
    else:
        recv_rows, lane_blocks, lanes = arrivals.shape
    scale_rows, scale_lanes = arrival_scales.shape  # flat position, any row grouping
    hidden = lane_blocks * lanes
    # A gather clamps an out-of-range index to the last one; a DMA does not,
    # and a sublane index clamped on its own would pair the last sublane with
    # the wrong lane. Neither position is ever negative.
    rows = jnp.minimum(pos, recv_rows - 1)
    shift = pow2_shift(scale_lanes, "the mirror's lane count")
    scl = jnp.minimum(mirror_pos, scale_rows * scale_lanes - 1)
    row_scales = arrival_scales[jnp.right_shift(scl, shift), scl & (scale_lanes - 1)]
    coef = row_scales * topk_weights.astype(jnp.float32)
    use_kernel = combine_step_tokens(t_local) > 0
    if not use_kernel and t_local >= COMBINE_MIN_TOKENS:
        raise ValueError(f"t_local {t_local}: the combine kernel needs a multiple of 256")
    if use_kernel:
        combine = build_combine_kernel(
            t_local=t_local,
            topk=topk,
            hidden=hidden,
            lane_blocks=lane_blocks,
            wire_dtype=jnp.float8_e4m3fn if dense_words else arrivals.dtype,
            out_dtype=out_dtype,
            dense_words=dense_words,
        )
        return combine(arrivals, coef, rows)
    if dense_words:
        arrivals = (
            lax.bitcast_convert_type(
                arrivals.reshape(recv_rows, dense_words, lanes), jnp.float8_e4m3fn
            )
            .transpose(0, 1, 3, 2)
            .reshape(recv_rows, lane_blocks, lanes)
        )
    rows_fp8 = arrivals[pos.T.reshape(-1)]  # f8 [K*t, lane blocks, 128]
    coef_k = coef.T.reshape(-1)  # k-major [K*t_local]
    terms = []
    for k in range(topk):
        slot_rows = lax.slice(
            rows_fp8, (k * t_local, 0, 0), ((k + 1) * t_local, lane_blocks, lanes)
        )
        slot_coef = lax.slice(coef_k, (k * t_local,), ((k + 1) * t_local,))
        terms.append(slot_rows.astype(jnp.float32) * slot_coef[:, None, None])
    return cast(jax.Array, sum(terms)).astype(out_dtype).reshape(t_local, hidden)


QUANT_ROWS = 256


def _amax_bits(amax: jax.Array) -> jax.Array:
    """The 16 bits of a bf16 row max (as i32): the row scale is _row_scale of it."""
    return jnp.right_shift(lax.bitcast_convert_type(amax.astype(jnp.float32), jnp.int32), 16)


def _scale_of_amax_bits(bits: jax.Array) -> jax.Array:
    """_row_scale's scale from _amax_bits (bf16 -> f32 is a 16-bit shift)."""
    return _row_scale(lax.bitcast_convert_type(jnp.left_shift(bits, 16), jnp.float32))[0]


def quant_dense_tile(x: jax.Array, q_ref, a_ref, words: int) -> None:
    """In-kernel: bf16 rows x [n, hidden] -> dense wire rows q_ref [n * words, 128] and their
    _amax_bits a_ref [n, 1] (n a multiple of 32)."""
    amax = jnp.max(jnp.abs(x), axis=-1, keepdims=True)
    _, sinv, usable = _row_scale(amax)
    _store_dense_rows(q_ref, _quant_apply(x, sinv.astype(x.dtype), usable), x.shape[0], words)
    a_ref[...] = _amax_bits(amax)


def _quant_dense_kernel(x_ref, q_ref, a_ref, *, words):
    quant_dense_tile(x_ref[...], q_ref, a_ref, words)


def quant_dense_rows(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """rowquant_fp8 written straight into the dense u32 wire layout.

    x [t, hidden] bf16 -> (u32 [t * hidden / 512, 128] wire rows, i32 [t, 1] _amax_bits).
    """
    t, hidden = x.shape
    words = hidden // (FP8_PER_WORD * HIDDEN_LANE_BLOCK)
    rows = min(QUANT_ROWS, t)
    if t % rows or rows % 32 or hidden % (FP8_PER_WORD * HIDDEN_LANE_BLOCK):
        raise ValueError(f"quant_dense_rows: x {x.shape}")
    return pl.pallas_call(
        functools.partial(_quant_dense_kernel, words=words),
        grid=(t // rows,),
        in_specs=[pl.BlockSpec((rows, hidden), lambda i: (i, 0))],
        out_specs=[
            pl.BlockSpec((rows * words, HIDDEN_LANE_BLOCK), lambda i: (i, 0)),
            pl.BlockSpec((rows, 1), lambda i: (i, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((t * words, HIDDEN_LANE_BLOCK), jnp.uint32),
            jax.ShapeDtypeStruct((t, 1), jnp.int32),
        ],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        name="moe_quant_dense",
        interpret=interpret_params(),
    )(x.astype(jnp.bfloat16))


def _unpack_slab_kernel(p_ref, t_ref, s_ref, *, tok_bits, t_max):
    rows = p_ref.shape[0]
    p = p_ref[...]
    t_ref[...] = jnp.zeros(t_ref.shape, jnp.int32)
    s_ref[...] = jnp.zeros(s_ref.shape, jnp.float32)
    t_ref[:rows, :] = jnp.clip(p & ((1 << tok_bits) - 1), 0, t_max)
    s_ref[:rows, :] = _scale_of_amax_bits(jnp.right_shift(p, tok_bits))


def unpack_slab(packed: jax.Array, *, tok_bits: int, n_tokens: int, tok_rows: int,
                scale_rows: int, pallas: bool) -> tuple[jax.Array, jax.Array]:
    """Slab rows of packed (amax bits << tok_bits | token) -> (token gather [tok_rows * 128],
    f32 row scales [scale_rows, 128]); rows past the slab are 0. pallas: the scale is
    recomputed by the same Mosaic _row_scale the dense quantize ran (XLA's otherwise)."""
    rows = packed.shape[0] // HIDDEN_LANE_BLOCK
    p = packed.reshape(rows, HIDDEN_LANE_BLOCK)
    if not pallas:
        tok = jnp.clip(p & ((1 << tok_bits) - 1), 0, n_tokens - 1)
        scale = _scale_of_amax_bits(jnp.right_shift(p, tok_bits))
        return (jnp.pad(tok, ((0, tok_rows - rows), (0, 0))).reshape(-1),
                jnp.pad(scale, ((0, scale_rows - rows), (0, 0))))
    tok, scale = pl.pallas_call(
        functools.partial(_unpack_slab_kernel, tok_bits=tok_bits, t_max=n_tokens - 1),
        out_shape=[
            jax.ShapeDtypeStruct((tok_rows, HIDDEN_LANE_BLOCK), jnp.int32),
            jax.ShapeDtypeStruct((scale_rows, HIDDEN_LANE_BLOCK), jnp.float32),
        ],
        name="moe_unpack_slab",
        interpret=interpret_params(),
    )(p)
    return tok.reshape(-1), scale


XCHG_COLLECTIVE_ID = 4  # barrier semaphore of tc_all_gather (MoE kernels 0, GDN 3)


def _xchg_kernel(me_ref, x_ref, o_ref, send, recv):
    me, nd = me_ref[0], o_ref.shape[0]
    dev = lambda d: dict(device_id=(d,), device_id_type=pl.DeviceIdType.MESH)
    barrier = pltpu.get_barrier_semaphore()
    for i in range(nd):
        pl.semaphore_signal(barrier, inc=1, **dev(jnp.int32(i)))
    pl.semaphore_wait(barrier, nd)
    push = lambda i: pltpu.make_async_remote_copy(x_ref, o_ref.at[pl.ds(me, 1)], send, recv,
                                                  **dev(jnp.int32(i)))
    for i in range(nd):
        @pl.when(i != me)
        def _():
            push(i).start()
    o_ref[pl.ds(me, 1), :] = x_ref[...]
    for i in range(nd):
        @pl.when(i != me)
        def _():
            push(i).wait_send()
    for _ in range(nd - 1):
        push(0).wait_recv()


def tc_all_gather(x: jax.Array, me: jax.Array, ep: int) -> jax.Array:
    """all_gather of a small i32 row over the mesh axis by TensorCore remote DMA ([W] -> [ep, W]),
    keeping it off the SparseCore queue the wire all-gather waits in."""
    w = x.shape[0]
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        _xchg_kernel,
        in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM), vmem],
        out_specs=vmem,
        out_shape=jax.ShapeDtypeStruct((ep, w), jnp.int32),
        scratch_shapes=[pltpu.SemaphoreType.DMA, pltpu.SemaphoreType.DMA],
        compiler_params=pltpu.CompilerParams(collective_id=XCHG_COLLECTIVE_ID),
        name="moe_xchg",
        interpret=interpret_params(),
    )(jnp.asarray(me, jnp.int32).reshape(1), x.reshape(1, w))


def _exchange_layout(t_local, topk, e_total, quantized):
    """(scale offset, count offset, width) of the flat routing payload.

    ONE all-gather carries everything the other shards need to know about
    this shard's tokens: the selections, each pair's packed slab row
    (unpack_slab), and the per-expert pair counts the routing plan exchanges. The
    plan's own count collective disappears into this one, and the selections
    arrive already flat -- the pair grid the plan reads is a reshape of the
    gathered payload rather than a [T, topk] array whose 10 live lanes sit in
    a 128-lane tile.

    Section starts are lane-block aligned so every unpack slice is a view.
    """
    idx = align_up(t_local * topk, HIDDEN_LANE_BLOCK)
    scale = align_up(t_local, HIDDEN_LANE_BLOCK) if quantized else 0  # one packed word per token
    return idx, idx + scale, idx + scale + e_total


def _pack_routing_exchange(pairs, scale_bits, counts, layout):
    """The flat i32 payload: pairs [t*K], packed token words [t], counts [E].

    The router weight stays local: the destination combine applies it in f32
    from its own copy, so the wire never carries it.
    """
    scale_at, count_at, _ = layout
    parts = [pairs, jnp.zeros((scale_at - pairs.size,), jnp.int32)]
    if scale_bits is not None:
        parts += [
            scale_bits,
            jnp.zeros((count_at - scale_at - scale_bits.size,), jnp.int32),
        ]
    parts.append(counts)
    return jnp.concatenate([p for p in parts if p.size])


def _unpack_routing_exchange(exchange, layout, t_local, topk, e_total):
    """Inverse of _pack_routing_exchange over the gathered [ep, width] rows.

    Returns the gathered pairs [ep, t*K], the packed token words [ep, t] (None where the
    payload has none) and the [ep, e_total] count table.
    """
    scale_at, count_at, _ = layout
    ep = exchange.shape[0]
    pairs = lax.slice(exchange, (0, 0), (ep, t_local * topk))
    scale_bits = (
        None
        if scale_at == count_at
        else lax.slice(exchange, (0, scale_at), (ep, scale_at + t_local))
    )
    counts = lax.slice(exchange, (0, count_at), (ep, count_at + e_total))
    return pairs, scale_bits, counts


def _exclusive_cumsum(m):
    """Exclusive prefix sum down axis 0 of 0/1 i32 m [N, S]: a strict-lower-triangle matmul per
    128 rows (f32-exact below 2**24) plus a short cumsum of the block totals."""
    n, s = m.shape
    pad = -n % 128
    b = jnp.pad(m, ((0, pad), (0, 0))).reshape(-1, 128, s).astype(jnp.bfloat16)
    i = jnp.arange(128)
    tri = (i[:, None] > i[None, :]).astype(jnp.bfloat16)
    within = jnp.einsum("ik,bks->bis", tri, b, preferred_element_type=jnp.float32)
    tot = b.astype(jnp.float32).sum(axis=1)
    blk = jnp.cumsum(tot, axis=0) - tot
    return (within + blk[:, None, :]).astype(jnp.int32).reshape(-1, s)[:n]


def balanced_slots(pairs, counts, *, e_total, ep, replicas):
    """Exact per-device balance inside each replica group of `replicas` devices.

    Group g (devices g*R .. g*R+R-1) holds experts [g*span, (g+1)*span) on every device
    (span = R * e_total / ep). Its rows, ordered by (expert, gathered pair position), are cut
    into R contiguous ranges of floor/ceil(n_g / R) rows; range j computes on device g*R + j,
    in slot e - g*span.
    So at most R - 1 experts per group are split, and each device keeps a contiguous run of
    experts. pairs [ep, n] real expert ids (gathered, device-major), counts
    [ep, e_total] per-source rows. Returns slot ids [ep, n] in [0, ep*span) and the per-source
    slot counts [ep, ep*span].
    """
    r = replicas
    span = e_total // ep * r
    ng = ep // r
    c = counts.sum(axis=0)
    cg = c.reshape(ng, span)
    start = (jnp.cumsum(cg, axis=1) - cg).reshape(e_total)  # group rank of e's first row
    n_g = cg.sum(axis=1)
    cut = (jnp.arange(r + 1)[None, :] * n_g[:, None] + r - 1) // r  # [ng, R+1]: range j = [cut_j, cut_j+1)
    grp = jnp.arange(e_total) // span
    # Range j of expert e in within-expert ranks; source d holds ranks [lo_d, lo_d + counts[d, e]).
    a = jnp.clip(cut[grp] - start[:, None], 0, c[:, None])  # [E, R+1]
    lo = jnp.cumsum(counts, axis=0) - counts
    hi = lo + counts
    per = jnp.maximum(
        0, jnp.minimum(hi[..., None], a[None, :, 1:]) - jnp.maximum(lo[..., None], a[None, :, :-1])
    )  # [ep, E, R]
    slot_counts = per.reshape(ep, ng, span, r).transpose(0, 1, 3, 2).reshape(ep, ep * span)

    # Per (group, inner cut b): the expert s_b holding group rank cut_b and the within-expert
    # rank tau_b where range b starts. A pair (e, rank) is in range sum_b [e > s_b or
    # (e == s_b and rank >= tau_b)]: elementwise over the [N, ng*(R-1)] cut grid, no gathers.
    inner = cut[:, 1:r]  # [ng, R-1]
    st = start.reshape(ng, span)
    has = (st[:, None, :] <= inner[..., None]) & (cg[:, None, :] > 0)
    ids = jnp.arange(e_total).reshape(ng, 1, span)
    split = jnp.where(has, ids, -1).max(axis=-1)  # [ng, R-1]; -1: empty group (no pairs)
    s_start = jnp.where(has, st[:, None, :], 0).max(axis=-1)
    split, tau = split.reshape(-1), (inner - s_start).reshape(-1)
    flat = pairs.reshape(-1)
    m = (flat[:, None] == split[None, :]).astype(jnp.int32)  # [N, S]
    rank = (m * _exclusive_cumsum(m)).max(axis=1, keepdims=True)  # within-expert rank on a cut
    g = jnp.right_shift(flat, pow2_shift(span, "experts per replica group"))
    in_group = g[:, None] == (jnp.arange(ng * (r - 1)) // (r - 1))[None, :]
    past = (flat[:, None] > split[None, :]) | ((m > 0) & (rank >= tau[None, :]))
    j = (in_group & past).sum(axis=1).astype(jnp.int32)
    slots = flat + (g * (r - 1) + j) * span
    return slots.reshape(pairs.shape), slot_counts


def _diag_dev(src, e, g, diag):
    """Device that computes expert e's picks from source device src under diag copies: the copy on
    src's chip, else (both one hop away) the one e's parity names; experts past diag stay home."""
    home = e // g
    mate = jnp.bitwise_xor(home, DIAG_XOR)
    chip = lambda d: jnp.right_shift(d, 1)  # noqa: E731
    near = jnp.where(chip(src) == chip(home), home,
                     jnp.where((chip(src) == chip(mate)) | (e % 2 == 1), mate, home))
    return jnp.where(e % g < diag, near, home)


def _mate_rows(x):
    """x [..., ep, n] with row d replaced by row d ^ DIAG_XOR: the chip order reversed (a flip,
    not a gather), cores kept."""
    ep = x.shape[-2]
    if ep != 8 or DIAG_XOR != 6:
        raise ValueError(f"diag copies assume 8 devices, 2 per chip, DIAG_XOR 6 (got {ep})")
    y = jnp.flip(x.reshape(*x.shape[:-2], ep // 2, 2, x.shape[-1]), axis=-3)
    return y.reshape(x.shape)


def _diag_columns(x, src, ep, diag):
    """Per-expert columns x [..., E] -> per-slot columns [..., E + ep * diag] (layout.mirror_experts'
    diag slots): each count lands on the slot that computes it. src broadcasts against
    [..., ep, E / ep]."""
    e_total = x.shape[-1]
    g = e_total // ep
    e = jnp.arange(e_total, dtype=jnp.int32).reshape(ep, g)
    xr = x.reshape(*x.shape[:-1], ep, g)
    d = jnp.arange(ep, dtype=jnp.int32)[:, None]
    own = jnp.where(_diag_dev(src, e, g, diag) == d, xr, 0)
    em = _mate_rows(e)[:, :diag]
    mate = jnp.where(_diag_dev(src, em, g, diag) == d, _mate_rows(xr)[..., :diag], 0)
    return jnp.concatenate([own, mate], -1).reshape(*x.shape[:-1], ep * (g + diag))


def nearest_slots(pairs, src, *, e_total, ep, diag):
    """Slot ids of picks pairs made on source device src (broadcasting) under diag copies
    (layout.moe_diag()), in [0, e_total + ep * diag)."""
    g = e_total // ep
    dev = _diag_dev(src, pairs, g, diag)
    return dev * (g + diag) + jnp.where(dev == pairs // g, 0, g) + pairs % g


def _probe_route(mode, me, t_local, topk, e_total, ep):
    """[t_local, topk] expert ids of a timing probe (Q38JAX_MOE_PROBE_ROUTE):
    conc: every token picks the same topk experts (devices k % ep);
    conc_bal: devices balanced, but each device's rows on 2 experts;
    dev0 / chip0: half of each token's picks on device 0's (chip 0's) experts, spread over them;
    rest spread over the other experts."""
    g = e_total // ep
    t = (me * t_local + jnp.arange(t_local, dtype=jnp.int32))[:, None]
    k = jnp.arange(topk, dtype=jnp.int32)[None, :]
    if mode == "conc":
        return jnp.broadcast_to((k % ep) * g + k // ep, (t_local, topk))
    if mode == "conc_bal":
        return ((k + t) % ep) * g + k // ep
    if mode in ("dev0", "chip0"):
        hot = g if mode == "dev0" else 2 * g
        half = topk // 2
        i = t * half + k
        return jnp.where(k < half, i % hot, hot + i % (e_total - hot))
    raise ValueError(f"Q38JAX_MOE_PROBE_ROUTE={mode}: conc, conc_bal, dev0 or chip0")


# Local tokens at or above which the activation all-gather is enqueued ahead
# of the slab scatter (baseline measurement, two scatters then). Measured, not chosen: +2.80% at t_local 2048 and
# -0.01 / -7.81 / -1.92 / -1.94% at 1024 / 256 / 64 / 32, because the scatters
# lose ~90 us of cover to buy a ~129 us hoist and only the largest shape's
# plan is long enough to pay for it.
AGQ_MIN_LOCAL_TOKENS = 1024


def _env_on(name, default):
    """Job knobs, read at trace time (the job set both to 1)."""
    return os.environ.get(name, default) == "1"


def gather_wire(q_rows: jax.Array, axis_name: str, ep: int) -> jax.Array:
    """All-gather wire rows over axis_name, shard-major."""
    if _env_on("MOE_ADAPTIVE_AG_LEAD_AXIS", "1"):
        # Gathered over a new leading axis, XLA lands the rows in the
        # row-major layout the kernel reads; tiled on the token axis it
        # gathers in {2,0,1} and relayouts the whole block afterwards.
        return lax.all_gather(q_rows[None], axis_name, axis=0, tiled=True).reshape(
            ep * q_rows.shape[0], *q_rows.shape[1:]
        )
    return lax.all_gather(q_rows, axis_name, axis=0, tiled=True)


def dense_wire() -> bool:
    """Q38JAX_MOE_DENSE: dense u32 wire rows (default on)."""
    return _env_on("Q38JAX_MOE_DENSE", "1")


def _routing_plan(local_blocks: jax.Array, block_hist: jax.Array, rows_by_dest: jax.Array,
                  expert_blocks: jax.Array | None, *, me: jax.Array, e_slots: int, ep: int,
                  t_local: int, topk: int, block: int, capacity: int,
                  ragged_stride: int) -> ShardRoutingTables:
    gathered = GatheredPairs(
        expert_blocks=expert_blocks,
        local_blocks=local_blocks,
        block_hist=block_hist,
        rows_by_dest=rows_by_dest,
        n_tokens=ep * t_local,
        topk=topk,
    )
    return build_routing_tables_sharded(
        None, me, gathered=gathered, e_total=e_slots, ep=ep, t_local=t_local,
        block=block, tile_m=capacity, shard_stride=ragged_stride,
    )


def _slot_order(local_blocks: jax.Array, block_hist: jax.Array, block: int) -> jax.Array:
    """Each local pair's place [n_blocks, block] in (slot, token) order: the plan's own block
    offsets and in-block ranks (shared with its arrival rows), plus the slot's start."""
    tot = block_hist.sum(axis=0)
    table = (jnp.cumsum(block_hist, axis=0) - block_hist) + (jnp.cumsum(tot) - tot)
    bins = jnp.arange(block_hist.shape[1], dtype=jnp.int32)
    return _lookup_per_pair(table, local_blocks, bins) + _rank_within_block(local_blocks, block)


def _slab_by_sorted_lists(topk_idx: jax.Array, packed_l: jax.Array, hist_e: jax.Array,
                          counts_l: jax.Array, *, diag: int, me: jax.Array, e_total: int,
                          e_slots: int, ep: int, t_local: int, topk: int, block: int,
                          capacity: int, ragged_stride: int
                          ) -> tuple[ShardRoutingTables, jax.Array]:
    """(routing plan, packed slab rows) from slot-sorted packed words exchanged with the routing
    counts (moe_dispatch): no gathered pairs, no scatter."""
    g_local = e_slots // ep
    slots = nearest_slots(topk_idx, me, e_total=e_total, ep=ep, diag=diag) if diag else topk_idx
    local_blocks = slots.reshape(t_local * topk // block, block)
    block_hist = _diag_columns(hist_e, me, ep, diag) if diag else hist_e
    n_pairs = align_up(t_local * topk, HIDDEN_LANE_BLOCK)
    sorted_l = sort_by_slot(_slot_order(local_blocks, block_hist, block).reshape(-1), packed_l,
                            n_pairs)
    cw = align_up(e_total, HIDDEN_LANE_BLOCK)
    exchange = tc_all_gather(
        jnp.concatenate([sorted_l, counts_l, jnp.zeros((cw - e_total,), jnp.int32)]), me, ep)
    rows_by_dest = lax.slice(exchange, (0, n_pairs), (ep, n_pairs + e_total))
    if diag:
        rows_by_dest = _diag_columns(rows_by_dest, jnp.arange(ep, dtype=jnp.int32)[:, None, None],
                                     ep, diag)
    routing = _routing_plan(local_blocks, block_hist, rows_by_dest, None, me=me, e_slots=e_slots,
                            ep=ep, t_local=t_local, topk=topk, block=block, capacity=capacity,
                            ragged_stride=ragged_stride)
    # Run (local slot g, source d): source d's list from its slot offset, to the run's slab row.
    first = me * g_local
    off = jnp.cumsum(rows_by_dest.T, axis=0) - rows_by_dest.T  # [e_slots, ep]: list offsets
    mine = lambda a: lax.dynamic_slice_in_dim(a, first, g_local, 0)  # noqa: E731
    src = mine(off) + jnp.arange(ep, dtype=jnp.int32)[None, :] * exchange.shape[1]
    dst = mine(routing.expert_base)[:, None] - me * ragged_stride + mine(routing.run_start_aligned)
    cnt = mine(routing.run_rows)
    packed = assemble_slab(exchange.reshape(-1, HIDDEN_LANE_BLOCK), src.reshape(-1),
                           dst.reshape(-1), cnt.reshape(-1), ragged_stride)
    return routing, packed


def _slab_by_scatter(topk_idx: jax.Array, packed_l: jax.Array, counts_l: jax.Array,
                     q_g: jax.Array, *, replicas: int, me: jax.Array, e_total: int, e_slots: int,
                     ep: int, t_local: int, topk: int, block: int, capacity: int,
                     ragged_stride: int) -> tuple[ShardRoutingTables, jax.Array]:
    """(routing plan, packed slab rows) for replica groups: gathered pairs, balanced_slots and a
    slab scatter (SparseCore, after the wire all-gather)."""
    T = ep * t_local
    local_blocks = topk_idx.reshape(t_local * topk // block, block)
    layout = _exchange_layout(t_local, topk, e_total, True)
    payload = _pack_routing_exchange(local_blocks.reshape(-1), packed_l, counts_l, layout)
    exchange = tc_all_gather(payload, me, ep)
    pairs_g, packed_g, rows_by_dest = _unpack_routing_exchange(
        exchange, layout, t_local, topk, e_total
    )
    if not _env_on("Q38JAX_MOE_BALANCE", "1"):
        # Diagnostic control: mirrored slots, but every expert computes on its home device.
        span = e_total // ep * replicas
        home = (pairs_g % span) // (e_total // ep)
        pairs_g = pairs_g + ((pairs_g // span) * (replicas - 1) + home) * span
        rows_by_dest = jax.vmap(lambda p: jnp.zeros((e_slots,), jnp.int32).at[p].add(1))(pairs_g)
    else:
        pairs_g, rows_by_dest = balanced_slots(
            pairs_g, rows_by_dest, e_total=e_total, ep=ep, replicas=replicas
        )
    local_blocks = lax.dynamic_slice_in_dim(pairs_g, me, 1, 0).reshape(local_blocks.shape)
    routing = _routing_plan(local_blocks, pair_block_hist(local_blocks, e_slots), rows_by_dest,
                            pairs_g.reshape(T * topk // block, block), me=me, e_slots=e_slots,
                            ep=ep, t_local=t_local, topk=topk, block=block, capacity=capacity,
                            ragged_stride=ragged_stride)
    slab_row = local_slab_rows(routing, me, shard_stride=ragged_stride)
    if t_local >= AGQ_MIN_LOCAL_TOKENS:
        slab_row, q_g = lax.optimization_barrier((slab_row, q_g))
    packed = jnp.zeros((ragged_stride,), jnp.int32).at[slab_row].add(
        jnp.repeat(cast(jax.Array, packed_g), topk, axis=1).reshape(-1), mode="drop")
    return routing, packed


def fused_moe_local(x_l, gate_l, w1, w2, w1_scale, w2_scale, *, me, axis_name, ep, topk,
                    renormalize=True, capacity=128, layer=None,
                    wire: tuple[jax.Array, jax.Array] | None = None,
                    shared: SharedTail | None = None):
    """One shard's routed MoE: route, dispatch, fused expert kernel, combine.

    Called inside a shard_map over axis_name. x_l [t_local, hidden] bf16, gate_l [t_local, E]
    f32 router logits. FP8 per-output-channel weights: w1 [G, hidden, 2 * inter],
    w2 [G, inter, hidden], w1_scale [G, 2 * inter], w2_scale [G, hidden]; with layer given,
    each carries a leading layer axis and layer selects it inside the kernel.
    me: this shard's index (i32 scalar). wire: (gather_wire of quant_dense_rows(x_l)'s rows,
    its row scales), when the caller ran them early (dense wire only). shared: the shared
    expert's tail, added to the output (SharedTail).
    Returns [t_local, hidden] in x_l.dtype.
    With G = R * E / ep slots (layout.mirror_experts), each group of R devices holds the same
    experts and balanced_slots splits the group's rows evenly between them.
    """
    stacked = layer is not None
    wi = 1 if stacked else 0
    dense = dense_wire()
    # One 256-row tile covers a balanced expert (~160 rows) instead of 128 + a tail tile.
    capacity = int(os.environ.get("Q38JAX_MOE_CAP", "256" if dense else str(capacity)))
    t_local, hidden = x_l.shape
    g_local = w1.shape[wi]  # local weight slots
    e_total = gate_l.shape[1]
    e_slots = g_local * ep
    diag = moe_diag()
    replicas = 1 if diag else e_slots // e_total
    if ((e_slots != e_total + ep * diag) if diag else (e_slots % e_total or ep % replicas)
            or gate_l.shape[0] != t_local):
        raise ValueError(f"gating {gate_l.shape}, {g_local} slots x {ep} shards, diag {diag}")
    inter = w1.shape[wi + 2] // 2
    if t_local % 8:
        raise ValueError(f"t_local {t_local} must be a multiple of 8")
    T = ep * t_local
    ragged_stride = ragged_stride_bound(T, topk, e_slots, capacity)
    block = routing_block(t_local, topk)
    kfn = build_fused_ep_moe_kernel(
        g_local=g_local,
        capacity=capacity,
        hidden=hidden,
        inter=inter,
        ep=ep,
        ragged_rows_alloc=ragged_stride,
        weight_format=WeightFormat.FP8,
        rhs_qb=512,
        act_fn="silu",
        has_w1_bias=False,
        has_w2_bias=False,
        stacked_layers=stacked,
        expert_replicas=replicas,
        push_mode=os.environ.get("Q38JAX_MOE_PUSH", "auto"),
        early_push=_env_on("Q38JAX_MOE_EARLY_PUSH", "1"),
        dense_wire=dense,
    )
    ax = axis_name
    rank_l = jnp.asarray(me, jnp.int32).reshape(1, 1)

    if wire is not None:
        if not dense:
            raise ValueError("wire rows are the dense wire's (Q38JAX_MOE_DENSE=1)")
        q_g, amax_l = wire
    else:
        if dense:
            q_rows, amax_l = quant_dense_rows(x_l)
        else:
            xb = x_l.astype(jnp.bfloat16)
            q_l, _ = rowquant_fp8(xb)
            amax_l = _amax_bits(jnp.max(jnp.abs(xb), axis=-1, keepdims=True))
            q_rows = q_l.reshape(t_local, hidden // HIDDEN_LANE_BLOCK, HIDDEN_LANE_BLOCK)
        q_g = gather_wire(q_rows, ax, ep)
    # A slab row carries its pair's (amax bits << tok_bits | token): the token gather and the
    # scale slab in one word.
    tok_bits = max((T - 1).bit_length(), 1)
    if tok_bits + 16 > 31:
        raise ValueError(f"{T} tokens: packed slab rows need T <= 2**15")

    scores = jax.nn.softmax(gate_l, axis=-1)
    select_rows = MAX_ROUTING_BLOCK
    while t_local % select_rows:
        select_rows //= 2
    topk_weights, topk_idx, expert_counts = pallas_select(
        scores, topk=topk, block_rows=select_rows, counts=True)
    probe = os.environ.get("Q38JAX_MOE_PROBE_ROUTE", "")
    if probe:  # timing probe only (wrong output): a fixed routing shape replaces the router's
        topk_idx = _probe_route(probe, me, t_local, topk, e_total, ep).astype(topk_idx.dtype)
        expert_counts = None
    # A row of scores carrying no real value routes nowhere (see the baseline).
    row_routes = jnp.any(jnp.isfinite(scores), axis=-1, keepdims=True)
    if renormalize:
        denom = topk_weights.sum(axis=-1, keepdims=True)
        topk_weights = topk_weights / jnp.where(row_routes, denom, 1.0)
    topk_weights = jnp.where(row_routes, topk_weights, 0.0)
    if _env_on("Q38MM_MOE_SPREAD_PAD_ROWS", "0"):  # prefill chunks carry no zero pad rows
        # A zero row's output is zero for any routing; spread such rows over all experts with
        # weight 0 so padded rows do not pile onto one rank.
        zero_row = ~jnp.any(x_l != 0, axis=-1, keepdims=True)
        row_id = me * t_local + jnp.arange(t_local, dtype=jnp.int32)[:, None]
        spread = (row_id * topk + jnp.arange(topk, dtype=jnp.int32)[None, :]) % e_total
        topk_idx = jnp.where(zero_row, spread.astype(topk_idx.dtype), topk_idx)
        topk_weights = jnp.where(zero_row, jnp.zeros_like(topk_weights), topk_weights)
        expert_counts = None
    topk_idx = topk_idx.astype(jnp.int32)
    tok_l = me * t_local + jnp.arange(t_local, dtype=jnp.int32)
    packed_l = jnp.left_shift(amax_l[:, 0], tok_bits) | tok_l
    hist_e = pair_block_hist(topk_idx.reshape(t_local * topk // block, block), e_total)
    counts_l = hist_e.sum(axis=0) if expert_counts is None else expert_counts
    window = token_gather_window_rows(capacity)
    if ragged_stride % HIDDEN_LANE_BLOCK or window % HIDDEN_LANE_BLOCK:
        raise ValueError(f"slab stride {ragged_stride} / window {window}: not lane-block rows")
    tok_rows = (ragged_stride + window) // HIDDEN_LANE_BLOCK
    scale_rows = act_scale_slab_rows(ragged_stride)
    plan = dict(me=me, e_total=e_total, e_slots=e_slots, ep=ep, t_local=t_local, topk=topk,
                block=block, capacity=capacity, ragged_stride=ragged_stride)
    if replicas > 1:
        routing, packed = _slab_by_scatter(topk_idx, packed_l, counts_l, q_g,
                                           replicas=replicas, **plan)
    else:
        routing, packed = _slab_by_sorted_lists(topk_idx, packed_l, hist_e, counts_l, diag=diag,
                                                **plan)
    token_gather, scale_slab = unpack_slab(
        packed, tok_bits=tok_bits, n_tokens=T, tok_rows=tok_rows, scale_rows=scale_rows,
        pallas=dense)
    block_tables = shard_transport_tables_in_blocks(routing, me, e_total=e_slots, ep=ep)
    row_tables = shard_push_tables_in_rows(routing, me, e_total=e_slots, ep=ep)
    expert_rows, slab_base = shard_expert_slabs(routing, me, e_total=e_slots, ep=ep)
    recv_rows = align_up(t_local * topk + (ROWBLK - 1) * e_slots, ROWBLK)
    visit, _ = expert_visit_list(expert_rows, g_local)
    counts = shard_count_vector(routing, expert_rows, me, e_total=e_slots, ep=ep)
    kernel_tables = (*block_tables[:3], block_tables[5], row_tables[0])
    # VMEM combine: its token-major tables (and the shared gate) are made before the expert
    # kernel, so only the row-scale gather sits between the two kernels.
    vmem = (dense and combine_step_tokens(t_local) > 0
            and env_choice("Q38JAX_MOE_COMBINE", "vmem", ("vmem", "dma")) == "vmem")
    if vmem:
        mirror_size = arrival_mirror_rows(recv_rows, e_slots, capacity) * capacity
        words = hidden // (4 * HIDDEN_LANE_BLOCK)
        tables = (jnp.minimum(routing.pos.reshape(-1), recv_rows - 1) * words,
                  jnp.minimum(routing.mirror_pos.reshape(-1), mirror_size - 1),
                  topk_weights.astype(jnp.float32).reshape(-1))
        gate = None if shared is None else shared.gate
        tables, gate, token_gather = lax.optimization_barrier((tables, gate, token_gather))
        if shared is not None:
            shared = dataclasses.replace(shared, gate=gate)
    arrivals, arrival_scales = kfn(
        kernel_tables,
        token_gather,
        expert_rows,
        slab_base,
        q_g,
        scale_slab,
        w1,
        w2,
        w1_scale,
        w2_scale,
        None,
        None,
        recv_rows=recv_rows,
        visit=visit,
        counts=counts,
        rank=rank_l,
        layer=layer,
    )
    if vmem:
        if arrival_scales.size != mirror_size:
            raise ValueError(f"arrival mirror {arrival_scales.shape}: expected {mirror_size}")
        rows, mirror_idx, weights = tables
        return vmem_combine(arrivals, arrival_scales.reshape(-1)[mirror_idx], weights, rows,
                            topk, hidden, x_l.dtype, shared)
    return _combine_arrivals(
        arrivals, arrival_scales, routing.pos, routing.mirror_pos, topk_weights, x_l.dtype,
        hidden=hidden, shared=shared,
    )
