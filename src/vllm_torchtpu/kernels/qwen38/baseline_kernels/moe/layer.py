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

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.qwen38.baseline_kernels.moe.host import (
    HIDDEN_LANE_BLOCK,
    ROWBLK,
    ShardRoutingTables,
    WeightFormat,
    act_scale_slab_rows,
    align_up,
    arrival_mirror_rows,
    count_tables,
    expert_visit_list,
    ragged_stride_bound,
    routing_tables_from_counts,
    shard_count_vector,
    shard_expert_slabs,
    shard_push_tables_in_rows,
    shard_transport_tables_in_blocks,
    token_gather_window_rows,
)
from vllm_torchtpu.kernels.qwen38.baseline_kernels.moe.kernel import (
    _quant_apply,
    _row_scale,
    _store_dense_rows,
    build_fused_ep_moe_kernel,
)
from vllm_torchtpu.kernels.qwen38.layout import MOE_DIAG
from vllm_torchtpu.kernels.qwen38.moe_combine import SharedTail, vmem_combine
from vllm_torchtpu.kernels.qwen38.moe_dispatch import assemble_slab, sort_by_slot
from vllm_torchtpu.kernels.qwen38.moe_route import (
    FIELD,
    POS,
    SORT,
    Route,
    mirror_positions,
    route_tokens,
)


def _amax_bits(amax: jax.Array) -> jax.Array:
    """The 16 bits of a bf16 row max (as i32): the row scale is _row_scale of it."""
    return jnp.right_shift(
        lax.bitcast_convert_type(amax.astype(jnp.float32), jnp.int32), 16
    )


def _scale_of_amax_bits(bits: jax.Array) -> jax.Array:
    """_row_scale's scale from _amax_bits (bf16 -> f32 is a 16-bit shift)."""
    return _row_scale(lax.bitcast_convert_type(jnp.left_shift(bits, 16), jnp.float32))[
        0
    ]


def quant_dense_tile(x: jax.Array, q_ref, a_ref, words: int) -> None:
    """In-kernel: bf16 rows x [n, hidden] -> dense wire rows q_ref [n * words, 128] and
    their _amax_bits a_ref [n, 1] (n a multiple of 32)."""
    amax = jnp.max(jnp.abs(x), axis=-1, keepdims=True)
    _, sinv, usable = _row_scale(amax)
    _store_dense_rows(
        q_ref, _quant_apply(x, sinv.astype(x.dtype), usable), x.shape[0], words
    )
    a_ref[...] = _amax_bits(amax)


def _unpack_slab_kernel(p_ref, t_ref, s_ref, *, tok_bits, t_max):
    rows = p_ref.shape[0]
    p = p_ref[...]
    t_ref[...] = jnp.zeros(t_ref.shape, jnp.int32)
    s_ref[...] = jnp.zeros(s_ref.shape, jnp.float32)
    t_ref[:rows, :] = jnp.clip(p & ((1 << tok_bits) - 1), 0, t_max)
    s_ref[:rows, :] = _scale_of_amax_bits(jnp.right_shift(p, tok_bits))


def unpack_slab(
    packed: jax.Array,
    *,
    tok_bits: int,
    n_tokens: int,
    tok_rows: int,
    scale_rows: int,
) -> tuple[jax.Array, jax.Array]:
    """Slab rows of packed (amax bits << tok_bits | token) -> (token gather [tok_rows *
    128], f32 row scales [scale_rows, 128]); rows past the slab are 0. The scale is
    recomputed by the same Mosaic _row_scale the dense quantize ran."""
    rows = packed.shape[0] // HIDDEN_LANE_BLOCK
    p = packed.reshape(rows, HIDDEN_LANE_BLOCK)
    tok, scale = pl.pallas_call(
        functools.partial(_unpack_slab_kernel, tok_bits=tok_bits, t_max=n_tokens - 1),
        out_shape=[
            jax.ShapeDtypeStruct((tok_rows, HIDDEN_LANE_BLOCK), jnp.int32),
            jax.ShapeDtypeStruct((scale_rows, HIDDEN_LANE_BLOCK), jnp.float32),
        ],
        name="moe_unpack_slab",
    )(p)
    return tok.reshape(-1), scale


XCHG_COLLECTIVE_ID = 4  # barrier semaphore of tc_all_gather (MoE kernels 0, GDN 3)


def _xchg_kernel(me_ref, x_ref, o_ref, send, recv):
    me, nd = me_ref[0], o_ref.shape[0]

    def dev(d):
        return dict(device_id=(d,), device_id_type=pl.DeviceIdType.MESH)

    barrier = pltpu.get_barrier_semaphore()
    for i in range(nd):
        pl.semaphore_signal(barrier, inc=1, **dev(jnp.int32(i)))
    pl.semaphore_wait(barrier, nd)

    def push(i):
        return pltpu.make_async_remote_copy(
            x_ref, o_ref.at[pl.ds(me, 1)], send, recv, **dev(jnp.int32(i))
        )

    for i in range(nd):

        @pl.when(i != me)
        def _(i=i):
            push(i).start()

    o_ref[pl.ds(me, 1), :] = x_ref[...]
    for i in range(nd):

        @pl.when(i != me)
        def _(i=i):
            push(i).wait_send()

    for _ in range(nd - 1):
        push(0).wait_recv()


def tc_all_gather(x: jax.Array, me: jax.Array, ep: int) -> jax.Array:
    """all_gather of a small i32 row over the mesh axis by TensorCore remote DMA ([W] ->
    [ep, W]), keeping it off the SparseCore queue the wire all-gather waits in."""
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
    )(jnp.asarray(me, jnp.int32).reshape(1), x.reshape(1, w))


def gather_wire(q_rows: jax.Array, axis_name: str, ep: int) -> jax.Array:
    """All-gather wire rows over axis_name, shard-major. Gathered over a new leading
    axis, XLA lands the rows in the row-major layout the kernel reads; tiled on the
    token axis it gathers in {2,0,1} and relayouts the whole block afterwards."""
    return lax.all_gather(q_rows[None], axis_name, axis=0, tiled=True).reshape(
        ep * q_rows.shape[0], *q_rows.shape[1:]
    )


def _slab_by_route(
    route: Route,
    packed_l: jax.Array,
    *,
    me: jax.Array,
    e_slots: int,
    ep: int,
    t_local: int,
    topk: int,
    capacity: int,
    ragged_stride: int,
    mirror_limit: int,
) -> tuple[ShardRoutingTables, jax.Array]:
    """(routing plan, packed slab rows) from slot-sorted packed words exchanged with the
    per-slot counts (moe_route positions, moe_dispatch sort and assemble): no gathered
    pairs, no scatter."""
    g_local = e_slots // ep
    n_pairs = align_up(t_local * topk, HIDDEN_LANE_BLOCK)

    def field(f):
        return route.pairs[:, f * FIELD : f * FIELD + topk]

    sorted_l = sort_by_slot(field(SORT).reshape(-1), packed_l, n_pairs)
    exchange = tc_all_gather(jnp.concatenate([sorted_l, route.counts[0]]), me, ep)
    rows_by_dest = lax.slice(exchange, (0, n_pairs), (ep, n_pairs + e_slots))
    counts = count_tables(rows_by_dest, ep=ep, shard_stride=ragged_stride)
    own = lax.dynamic_slice_in_dim(counts.run_start_aligned, me, 1, 1)[:, 0]
    mirror = mirror_positions(route.pairs, own & (capacity - 1), mirror_limit)[:, :topk]
    routing = routing_tables_from_counts(
        counts,
        field(POS),
        mirror,
        ep=ep,
        shard_stride=ragged_stride,
        n_tokens=ep * t_local,
        topk=topk,
        tile_m=capacity,
    )

    def mine(a):
        return lax.dynamic_slice_in_dim(a, me * g_local, g_local, 0)

    # Run (local slot g, source d): source d's list from its slot offset, to the run's
    # slab row.
    off = (
        jnp.cumsum(rows_by_dest.T, axis=0) - rows_by_dest.T
    )  # [e_slots, ep]: list offsets
    src = mine(off) + jnp.arange(ep, dtype=jnp.int32)[None, :] * exchange.shape[1]
    dst = (
        mine(routing.expert_base)[:, None]
        - me * ragged_stride
        + mine(routing.run_start_aligned)
    )
    cnt = mine(routing.run_rows)
    packed = assemble_slab(
        exchange.reshape(-1, HIDDEN_LANE_BLOCK),
        src.reshape(-1),
        dst.reshape(-1),
        cnt.reshape(-1),
        ragged_stride,
    )
    return routing, packed


def fused_moe_local(
    x_l,
    w_router,
    w1,
    w2,
    w1_scale,
    w2_scale,
    *,
    me,
    axis_name,
    ep,
    topk,
    layer,
    wire: tuple[jax.Array, jax.Array],
    shared: SharedTail,
    renormalize=True,
):
    """One shard's routed MoE: route, dispatch, fused expert kernel, combine.

    Called inside a shard_map over axis_name. x_l [t_local, hidden] bf16, w_router
    [L, hidden, E] the layer-stacked router (moe_route reads layer).
    FP8 per-output-channel weights, layer-stacked (layer selects inside the kernel):
    w1 [L, G, hidden, 2 * inter], w2 [L, G, inter, hidden], w1_scale [L, G, 2 * inter],
    w2_scale [L, G, hidden]; G = E / ep + MOE_DIAG slots (layout.mirror_experts).
    me: this shard's index (i32 scalar). wire: (gather_wire of quant_dense_rows(x_l)'s
    rows, its row scales). shared: the shared expert's tail, added to the output.
    Returns [t_local, hidden] in x_l.dtype.
    """
    # One 256-row tile covers a balanced expert (~160 rows) instead of 128 + a tail
    # tile.
    capacity = 256
    t_local, hidden = x_l.shape
    g_local = w1.shape[1]  # local weight slots
    e_total = w_router.shape[-1]
    e_slots = g_local * ep
    diag = MOE_DIAG
    if e_slots != e_total + ep * diag or w_router.shape[1] != hidden:
        raise ValueError(
            f"router {w_router.shape}, {g_local} slots x {ep} shards, diag {diag}"
        )
    inter = w1.shape[3] // 2
    if t_local % 8:
        raise ValueError(f"t_local {t_local} must be a multiple of 8")
    T = ep * t_local
    ragged_stride = ragged_stride_bound(T, topk, e_slots, capacity)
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
        stacked_layers=True,
        expert_replicas=1,
        push_mode="auto",
        early_push=True,
        dense_wire=True,
    )
    rank_l = jnp.asarray(me, jnp.int32).reshape(1, 1)
    q_g, amax_l = wire
    # A slab row carries its pair's (amax bits << tok_bits | token): the token gather
    # and the scale slab in one word.
    tok_bits = max((T - 1).bit_length(), 1)
    if tok_bits + 16 > 31:
        raise ValueError(f"{T} tokens: packed slab rows need T <= 2**15")

    route = route_tokens(
        x_l,
        w_router,
        layer,
        me,
        topk=topk,
        ep=ep,
        diag=diag,
        slots=e_total + ep * diag,
        tile_m=capacity,
    )
    topk_weights = route.weights[:, :topk]
    row_routes = (
        route.weights[:, topk : topk + 1] > 0
    )  # finite scores (see the baseline select)
    if renormalize:
        denom = topk_weights.sum(axis=-1, keepdims=True)
        topk_weights = topk_weights / jnp.where(row_routes, denom, 1.0)
    topk_weights = jnp.where(row_routes, topk_weights, 0.0)
    tok_l = me * t_local + jnp.arange(t_local, dtype=jnp.int32)
    packed_l = jnp.left_shift(amax_l[:, 0], tok_bits) | tok_l
    window = token_gather_window_rows(capacity)
    if ragged_stride % HIDDEN_LANE_BLOCK or window % HIDDEN_LANE_BLOCK:
        raise ValueError(
            f"slab stride {ragged_stride} / window {window}: not lane-block rows"
        )
    tok_rows = (ragged_stride + window) // HIDDEN_LANE_BLOCK
    scale_rows = act_scale_slab_rows(ragged_stride)
    recv_rows = align_up(t_local * topk + (ROWBLK - 1) * e_slots, ROWBLK)
    mirror_size = arrival_mirror_rows(recv_rows, e_slots, capacity) * capacity
    routing, packed = _slab_by_route(
        route,
        packed_l,
        me=me,
        e_slots=e_slots,
        ep=ep,
        t_local=t_local,
        topk=topk,
        capacity=capacity,
        ragged_stride=ragged_stride,
        mirror_limit=mirror_size - 1,
    )
    token_gather, scale_slab = unpack_slab(
        packed,
        tok_bits=tok_bits,
        n_tokens=T,
        tok_rows=tok_rows,
        scale_rows=scale_rows,
    )
    block_tables = shard_transport_tables_in_blocks(routing, me, e_total=e_slots, ep=ep)
    row_tables = shard_push_tables_in_rows(routing, me, e_total=e_slots, ep=ep)
    expert_rows, slab_base = shard_expert_slabs(routing, me, e_total=e_slots, ep=ep)
    visit, _ = expert_visit_list(expert_rows, g_local)
    counts = shard_count_vector(routing, expert_rows, me, e_total=e_slots, ep=ep)
    kernel_tables = (*block_tables[:3], block_tables[5], row_tables[0])
    # VMEM combine: its token-major tables and the shared expert's gate and activation
    # are made before the expert kernel (the TensorCore waits on the wire all-gather
    # there), so only the row-scale gather sits between the two kernels.
    words = hidden // (4 * HIDDEN_LANE_BLOCK)
    tables = (
        jnp.minimum(routing.pos.reshape(-1), recv_rows - 1) * words,
        jnp.minimum(routing.mirror_pos.reshape(-1), mirror_size - 1),
        topk_weights.astype(jnp.float32).reshape(-1),
    )
    tables, side, token_gather = lax.optimization_barrier(
        (tables, (shared.gate, shared.h), token_gather)
    )
    shared = dataclasses.replace(shared, gate=side[0], h=side[1])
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
    if arrival_scales.size != mirror_size:
        raise ValueError(
            f"arrival mirror {arrival_scales.shape}: expected {mirror_size}"
        )
    rows, mirror_idx, weights = tables
    return vmem_combine(
        arrivals,
        arrival_scales.reshape(-1)[mirror_idx],
        weights,
        rows,
        topk,
        hidden,
        x_l.dtype,
        shared,
    )
