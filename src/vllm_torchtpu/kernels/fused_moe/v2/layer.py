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

fused_ep_moe_v2 wraps the kernel builder in a shard_map over the
expert-parallel mesh axis: quantize, dispatch, kernel, combine.
"""

import threading
from typing import cast

import jax
import jax.numpy as jnp
from jax import lax

from vllm_torchtpu.kernels.fused_moe.v2.host import (
    HIDDEN_LANE_BLOCK,
    MAX_ROUTING_BLOCK,
    QB4,
    ROWBLK,
    U32_SUBLANE_TILE,
    GatheredPairs,
    RoutingTables,
    ShardRoutingTables,
    WeightFormat,
    act_scale_slab_rows,
    align_up,
    build_routing_tables,
    build_routing_tables_sharded,
    expert_visit_list,
    gather_clamp_bounds,
    local_slab_rows,
    pair_block_hist,
    pow2_shift,
    ragged_stride_bound,
    routing_block,
    sender_sorted_pairs,
    shard_count_vector,
    shard_expert_slabs,
    shard_push_tables_in_rows,
    shard_token_gather,
    shard_token_gather_sorted,
    shard_transport_tables_in_blocks,
    slab_run_copy_fits,
    slab_run_copy_rows,
    slab_run_copy_runs,
    slab_scatter,
    slab_tables_on_tensorcore,
    smem_budget,
    token_gather_sort_fits,
    token_gather_window_rows,
    weight_form,
    weight_format_of_dtype,
)
from vllm_torchtpu.kernels.fused_moe.v2.kernel import (
    SCALE_SLAB_WINDOW,
    SLAB_RUN_COPY_MIN_PAIRS_PER_EXPERT,
    build_act_scale_slab,
    build_combine_kernel,
    build_fused_ep_moe_kernel,
    build_slab_run_copy,
    combine_prefetch_bytes,
    combine_step_tokens,
    combine_uses_kernel,
    rowquant_fp8,
    scale_slab_fits,
    slab_run_copy_pays,
)
from vllm_torchtpu.kernels.fused_moe.v2.moonep import (
    build_pallas_moonep_planner,
    moonep_local_first_visit_list,
    remap_topk_to_phys,
)
from vllm_torchtpu.kernels.fused_moe.v2.route_plan import (
    RoutePlan,
    build_route_plan,
    route_plan_supported,
)
from vllm_torchtpu.kernels.fused_moe.v2.router_ops import pallas_select
from vllm_torchtpu.kernels.fused_moe.v2.token_parallel import (
    TokenReplicaLayout,
    replica_wire_rows,
)
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# The scoring functions the router can apply to the gate logits. These
# mirror `layers/adapter/moe_routing._apply_scoring_fn` exactly.
SCORING_FNS = ("softmax", "sigmoid", "sqrtsoftplus")


def _apply_scoring_fn(logits, scoring_fn):
    """Gate logits -> f32 routing scores."""
    scores = logits.astype(jnp.float32)
    if scoring_fn == "softmax":
        return jax.nn.softmax(scores, axis=-1)
    if scoring_fn == "sigmoid":
        return jax.nn.sigmoid(scores)
    if scoring_fn == "sqrtsoftplus":
        return jnp.sqrt(jax.nn.softplus(scores))
    raise NotImplementedError(
        f"the fused EP MoE router scores with {SCORING_FNS}; got {scoring_fn!r}"
    )


def _row_routes(scores, gate_l):
    """Per-token `[rows, 1]` mask: True iff the row has a finite score and logit.

    `gate_l` is checked too: under sigmoid/sqrtsoftplus a `-inf` logit scores a
    finite `0`, so replica padding (`token_layout.split(..., fill_value=-jnp.inf)`)
    would otherwise pass the score check.
    """
    return jnp.any(jnp.isfinite(scores), axis=-1, keepdims=True) & jnp.any(
        jnp.isfinite(gate_l), axis=-1, keepdims=True
    )


def _combine_arrivals(
    arrivals, arrival_scales, pos, mirror_pos, topk_weights, out_dtype
):
    """Combine arrivals [rows, lane blocks, 128] into [t_local, hidden].

    Two tables index two different objects, so each owns its own clamp.
    `pos` is the arrival ROW: a row of `arrivals`, and on the kernel path
    below it is a DMA address. `mirror_pos` is a position in the wire's scale
    mirror, sublane * tile_m + offset, because a transport can only address
    the mirror a sublane at a time and a sublane holds tile_m f32 whatever is
    written in it -- so a whole source TILE's scales are one sublane and the
    mirror position is NOT the arrival row. The position is flat, so it reads
    the same f32 however the mirror's rows are grouped: above a lane block the
    kernel stores and returns a sublane as several rows of 128 lanes
    (host.mirror_rows_per_tile), and the shape here is whatever it returned.

    Where the kernel path applies (kernel.combine_uses_kernel) the row gather
    and the weighted sum are one Mosaic call: XLA answers `arrivals[rows]`
    with a SparseCore gather whose output is in HBM at any size, so the rows
    are written out and read straight back before the sum sees them.
    Everywhere else -- below the minimum token threshold or when the
    scalar-prefetched `pos` and `coef` tables exceed the SMEM budget -- the
    fused XLA epilogue below stays.

    Both paths fold the arrival row's scale and the router weight into one
    coefficient over K * t_local values, so each of the K * t_local * hidden
    elements is multiplied once rather than twice.
    """
    t_local, topk = pos.shape
    recv_rows, lane_blocks, lanes = arrivals.shape
    scale_rows, scale_lanes = arrival_scales.shape
    hidden = lane_blocks * lanes
    # A gather clamps an out-of-range index to the last one; a DMA does not,
    # and a sublane index clamped on its own would pair the last sublane with
    # the wrong lane. Neither position is ever negative.
    rows = jnp.minimum(pos, recv_rows - 1)
    shift = pow2_shift(scale_lanes, "the mirror's lane count")
    scl = jnp.minimum(mirror_pos, scale_rows * scale_lanes - 1)
    row_scales = arrival_scales[jnp.right_shift(scl, shift), scl & (scale_lanes - 1)]
    coef = row_scales * topk_weights.astype(jnp.float32)
    if combine_uses_kernel(t_local, topk):
        combine = build_combine_kernel(
            t_local=t_local,
            topk=topk,
            hidden=hidden,
            lane_blocks=lane_blocks,
            wire_dtype=arrivals.dtype,
            out_dtype=out_dtype,
        )
        return combine(arrivals, coef, rows)
    # TODO(#3893): Stream pos and coef in SMEM windows so large steps stay on
    # the combine kernel.
    if combine_step_tokens(t_local):
        logger.info_once(
            "fused_ep_moe_v2: combine kernel scalar prefetch (%d bytes for "
            "t_local=%d, topk=%d) exceeds %d-byte SMEM budget; using XLA "
            "combine epilogue",
            combine_prefetch_bytes(t_local, topk),
            t_local,
            topk,
            smem_budget(),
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


def _exchange_layout(t_local, topk, e_total, quantized, per_pair=False):
    """(scale offset, count offset, width) of the flat routing payload.

    ONE all-gather carries everything the other shards need to know about
    this shard's tokens: the selections, the row scales the wire quantized
    them by, and the per-expert pair counts the routing plan exchanges. The
    plan's own count collective disappears into this one, and the selections
    arrive already flat -- the pair grid the plan reads is a reshape of the
    gathered payload rather than a [T, topk] array whose 10 live lanes sit in
    a 128-lane tile.

    Section starts are lane-block aligned so every unpack slice is a view.

    `per_pair` is the run-copy form's payload (sender_sorted_pairs): the
    pairs section carries each pair's token number in expert order instead
    of its expert id, and the scale section one scale per pair, in the same
    order, instead of one per token.
    """
    idx = align_up(t_local * topk, HIDDEN_LANE_BLOCK)
    scale_n = t_local * topk if per_pair else t_local
    scale = align_up(scale_n, HIDDEN_LANE_BLOCK) if quantized else 0
    return idx, idx + scale, idx + scale + e_total


def _pack_routing_exchange(pairs, scale_bits, counts, layout):
    """The flat i32 payload: pairs [t*K], row-scale bits, counts [E].

    The pairs section is each pair's expert id, and the scale section one
    row scale per token [t]; in the run-copy form (`per_pair`, from
    sender_sorted_pairs) the pairs section carries each pair's token number
    in expert order instead, and the scale section one scale per pair
    [t*K], in the same order.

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

    Returns the gathered pairs [ep, t*K], the row-scale BIT PATTERNS [T] (the
    scale slab wants them as int32, so nothing is bitcast back) and the
    [ep, e_total] count table. The bits are None where the payload has none.
    """
    scale_at, count_at, _ = layout
    ep = exchange.shape[0]
    pairs = lax.slice(exchange, (0, 0), (ep, t_local * topk))
    scale_bits = (
        None
        if scale_at == count_at
        else lax.slice(exchange, (0, scale_at), (ep, scale_at + t_local)).reshape(-1)
    )
    counts = lax.slice(exchange, (0, count_at), (ep, count_at + e_total))
    return pairs, scale_bits, counts


def _relabel_expert_ids_to_mesh_order(topk_idx, *, g_local, mesh_ep_ranks):
    """Map selected experts from EP-rank order to device-mesh order.

    vLLM numbers contiguous expert blocks by EP rank, while the Mosaic remote
    DMA kernel addresses peers by their position in the device-id-ordered JAX
    mesh. ``mesh_ep_ranks[i]`` names the EP rank at mesh index ``i``.

    Apply the permutation after top-k selection. Reordering the full router
    logits before selection materializes a ``[tokens, experts]`` gather at the
    Torch/JAX boundary, and can also change which expert wins an exact tie.
    Here only the ``[tokens, topk]`` integer IDs move; the selected weights keep
    the arithmetic and tie behavior of the unpermuted router.
    """
    if mesh_ep_ranks is None:
        return topk_idx
    ep = len(mesh_ep_ranks)
    if tuple(sorted(mesh_ep_ranks)) != tuple(range(ep)):
        raise ValueError(
            f"mesh_ep_ranks must be a permutation of range({ep}); got {mesh_ep_ranks}"
        )
    owning_rank = topk_idx // g_local
    mesh_block = jnp.zeros_like(topk_idx)
    for mesh_index, ep_rank in enumerate(mesh_ep_ranks):
        mesh_block = jnp.where(
            owning_rank == ep_rank, jnp.int32(mesh_index), mesh_block
        )
    return mesh_block * g_local + topk_idx % g_local


def xla_route_plan(
    exchange,
    local_blocks,
    block_hist,
    me,
    *,
    ep,
    e_total,
    t_local,
    topk,
    block,
    tile_m,
    shard_stride,
    layout,
    quantized,
    sharded_plan=True,
    tables_by_run_copy=False,
    gather_by_sort=False,
    scale_by_lookup=False,
    slab_by_set=False,
    gather_positions=None,
    q_g=None,
    agq_min_local_tokens=1024,
):
    """One shard's RoutePlan from the XLA routing all-gather.

    The XLA builder of the tables build_route_plan's kernel returns, and the
    reference that kernel is tested against. `exchange` is the gathered
    [ep, layout[-1]] payload, `local_blocks` and `block_hist` this shard's
    own pair blocks and their histogram, `me` this shard's mesh index. The
    flags pick the plan builder and how the two slab tables are built
    (fused_ep_moe_v2 reads them off the chip); every choice yields the same
    tables, except that the scale-slab lookup fills the ROWBLK padding rows,
    which the kernel never commits, with token 0's scale where the scatter
    leaves 0. The defaults are the sharded plan with both tables
    scatter-adds.

    `q_g`, the gathered rows, is optional: where it is given at
    agq_min_local_tokens or more, the token-gather build is held behind it
    (see below). Returns (RoutePlan, q_g).
    """
    T = ep * t_local
    g_local = e_total // ep
    if tables_by_run_copy:
        # [ep, width] sections: expert-sorted token numbers, their scale
        # bits, the count table. No expert ids arrive; the plan's slab_row
        # pass, their only reader, is dead code below, so it gets zeros.
        pair_w, count_at, _ = layout
        run_streams = (
            lax.slice(exchange, (0, 0), (ep, pair_w)),
            lax.slice(exchange, (0, pair_w), (ep, count_at)),
        )
        rows_by_dest = lax.slice(exchange, (0, count_at), (ep, count_at + e_total))
        pairs_g = scale_bits_g = None
        expert_blocks = jnp.zeros((T * topk // block, block), jnp.int32)
    else:
        run_streams = ()  # read only under the run copy
        pairs_g, scale_bits_g, rows_by_dest = _unpack_routing_exchange(
            exchange, layout, t_local, topk, e_total
        )
        expert_blocks = pairs_g.reshape(T * topk // block, block)
    gathered = GatheredPairs(
        expert_blocks=expert_blocks,
        local_blocks=local_blocks,
        block_hist=block_hist,
        rows_by_dest=rows_by_dest,
        n_tokens=T,
        topk=topk,
    )

    plan_kw = dict(
        e_total=e_total,
        ep=ep,
        t_local=t_local,
        block=block,
        tile_m=tile_m,
        shard_stride=shard_stride,
    )
    if sharded_plan:
        routing = build_routing_tables_sharded(None, me, gathered=gathered, **plan_kw)
    else:
        # pairs_g is None only under the run copy, which needs the
        # sharded plan.
        routing = build_routing_tables(
            cast(jax.Array, pairs_g).reshape(T, topk), **plan_kw
        )
    block_tables = shard_transport_tables_in_blocks(routing, me, e_total=e_total, ep=ep)
    row_tables = shard_push_tables_in_rows(routing, me, e_total=e_total, ep=ep)
    # The slab scatters (the token-gather table where it is neither a
    # sort nor a run copy, and the scale slab where it is neither a lookup
    # nor a run copy) run against this shard's own slab. The rows of the
    # other shards are dropped where they are computed rather than built
    # into a replicated slab and sliced away afterwards.
    slab_row = local_slab_rows(routing, me, shard_stride=shard_stride)
    # On a chip with a full SparseCore the two slab scatters and the
    # activation all-gather are offloaded to the SAME SparseCore, where
    # the slabs are built with an add (see
    # TENSORCORE_TABLES_MAX_SC_SUBCORES). Ordering the scatters behind the
    # collective enqueues it 129 us earlier and costs them the cover they
    # had; that trade measures +2.80% at 2048 local tokens and negative at
    # every smaller shape, so it is taken only where the routing plan in
    # front of the collective is longer than the scatters behind it. Same
    # bits either way; only the queue moves. The scatter and sort paths
    # take the barrier on every chip, including one that builds the tables
    # on the TensorCore: there the table builds share no queue with the
    # collective, the barrier holds them until the gathered activations
    # arrive, and that trade has not been measured. The run copy does not
    # take it: it runs only on such a chip, where nothing measured it.
    #
    # Where its keys fit, the token-gather table is a sort of the routed
    # pairs rather than a scatter through slab_row (see
    # shard_token_gather_sorted). With the scale slab built from that
    # table by lookup, nothing reads slab_row any more and its per-pair
    # plan pass drops out of the program as well. The barrier then holds
    # the sort; a scale-slab scatter left past the lookup's budget reads
    # slab_row outside it, which has not been measured either way.
    run_scale_slab = None  # set where the run copy builds both tables
    if tables_by_run_copy:
        scale_rows = act_scale_slab_rows(shard_stride)
        src_rows, out_rows = slab_run_copy_rows(t_local, topk, ep, shard_stride)
        streams = jnp.stack([a.reshape(-1) for a in run_streams])
        streams = jnp.pad(
            streams,
            ((0, 0), (0, src_rows * HIDDEN_LANE_BLOCK - streams.shape[1])),
        )
        src_off, dst_off, run_len = slab_run_copy_runs(
            routing, me, e_total=e_total, ep=ep, src_stride=layout[0]
        )
        copied = build_slab_run_copy(
            n_streams=2, src_rows=src_rows, out_rows=out_rows, n_runs=g_local * ep
        )(
            src_off,
            dst_off,
            run_len,
            streams.reshape(2, src_rows, HIDDEN_LANE_BLOCK),
        )
        gather_lo, gather_hi = gather_clamp_bounds(T)
        token_gather = jnp.clip(
            copied[0].reshape(-1)[:shard_stride],
            jnp.int32(gather_lo),
            jnp.int32(gather_hi),
        )
        run_scale_slab = lax.bitcast_convert_type(copied[1, :scale_rows], jnp.float32)
    elif gather_by_sort:
        sort_ids = pairs_g
        if q_g is not None and t_local >= agq_min_local_tokens:
            sort_ids, q_g = lax.optimization_barrier((sort_ids, q_g))
        token_gather = shard_token_gather_sorted(
            sort_ids,
            routing,
            me,
            e_total=e_total,
            ep=ep,
            shard_stride=shard_stride,
        )
    else:
        if q_g is not None and t_local >= agq_min_local_tokens:
            slab_row, q_g = lax.optimization_barrier((slab_row, q_g))
        token_gather = shard_token_gather(
            routing,
            me,
            shard_stride=shard_stride,
            rows=slab_row,
            by_set=slab_by_set,
        )
    # The table in mesh order, which is the order the routing payload --
    # and so the per-token row scales the scale slab looks up through it --
    # was gathered in, whatever order q_g was.
    token_gather_mesh = token_gather
    if gather_positions is not None:
        # The rows were gathered in another order than the mesh's, so
        # token t -- row t % t_local of shard t // t_local -- sits in the
        # block of that shard's gather position. Only this index into
        # q_g moves; the plan, the pushes and the combine stay in mesh
        # order.
        src = token_gather // t_local
        token_gather = jnp.asarray(gather_positions, jnp.int32)[src] * t_local + (
            token_gather - src * t_local
        )
    # The kernel DMA-aligns each logical expert window down by as much as
    # 127 int32 rows and always copies a full fixed window. Pad after the
    # scatter (rather than enlarging its destination) so the off-shard
    # sentinel remains out of range and cannot write a live padding row.
    token_gather = jnp.pad(token_gather, (0, token_gather_window_rows(tile_m)))
    expert_rows, slab_base = shard_expert_slabs(routing, me, e_total=e_total, ep=ep)
    # The activation row scale of each slab row: the scale of the token
    # the row computes. It exists only where the rows were quantized.
    #
    # Where the per-token scales fit in SMEM it is a lookup through the
    # token-gather table over the shard's live rows (build_act_scale_slab):
    # the same bits on every row a pair lands on, at a fraction of the
    # scatter below, which walks every routed pair of every shard. The
    # lookup reads the mesh-order table, since the scales are in mesh
    # order.
    #
    # The slab is built flat and handed over in the dense lane-block
    # view, which is the same bytes in the same order and so costs
    # nothing. A column would cost a copy of the whole slab: [rows, 1]
    # is padded out to a full lane block on the way to the kernel, and
    # that copy is the largest single piece of glue above a thousand
    # rows. The kernel rebuilds the column a tile at a time instead.
    #
    # The scatter runs the length of the view rather than of the slab.
    # Those extra elements are past the slab's last row, so a pair the
    # rebase sent past the end lands on one of them instead of being
    # dropped; nothing reads them, and the slab's own rows are the same
    # either way.
    if tables_by_run_copy:
        scale_slab = run_scale_slab
    elif scale_by_lookup:
        scale_rows = act_scale_slab_rows(shard_stride)
        view_rows = scale_rows * HIDDEN_LANE_BLOCK
        table_rows = align_up(shard_stride, SCALE_SLAB_WINDOW)
        slab_bits = build_act_scale_slab(
            n_tokens=T,
            table_rows=table_rows,
            out_rows=align_up(view_rows, SCALE_SLAB_WINDOW),
        )(
            expert_rows.sum(),
            jnp.pad(token_gather_mesh, (0, table_rows - shard_stride)),
            cast(jax.Array, scale_bits_g),
        )
        scale_slab = lax.bitcast_convert_type(
            slab_bits[:view_rows], jnp.float32
        ).reshape(scale_rows, HIDDEN_LANE_BLOCK)
    elif quantized:
        scale_bits = jnp.repeat(cast(jax.Array, scale_bits_g), topk)
        scale_rows = act_scale_slab_rows(shard_stride)
        scale_slab = lax.bitcast_convert_type(
            slab_scatter(
                scale_rows * HIDDEN_LANE_BLOCK,
                slab_row,
                scale_bits,
                by_set=slab_by_set,
            ),
            jnp.float32,
        ).reshape(scale_rows, HIDDEN_LANE_BLOCK)
    else:
        scale_slab = None
    # The empty experts drop out of the visit list, so an empty
    # expert's weight slab never streams. How MANY are visited is a
    # row of the count table rather than its own reduction, so this
    # builder's second value is not read; it leaves the program with
    # the rest of the dead code, and its own test still sees it.
    visit, _ = expert_visit_list(expert_rows, g_local)
    # One pass builds every count the kernel needs, still spread over
    # the expert-parallel axis; the kernel's scalar core closes them.
    counts = shard_count_vector(routing, expert_rows, me, e_total=e_total, ep=ep)

    # The kernel takes four of the seven transport tables and one of the
    # three push tables. The two totals are rows of `counts`, and three
    # more are the same array as one already here -- push_src is the
    # commit offset, push_len is the commit length, and the receive row
    # offset is the push destination in rows -- so each goes over once and
    # the kernel derives the rest. Every table shipped is another blocking
    # HBM->SMEM DMA at the head of the kernel, and the prefetch also has to
    # fit in 1 MB of SMEM.
    kernel_tables = (*block_tables[:3], block_tables[5], row_tables[0])

    # The destination's own table: one arrival row per selection slot.
    pos = (
        cast(ShardRoutingTables, routing).pos
        if sharded_plan
        else lax.dynamic_slice(
            cast(RoutingTables, routing).arrival_row,
            (me * t_local, 0),
            (t_local, topk),
        )
    )
    mirror_pos = (
        cast(ShardRoutingTables, routing).mirror_pos
        if sharded_plan
        else lax.dynamic_slice(
            cast(RoutingTables, routing).mirror_row,
            (me * t_local, 0),
            (t_local, topk),
        )
    )
    return (
        RoutePlan(
            kernel_tables=kernel_tables,
            token_gather=token_gather,
            expert_rows=expert_rows,
            slab_base=slab_base,
            scale_slab=scale_slab,
            visit=visit,
            counts=counts,
            pos=pos,
            mirror_pos=mirror_pos,
        ),
        q_g,
    )


# Per-config cache of the shard_map'd MoE callable; a fresh shard_map
# body would re-trace the whole kernel for every hidden layer.
_LAYER_SM_CACHE = {}
_LAYER_SM_CACHE_LOCK = threading.Lock()


def fused_ep_moe_v2(
    x,
    w1,
    w2,
    w1_scale,
    w2_scale,
    gating,
    w1_bias=None,
    w2_bias=None,
    *,
    topk,
    renormalize,
    mesh,
    capacity,
    block=None,
    ragged_stride=None,
    weight_format=WeightFormat.FP8,
    rhs_qb=None,
    act_fn="silu",
    rank=None,
    mesh_ep_ranks=None,
    sharded_plan=False,
    agq_min_local_tokens=1024,
    scoring_fn="softmax",
    score_bias=None,
    hash_topk_ids=None,
    routed_scaling_factor=1.0,
    token_replica_groups=None,
    stage="fused",
    routed=None,
    gather_positions=None,
    w1_scales_expert_second_minor=False,
    w2_scales_expert_second_minor=False,
    use_route_kernel=False,
    moonep_slots=0,
    moonep_min_mig_frac=0.05,
    moonep_min_local_tokens=256,
    moonep_h_hot=16,
):
    """Run one MoE layer through the fused expert-parallel kernel.

    x [tokens, hidden], w1 [experts, hidden, 2 * inter], w2 [experts,
    inter, hidden] and gating [tokens, experts], all sharded over the mesh
    axis. Returns [tokens, hidden], sharded like x.

    weight_format names one of the kernel's accepted weight forms and
    decides everything that follows from it. w1_scale and w2_scale are per
    output channel for the per-channel forms (fp8 e4m3, int8), [experts,
    2 * inter] and [experts, hidden], and per contraction block for fp4
    e2m1, [experts, blocks, 2 * inter] and [experts, blocks, hidden]; on an
    unquantized weight (bf16) there are no scales and both must be None.
    Both are taken in the kernel's own operand shape, so a table shaped
    for a loader rather than for the kernel is refused. The token rows are
    quantized to fp8 only where the format's matmuls take fp8 rows: an
    unquantized weight gets unquantized activations, with no quantize and
    dequantize pair inserted around a model that never asked for one.

    w1_bias [experts, 1, 2 * inter] and w2_bias [experts, 1, hidden] are
    optional and independent. The gate and up halves are added to the first
    matmul's post-scale accumulator before the activation; the down bias is
    added to the second matmul's post-scale row before it is quantized for
    the wire. Under expert parallelism the second matmul is sharded on the
    expert axis rather than on its contraction, so a routed row's whole down
    projection is produced on one shard and the bias enters it exactly once;
    the combine then weights it by that row's router weight, which is the
    per-selected-expert weighting the sum wants.

    block and ragged_stride default to the values this function derives;
    an explicitly passed one still has to divide tokens // ep * topk and to
    reach the no-drop bound respectively. act_fn selects the fused FFN
    activation from the kernel's ACT_FNS and is a build-time constant.

    sharded_plan computes the same kernel operands from the two complementary
    1/ep slices their consumers read, plus one small expert-count all-gather.
    It changes routing-plan construction and, where the slab tables are
    built by run copy (a TensorCore-table chip at prefill sizes), the routing
    payload and how both tables are built; never the core kernel.

    agq_min_local_tokens is the local token count at or above which the
    activation all-gather is enqueued ahead of the slab scatters. It is a
    build-time constant.

    token_replica_groups lists ordered groups of device-mesh indices whose
    x and gating rows are identical (for example, a TP group). Each member
    routes and computes a disjoint slice, then gathers the combined outputs
    within its group to restore the input row order. Expert sharding stays
    unchanged. None means singleton groups with no token replication.

    mesh_ep_ranks names the EP rank at every device-mesh index. A non-identity
    order relabels only the selected expert ids after top-k, keeping the full
    router-logit tensor in its original order.

    stage splits the layer at the activation all-gather so the caller can do
    that gather itself, outside this program and in another device order.
    "fused" (the default) is the whole layer. "route" returns (q, weights,
    payload), each sharded on the mesh axis: this shard's wire rows [rows,
    hidden // 128, 128], its router weights [rows, topk] f32 and its
    routing payload [1, width] i32, where rows is replica_wire_rows(...) and
    width the exchange width at that many rows -- padded past what the layer
    uses so a caller can size them without the layer's own layout rules.
    "compute" takes the same operands as
    "fused" plus routed = (q_g, weights, payload), where q_g is every
    shard's q concatenated on axis 0, and returns what "fused" returns.
    gather_positions[i] is the block of q_g holding mesh index i's rows;
    None means mesh order.

    w1_ / w2_scales_expert_second_minor say that scale table's device layout
    is {2,0,1}. The kernel then reads it as [blocks, E, N]. A wrong flag
    gives the same output, but copies the table on every call.

    use_route_kernel runs the routing exchange and routing plan -- the
    payload all-gather, the sharded plan, the transport/count/visit tables
    and both slab tables -- as one TensorCore Pallas kernel (route_plan.py)
    where its shape conditions hold, in place of the XLA collective, the
    plan's small XLA ops and the SparseCore slab scatters. Same tables, bit
    for bit. Only the fused stage reads it, and not where the slab tables
    are built by run copy; elsewhere it is ignored.

    hash_topk_ids [tokens, topk] i32 replaces the router's selection with
    expert ids the caller already chose -- DeepSeek-V4's bottom layers look
    theirs up in a static table indexed by token id rather than scoring the
    gate. The gate logits are still required and still scored: the selection
    comes from the table but the WEIGHTS are the scores at the selected ids,
    which is what the reference hash router does. Everything downstream of
    selection -- renormalization, the routed scale, the empty-row mask,
    dispatch, the matmuls and the combine -- is the top-k path unchanged.
    """
    form = weight_form(weight_format)
    rhs_qb = QB4 if rhs_qb is None else int(rhs_qb)
    # The weights themselves, against the format they were named as. This
    # validated only that the SCALES matched, which was largely
    # self-limiting while fp8 and fp4 were the whole table: four-bit weights
    # stream as packed u32 words, so a wrong format name died on the
    # ref-level bitcast or on a shape mismatch soon after. int8 and bf16
    # declare IDENTICAL slab shapes and differ only in element size, one
    # byte against two, so naming one and passing the other is a half-slab
    # read with correct-looking shapes all the way down. This is the
    # documented public entry, so the check belongs where the operands come
    # in rather than only in the serving adapter above it.
    for name, w in (("w1", w1), ("w2", w2)):
        actual = weight_format_of_dtype(w.dtype)
        if actual != weight_format:
            raise ValueError(
                f"weight format {weight_format!r} takes "
                f"{jnp.dtype(form.weight_dtype).name} expert weights and "
                f"{name} is {jnp.dtype(w.dtype).name}"
                f"{f', which is the {actual!r} form' if actual else ''}"
            )
    if form.has_scales != (w1_scale is not None):
        raise ValueError(
            f"weight format {weight_format!r} carries "
            f"{form.scale_layout} weight scales and w1_scale is "
            f"{'present' if w1_scale is not None else 'absent'}"
        )
    if (w1_scale is None) != (w2_scale is None):
        raise ValueError("both weight scales are supplied together or neither is")
    T, hidden = x.shape
    e_total = w1.shape[0]
    inter = w1.shape[2] // 2
    # Where the weight scales' layout is fixed: [E, N] per output channel,
    # [E, blocks, N] per contraction block, which is what the kernel's own
    # operands are. The scales are constants of the weights, so whatever
    # prepares the weights gives them that shape once; a reshape here would
    # instead stand between the parameter and the kernel call on every call,
    # and it is a layout change rather than free. A table carrying a
    # loader's singleton axes is refused rather than reshaped.
    if form.has_scales:
        ndim = 3 if form.scale_layout == "per_contraction_block" else 2
        for name, s, n in (
            ("w1_scale", w1_scale, 2 * inter),
            ("w2_scale", w2_scale, hidden),
        ):
            if s.ndim != ndim or s.shape[0] != e_total or s.shape[-1] != n:
                want = (e_total, "blocks", n) if ndim == 3 else (e_total, n)
                raise ValueError(
                    f"{name} layout {tuple(s.shape)} is not the "
                    f"{form.scale_layout} form {want} the kernel "
                    f"takes"
                )
    if (
        w1_scales_expert_second_minor or w2_scales_expert_second_minor
    ) and form.scale_layout != "per_contraction_block":
        raise ValueError(
            "w1_ / w2_scales_expert_second_minor describe [E, blocks, N] scale "
            f"tables; weight format {weight_format!r} has {form.scale_layout} "
            "scales"
        )
    (ax,) = mesh.axis_names
    ep = mesh.shape[ax]
    if mesh_ep_ranks is not None:
        mesh_ep_ranks = tuple(int(rank) for rank in mesh_ep_ranks)
        if tuple(sorted(mesh_ep_ranks)) != tuple(range(ep)):
            raise ValueError(
                "mesh_ep_ranks must be a permutation of "
                f"range({ep}); got {mesh_ep_ranks}"
            )
    if stage not in ("fused", "route", "compute"):
        raise ValueError(f"stage must be fused, route or compute; got {stage!r}")
    if (routed is not None) != (stage == "compute"):
        raise ValueError('routed is passed exactly when stage == "compute"')
    if gather_positions is not None:
        gather_positions = tuple(int(i) for i in gather_positions)
        if stage != "compute" or tuple(sorted(gather_positions)) != tuple(range(ep)):
            raise ValueError(
                "gather_positions must be a permutation of "
                f"range({ep}) on the compute stage; got {gather_positions}"
            )
    g_local = e_total // ep
    if T % ep or gating.shape != (T, e_total):
        raise ValueError(
            "input and gating rows must agree and partition evenly over EP"
        )
    token_layout = TokenReplicaLayout.create(
        ep=ep,
        input_rows=T // ep,
        groups=token_replica_groups,
        row_alignment=U32_SUBLANE_TILE,
    )
    t_local = token_layout.local_rows
    # agq_min_local_tokens defaults to 1024. Measured, not chosen: +2.80% at
    # t_local 2048 and -0.01 / -7.81 / -1.92 / -1.94% at 1024 / 256 / 64 / 32,
    # because the scatters lose ~90 us of cover to buy a ~129 us hoist and
    # only the largest shape's plan is long enough to pay for it.
    # route pads its outputs to these rows, which the torch op's fake can size
    # without a guard on the token count; compute drops the padding again.
    t_wire = replica_wire_rows(T // ep, len(token_layout.groups[0]), U32_SUBLANE_TILE)
    T = ep * t_local
    P = jax.sharding.PartitionSpec
    use_moonep = bool(
        moonep_slots > 0
        and stage == "fused"
        and t_local >= moonep_min_local_tokens
        and weight_format is WeightFormat.FP8
        and not w1_scales_expert_second_minor
        and not w2_scales_expert_second_minor
    )
    g_phys = g_local + moonep_slots if use_moonep else g_local
    e_phys = ep * g_phys
    stride_bound = ragged_stride_bound(T, topk, e_phys, capacity)
    if ragged_stride is None:
        ragged_stride = stride_bound
    if block is None:
        block = routing_block(t_local, topk)
    if ragged_stride % capacity != 0:
        raise ValueError(
            f"ragged_stride must be a multiple of capacity {capacity}; got "
            f"{ragged_stride}. Pass {stride_bound}."
        )
    if ragged_stride < stride_bound:
        raise ValueError(
            f"ragged_stride {ragged_stride} is below the no-drop bound "
            f"{stride_bound}, so one shard's slab could bleed into the "
            f"next. Pass {stride_bound} or more."
        )
    has_w1_bias = w1_bias is not None
    has_w2_bias = w2_bias is not None
    has_score_bias = score_bias is not None
    has_hash_ids = hash_topk_ids is not None
    if scoring_fn not in SCORING_FNS:
        raise ValueError(f"scoring_fn must be one of {SCORING_FNS}; got {scoring_fn!r}")
    if has_score_bias and score_bias.shape != (e_total,):
        raise ValueError(
            f"score_bias must be one value per global expert, [{e_total}]; "
            f"got {tuple(score_bias.shape)}"
        )
    if has_hash_ids:
        if hash_topk_ids.shape != (x.shape[0], topk):
            raise ValueError(
                f"hash_topk_ids must be one expert id per token slot, "
                f"[{x.shape[0]}, {topk}]; got {tuple(hash_topk_ids.shape)}"
            )
        if not jnp.issubdtype(hash_topk_ids.dtype, jnp.integer):
            raise ValueError(
                "hash_topk_ids are expert ids and must be an integer dtype; "
                f"got {jnp.dtype(hash_topk_ids.dtype).name}"
            )
    kfn = build_fused_ep_moe_kernel(
        g_local=g_phys,
        g_mig=moonep_slots if use_moonep else 0,
        overlapped_mig=use_moonep,
        capacity=capacity,
        hidden=hidden,
        inter=inter,
        ep=ep,
        ragged_rows_alloc=ragged_stride,
        weight_format=weight_format,
        rhs_qb=rhs_qb,
        act_fn=act_fn,
        has_w1_bias=has_w1_bias,
        has_w2_bias=has_w2_bias,
        w1s_expert_second_minor=w1_scales_expert_second_minor,
        w2s_expert_second_minor=w2_scales_expert_second_minor,
    )
    moonep_planner = (
        build_pallas_moonep_planner(
            ep=ep,
            e_total=e_total,
            b_slots=moonep_slots,
            h_hot=moonep_h_hot,
            cap=t_local * topk,
            min_mig_tokens=int(t_local * topk * moonep_min_mig_frac),
        )
        if use_moonep
        else None
    )
    # How the two slab tables are built, read off the same device record as
    # the kernel's VMEM budget: on a chip whose small SparseCore does not take
    # the scatter-add (see TENSORCORE_TABLES_MAX_SC_SUBCORES) they are built on
    # the TensorCore: the token-gather table is a sort and the scale slab a
    # lookup, each where it fits, and any scatter left is a set; otherwise both
    # tables stay scatter-adds. The mesh in the cache key below already pins
    # the chip; the choices are in the key as well, so a caller that forces
    # one (a test, an A/B) never gets another's body.
    tables_on_tensorcore = slab_tables_on_tensorcore()
    slab_by_set = tables_on_tensorcore
    # The activation-scale slab by lookup through the token-gather table
    # (build_act_scale_slab): where the rows are quantized and their
    # per-token scales fit in SMEM.
    scale_by_lookup = bool(
        tables_on_tensorcore and form.quantized_activations and scale_slab_fits(T)
    )
    # The token-gather table by sort (shard_token_gather_sorted): where the
    # sort keys fit in int32.
    gather_by_sort = bool(
        tables_on_tensorcore and token_gather_sort_fits(T, topk, e_total=e_phys, ep=ep)
    )
    # Both tables by one run copy (build_slab_run_copy) where the step routes
    # enough pairs per expert for it to beat the sort and the lookup
    # (slab_run_copy_pays, which says why per expert): every shard sends
    # its pairs sorted by expert, each with its token's number and scale, and
    # the receiver copies (expert, source) runs. The plan it reads is the
    # sharded builder's counts; the expert ids it no longer receives fed only
    # slab_row, which neither table reads here. Only the fused stage: the
    # split stages read this shard's expert ids back out of the payload. The
    # copy holds both streams and both tables in VMEM, so a step past that
    # budget keeps the sort and the lookup (slab_run_copy_fits).
    tables_by_run_copy = bool(
        tables_on_tensorcore
        and form.quantized_activations
        and sharded_plan
        and stage == "fused"
        and slab_run_copy_pays(T, topk, e_total=e_phys)
        and slab_run_copy_fits(t_local, topk, ep, ragged_stride)
    )
    if tables_by_run_copy:
        gather_by_sort = scale_by_lookup = False
        logger.info_once(
            "fused_ep_moe_v2: both slab tables by run copy "
            "(at least %d routed pairs per expert)",
            SLAB_RUN_COPY_MIN_PAIRS_PER_EXPERT,
        )
    else:
        logger.info_once(
            "fused_ep_moe_v2: token-gather table by %s, scale slab by %s; "
            "slab scatters (where left) by scatter-%s",
            "sort" if gather_by_sort else "scatter",
            (
                ("lookup" if scale_by_lookup else "scatter")
                if form.quantized_activations
                else "none"
            ),
            "set" if slab_by_set else "add",
        )

    layout = _exchange_layout(
        t_local, topk, e_phys, form.quantized_activations, per_pair=tables_by_run_copy
    )
    wire_width = _exchange_layout(t_wire, topk, e_phys, form.quantized_activations)[-1]
    # The routing exchange and plan as one TensorCore kernel (route_plan.py):
    # the same tables either plan builds, where the kernel's shape conditions
    # hold. Only the fused stage's body reads it; everything else keeps the
    # XLA form below. Not under the run copy: its exchange carries
    # sender-sorted pairs in a per-pair layout the kernel does not read.
    route_kernel = bool(
        use_route_kernel
        and not use_moonep
        and not tables_by_run_copy
        and route_plan_supported(
            ep=ep,
            e_total=e_phys,
            t_local=t_local,
            topk=topk,
            block=block,
            tile_m=capacity,
            shard_stride=ragged_stride,
        )
    )
    if use_route_kernel:
        logger.info_once(
            "fused_ep_moe_v2: routing exchange and plan by the TensorCore "
            "route-plan kernel: %s (ep=%d experts=%d t_local=%d topk=%d)",
            route_kernel,
            ep,
            e_total,
            t_local,
            topk,
        )

    def unpack_operands(scales_gating_biases):
        """(w1 scale, w2 scale, gate, hash ids, score bias, bias iterator)."""
        # The scales come before the gating logits and the biases after
        # them, which is the operand order the scaled formats have always
        # had: a format that supplies no scales drops them out of the middle
        # rather than moving anything that stayed.
        operands = iter(scales_gating_biases)
        w1s_l = next(operands) if form.has_scales else None
        w2s_l = next(operands) if form.has_scales else None
        # A bitcast for a table already laid out expert-second-minor; see
        # above.
        if w1_scales_expert_second_minor:
            assert w1s_l is not None
            w1s_l = jnp.transpose(w1s_l, (1, 0, 2))
        if w2_scales_expert_second_minor:
            assert w2s_l is not None
            w2s_l = jnp.transpose(w2s_l, (1, 0, 2))
        gate_l = next(operands)
        hash_l = next(operands) if has_hash_ids else None
        score_bias_l = next(operands) if has_score_bias else None
        return w1s_l, w2s_l, gate_l, hash_l, score_bias_l, operands

    def quantize_local(x_l, rank_l, gate_l, hash_l):
        """Split this shard's rows out of a replica group and quantize them.

        Returns the split gate and hash ids, the wire rows [t_local, lane
        blocks, 128] and their row scale (None where unquantized).
        """
        # This shard's index arrives as data, not from `lax.axis_index`: that
        # lowers to `partition-id`, which the SPMD partitioner rejects when
        # torch_tpu recompiles this module through its jax.export bridge.
        me = rank_l[0, 0]
        x_l = token_layout.split(x_l, me)
        gate_l = token_layout.split(gate_l, me, fill_value=-jnp.inf)
        if hash_l is not None:
            hash_l = token_layout.split(hash_l, me)
        if len(token_layout.groups[0]) > 1 and form.quantized_activations:
            # Slicing fused into rowquant changes BF16 rounding on TPU.
            # Keep this boundary only for quantized replicated inputs.
            x_l = lax.optimization_barrier(x_l)
        rows_bf16 = x_l.astype(jnp.bfloat16)
        if form.quantized_activations:
            q_l, row_scale_l = rowquant_fp8(rows_bf16)
        else:
            # The rows go on the wire as they arrived. There is no scale to
            # carry, so nothing downstream builds or ships one.
            q_l, row_scale_l = rows_bf16, None
        q_l = q_l.reshape(t_local, hidden // HIDDEN_LANE_BLOCK, HIDDEN_LANE_BLOCK)
        return gate_l, hash_l, q_l, row_scale_l

    def select_routes(gate_l, hash_l, score_bias_l):
        """Top-k, router weights, and this shard's routing payload.

        Returns the router weights [t_local, topk], the flat routing payload
        _pack_routing_exchange builds, and the local pair blocks and their
        histogram the routing plan reads alongside the gathered payload.
        The run-copy form's payload numbers the tokens, so it needs `me`.
        """
        scores = _apply_scoring_fn(gate_l, scoring_fn)
        select_rows = MAX_ROUTING_BLOCK
        while t_local % select_rows:
            select_rows //= 2
        if hash_l is not None:
            # The selection was made by the caller's table, so the selector
            # does not run at all; the weights are still the scores at the
            # selected ids, which is the only thing the selector would have
            # contributed here.
            topk_idx = hash_l.astype(jnp.int32)
            topk_weights = jnp.take_along_axis(scores, topk_idx, axis=-1)
        elif score_bias_l is None:
            topk_weights, topk_idx = pallas_select(
                scores, topk=topk, block_rows=select_rows
            )
        else:
            # Selection is based on (scores + score_bias_l); the weights come
            # from the scores.
            topk_weights, topk_idx = pallas_select(
                scores + score_bias_l.astype(jnp.float32)[None, :],
                topk=topk,
                block_rows=select_rows,
                weight_scores=scores,
            )
        topk_idx = _relabel_expert_ids_to_mesh_order(
            topk_idx, g_local=g_local, mesh_ep_ranks=mesh_ep_ranks
        )
        # A row of scores carrying no real value routes nowhere. It was
        # dropped by arithmetic accident: the selector gives every slot of
        # such a row a large negative sentinel, and the renormalization below
        # divided by their sum, which OVERFLOWED float32 to -inf and so
        # returned exactly zero. That outcome is a property of the
        # accumulation dtype and the association order, not of the design --
        # a wider accumulator, a reassociating compiler pass, or a different
        # renormalization would silently turn such a row from dropped into
        # routed at full weight to expert zero. Mask it explicitly instead.
        # gate_l is checked too: under sigmoid/sqrtsoftplus a -inf logit scores
        # a finite 0, so replica padding would otherwise pass the score check.
        row_routes = _row_routes(scores, gate_l)
        if renormalize:
            denom = jnp.maximum(topk_weights.sum(axis=-1, keepdims=True), 1e-20)
            topk_weights = topk_weights / jnp.where(row_routes, denom, 1.0)
        if routed_scaling_factor != 1.0:
            topk_weights = topk_weights * jnp.float32(routed_scaling_factor)
        topk_weights = jnp.where(row_routes, topk_weights, 0.0)
        topk_idx = jnp.where(row_routes, topk_idx, jnp.int32(e_total))
        return topk_weights, topk_idx, row_routes

    def select_local(gate_l, hash_l, score_bias_l, row_scale_l, me=None):
        """Route one shard'''s tokens and pack the gather / sort tables."""
        topk_weights, topk_idx, row_routes = select_routes(gate_l, hash_l, score_bias_l)
        return pack_selected(topk_idx, topk_weights, row_scale_l, row_routes, me=me)

    def pack_selected(eff_idx, topk_weights, row_scale_l, row_routes, me=None):
        local_blocks = eff_idx.astype(jnp.int32).reshape(t_local * topk // block, block)
        block_hist = pair_block_hist(local_blocks, e_phys)
        scale_bits_l = (
            None
            if row_scale_l is None
            else (
                lax.bitcast_convert_type(
                    row_scale_l[:, 0].astype(jnp.float32), jnp.int32
                )
            )
        )
        if tables_by_run_copy:
            assert me is not None and scale_bits_l is not None
            tokens_s, scales_s = sender_sorted_pairs(
                local_blocks, me, t_local=t_local, topk=topk, scale_bits=scale_bits_l
            )
            packed = _pack_routing_exchange(
                tokens_s, scales_s, block_hist.sum(axis=0), layout
            )
        else:
            packed = _pack_routing_exchange(
                local_blocks.reshape(-1), scale_bits_l, block_hist.sum(axis=0), layout
            )
        return topk_weights, packed, local_blocks, block_hist, row_routes

    def expert_ffn_and_combine(
        q_g,
        planned,
        topk_weights,
        row_routes,
        rank_l,
        w1_l,
        w2_l,
        w1s_l,
        w2s_l,
        bias_it,
        out_dtype,
        *,
        mig_tables=None,
        mig_recv_ge=None,
        any_migrated=None,
    ):
        """The fused expert kernel and the combine, over one shard's routing plan."""
        recv_rows = align_up(t_local * topk + (ROWBLK - 1) * e_phys, ROWBLK)
        w1b_k = next(bias_it).reshape(g_local, 2 * inter) if has_w1_bias else None
        w2b_k = next(bias_it).reshape(g_local, hidden) if has_w2_bias else None
        if use_moonep and mig_recv_ge is not None:
            has_mig = (
                any_migrated[0] != jnp.int32(0)
                if any_migrated is not None
                else jnp.bool_(True)
            )
            if has_w1_bias and w1b_k is not None:
                b1_base = w1b_k
                b1_mig = lax.cond(
                    has_mig,
                    lambda _: lax.all_gather(b1_base, ax, axis=0, tiled=True)[
                        mig_recv_ge
                    ],
                    lambda _: jnp.zeros(
                        (moonep_slots, *b1_base.shape[1:]), dtype=b1_base.dtype
                    ),
                    operand=None,
                )
                w1b_k = jnp.concatenate([b1_base, b1_mig], axis=0)
            if has_w2_bias and w2b_k is not None:
                b2_base = w2b_k
                b2_mig = lax.cond(
                    has_mig,
                    lambda _: lax.all_gather(b2_base, ax, axis=0, tiled=True)[
                        mig_recv_ge
                    ],
                    lambda _: jnp.zeros(
                        (moonep_slots, *b2_base.shape[1:]), dtype=b2_base.dtype
                    ),
                    operand=None,
                )
                w2b_k = jnp.concatenate([b2_base, b2_mig], axis=0)
        visit_order = (
            moonep_local_first_visit_list(
                planned.expert_rows, epn=g_local, g_local=g_phys
            )
            if use_moonep
            else planned.visit
        )
        if use_moonep and mig_tables is not None:
            r0_sle_m, r0_dr_m, r0_ds_m, r1_ss_m, r1_dr_m, r1_ds_m, cnt4 = mig_tables
            n_local_active = jnp.sum(
                (planned.expert_rows[:g_local] > 0).astype(jnp.int32)
            )
            mid_trigger = jnp.minimum(jnp.int32(4), jnp.right_shift(n_local_active, 1))
            mig_tables_full = (
                r0_sle_m,
                r0_dr_m,
                r0_ds_m,
                r1_ss_m,
                r1_dr_m,
                r1_ds_m,
                jnp.concatenate([cnt4, mid_trigger.reshape(1)], axis=0),
            )
        else:
            mig_tables_full = None
        arrivals, arrival_scales = kfn(
            planned.kernel_tables,
            planned.token_gather,
            planned.expert_rows,
            planned.slab_base,
            q_g,
            planned.scale_slab,
            w1_l,
            w2_l,
            w1s_l,
            w2s_l,
            w1b_k,
            w2b_k,
            mig_tables=mig_tables_full,
            recv_rows=recv_rows,
            visit=visit_order,
            counts=planned.counts,
            rank=rank_l,
        )
        combined = _combine_arrivals(
            arrivals,
            arrival_scales,
            planned.pos,
            planned.mirror_pos,
            topk_weights,
            out_dtype,
        )
        # A row that routed nowhere read arrival rows nobody wrote; its weight is
        # zero, but zero times an unwritten NaN is not.
        combined = jnp.where(row_routes, combined, jnp.zeros_like(combined))
        return token_layout.restore(combined, ax)

    def compute_local(
        q_g,
        exchange,
        local_blocks,
        block_hist,
        topk_weights,
        row_routes,
        rank_l,
        w1_l,
        w2_l,
        w1s_l,
        w2s_l,
        bias_it,
        out_dtype,
        *,
        mig_tables=None,
        mig_recv_ge=None,
        any_migrated=None,
    ):
        """Plan, kernel and combine over the gathered rows and payload."""
        planned, q_g = xla_route_plan(
            exchange,
            local_blocks,
            block_hist,
            rank_l[0, 0],
            ep=ep,
            e_total=e_phys,
            t_local=t_local,
            topk=topk,
            block=block,
            tile_m=capacity,
            shard_stride=ragged_stride,
            layout=layout,
            quantized=form.quantized_activations,
            sharded_plan=sharded_plan,
            tables_by_run_copy=tables_by_run_copy,
            gather_by_sort=gather_by_sort,
            scale_by_lookup=scale_by_lookup,
            slab_by_set=slab_by_set,
            gather_positions=gather_positions,
            q_g=q_g,
            agq_min_local_tokens=agq_min_local_tokens,
        )
        return expert_ffn_and_combine(
            q_g,
            planned,
            topk_weights,
            row_routes,
            rank_l,
            w1_l,
            w2_l,
            w1s_l,
            w2s_l,
            bias_it,
            out_dtype,
            mig_tables=mig_tables,
            mig_recv_ge=mig_recv_ge,
            any_migrated=any_migrated,
        )

    def local_fn(x_l, rank_l, w1_l, w2_l, *scales_gating_biases):
        """One shard's half of the layer: route, dispatch, kernel, combine."""
        w1s_l, w2s_l, gate_l, hash_l, score_bias_l, bias_it = unpack_operands(
            scales_gating_biases
        )
        gate_l, hash_l, q_l, row_scale_l = quantize_local(x_l, rank_l, gate_l, hash_l)
        q_g = lax.all_gather(q_l, ax, axis=0, tiled=True)
        if use_moonep:
            assert moonep_planner is not None
            me = rank_l[0, 0]
            topk_weights, topk_idx, row_routes = select_routes(
                gate_l, hash_l, score_bias_l
            )
            # Exclude masked/padded rows (sentinel == e_total) from load counts.
            tpe_local = (
                jnp.zeros((e_total + 1,), dtype=jnp.int32)
                .at[topk_idx.reshape(-1)]
                .add(1)[:e_total]
            )
            tpe_all = lax.all_gather(tpe_local, ax)
            tpe_prefix = jnp.cumsum(tpe_all, axis=0) - tpe_all
            expert_count = jnp.sum(tpe_all, axis=0)
            group_tokens = jnp.sum(expert_count.reshape(ep, g_local), axis=1)
            (
                split_e_ids,
                split_alloc_end,
                split_phys_id,
                rdma_recv_ge,
                r0_sle,
                r0_dr,
                r0_ds,
                r1_ss,
                r1_dr,
                r1_ds,
                r0_ns,
                r0_nr,
                r1_ns,
                r1_nr,
                any_migrated,
            ) = moonep_planner(expert_count, group_tokens)
            mig_recv_ge = rdma_recv_ge[me]
            has_mig = any_migrated[0] != jnp.int32(0)
            if form.has_scales:
                assert w1s_l is not None and w2s_l is not None
                s1_base, s2_base = w1s_l, w2s_l
                s1_mig, s2_mig = lax.cond(
                    has_mig,
                    lambda _: (
                        lax.all_gather(s1_base, ax, axis=0, tiled=True)[mig_recv_ge],
                        lax.all_gather(s2_base, ax, axis=0, tiled=True)[mig_recv_ge],
                    ),
                    lambda _: (
                        jnp.zeros(
                            (moonep_slots, *s1_base.shape[1:]), dtype=s1_base.dtype
                        ),
                        jnp.zeros(
                            (moonep_slots, *s2_base.shape[1:]), dtype=s2_base.dtype
                        ),
                    ),
                    operand=None,
                )
                w1s_l = jnp.concatenate([s1_base, s1_mig], axis=0)
                w2s_l = jnp.concatenate([s2_base, s2_mig], axis=0)
            phys_idx = remap_topk_to_phys(
                topk_idx,
                tpe_prefix[me],
                split_e_ids,
                split_alloc_end,
                split_phys_id,
                any_migrated,
                epn=g_local,
                b_slots=moonep_slots,
                e_total=e_total,
                e_phys=e_phys,
            )
            topk_weights, packed, local_blocks, block_hist, row_routes = pack_selected(
                phys_idx, topk_weights, row_scale_l, row_routes, me=me
            )
            mig_tables = (
                r0_sle[me],
                r0_dr[me],
                r0_ds[me],
                r1_ss[me],
                r1_dr[me],
                r1_ds[me],
                jnp.stack([r0_ns[me], r0_nr[me], r1_ns[me], r1_nr[me]]),
            )
        else:
            mig_tables = None
            mig_recv_ge = None
            any_migrated = None
            topk_weights, packed, local_blocks, block_hist, row_routes = select_local(
                gate_l, hash_l, score_bias_l, row_scale_l, me=rank_l[0, 0]
            )
        if route_kernel:
            planned = build_route_plan(
                ep=ep,
                e_total=e_total,
                t_local=t_local,
                topk=topk,
                block=block,
                tile_m=capacity,
                shard_stride=ragged_stride,
                layout=layout,
                quantized=form.quantized_activations,
            )(packed, rank_l)
            return expert_ffn_and_combine(
                q_g,
                planned,
                topk_weights,
                row_routes,
                rank_l,
                w1_l,
                w2_l,
                w1s_l,
                w2s_l,
                bias_it,
                x_l.dtype,
            )
        exchange = lax.all_gather(packed, ax, axis=0, tiled=True).reshape(
            ep, layout[-1]
        )
        return compute_local(
            q_g,
            exchange,
            local_blocks,
            block_hist,
            topk_weights,
            row_routes,
            rank_l,
            w1_l,
            w2_l,
            w1s_l,
            w2s_l,
            bias_it,
            x_l.dtype,
            mig_tables=mig_tables,
            mig_recv_ge=mig_recv_ge,
            any_migrated=any_migrated,
        )

    def route_fn(x_l, rank_l, w1_l, w2_l, *scales_gating_biases):
        """stage="route": the wire rows, router weights and payload."""
        del w1_l, w2_l
        _, _, gate_l, hash_l, score_bias_l, _ = unpack_operands(scales_gating_biases)
        gate_l, hash_l, q_l, row_scale_l = quantize_local(x_l, rank_l, gate_l, hash_l)
        topk_weights, packed, *_ = select_local(
            gate_l, hash_l, score_bias_l, row_scale_l
        )
        pad = t_wire - t_local
        q_l = jnp.pad(q_l, ((0, pad), (0, 0), (0, 0)))
        topk_weights = jnp.pad(topk_weights, ((0, pad), (0, 0)))
        packed = jnp.pad(packed, (0, wire_width - layout[-1]))
        return q_l, topk_weights, packed[None, :]

    def compute_fn(x_l, rank_l, w1_l, w2_l, *scales_gating_biases_routed):
        """stage="compute": the layer from route's outputs, rows gathered."""
        *scales_gating_biases, q_g, topk_weights, packed = scales_gating_biases_routed
        w1s_l, w2s_l, _, _, _, bias_it = unpack_operands(scales_gating_biases)
        # Every block of q_g carries route's padding rows; drop them so token
        # t sits at row t of the mesh-order layout the kernel indexes.
        q_g = q_g.reshape(ep, t_wire, *q_g.shape[1:])[:, :t_local].reshape(
            ep * t_local, *q_g.shape[1:]
        )
        topk_weights = topk_weights[:t_local]
        packed = packed[:, : layout[-1]]
        exchange = lax.all_gather(packed, ax, axis=0, tiled=True).reshape(
            ep, layout[-1]
        )
        local_blocks = packed[0, : t_local * topk].reshape(
            t_local * topk // block, block
        )
        block_hist = pair_block_hist(local_blocks, e_total)
        # select_local sends every pair of a row that routes nowhere to
        # e_total, so the payload carries row_routes without another operand.
        row_routes = jnp.any(
            local_blocks.reshape(t_local, topk) != e_total, axis=-1, keepdims=True
        )
        return compute_local(
            q_g,
            exchange,
            local_blocks,
            block_hist,
            topk_weights,
            row_routes,
            rank_l,
            w1_l,
            w2_l,
            w1s_l,
            w2s_l,
            bias_it,
            x_l.dtype,
        )

    # The biases ride the same expert-axis sharding as the weights they
    # belong to, so no shard ever holds a bias for an expert it does not own.
    bias_args = tuple(b for b in (w1_bias, w2_bias) if b is not None)
    scale_args = (w1_scale, w2_scale) if form.has_scales else ()
    # `rank` rides the mesh axis so each shard reads its own index out of it.
    # A caller that is going through torch_tpu MUST pass it as a real operand:
    # an arange built here is a constant of the traced function, and sharding a
    # jit-internal constant compiles to `dynamic-slice(constant, partition-id)`
    # -- which XLA then refuses when the module is recompiled for one device
    # ("partitionId instruction is not supported for SPMD partitioning").
    # Under plain `jax.jit` with a mesh the constant form is fine, so the
    # default keeps the device tests and any JAX-native caller working.
    if rank is None:
        rank = jnp.arange(ep, dtype=jnp.int32).reshape(ep, 1)
    # The score bias is the one operand that is NOT sharded on the mesh axis:
    # it is indexed by GLOBAL expert id and every shard scores the full
    # expert set, so `P()` hands each shard the whole [e_total] vector.
    # Sharding it would give each shard a 1/ep slice of the experts and
    # silently bias the wrong ones.
    score_bias_args = (score_bias,) if has_score_bias else ()
    hash_args = (hash_topk_ids,) if has_hash_ids else ()
    in_specs = (
        (P(ax),) * (5 + len(scale_args) + len(hash_args))
        + (P(),) * len(score_bias_args)
        + (P(ax),) * len(bias_args)
    )
    args = (
        (x, rank, w1, w2)
        + scale_args
        + (gating,)
        + hash_args
        + score_bias_args
        + bias_args
    )
    if routed is not None:
        args += tuple(routed)
        in_specs += (P(ax),) * len(routed)
    NS = jax.sharding.NamedSharding
    args = tuple(jax.device_put(a, NS(mesh, sp)) for a, sp in zip(args, in_specs))
    # local_fn closes over config-static values only -- the per-call data
    # are the shard_map arguments -- so this key is exact.
    key = (
        mesh,
        T,
        hidden,
        e_total,
        inter,
        topk,
        bool(renormalize),
        capacity,
        block,
        ragged_stride,
        weight_format,
        rhs_qb,
        act_fn,
        mesh_ep_ranks,
        token_layout,
        bool(sharded_plan),
        x.dtype,
        w1.dtype,
        w2.dtype,
        form.has_scales and w1_scale.dtype,
        gating.dtype,
        has_w1_bias and w1_bias.dtype,
        has_w2_bias and w2_bias.dtype,
        scoring_fn,
        has_score_bias and cast(jax.Array, score_bias).dtype,
        has_hash_ids and hash_topk_ids.dtype,
        float(routed_scaling_factor),
        stage,
        gather_positions,
        bool(w1_scales_expert_second_minor),
        bool(w2_scales_expert_second_minor),
        slab_by_set,
        scale_by_lookup,
        gather_by_sort,
        tables_by_run_copy,
        agq_min_local_tokens,
        route_kernel,
        use_moonep,
        moonep_slots,
        float(moonep_min_mig_frac),
        moonep_h_hot,
    )
    body, out_specs = {
        "fused": (local_fn, P(ax)),
        "route": (route_fn, (P(ax),) * 3),
        "compute": (compute_fn, P(ax)),
    }[stage]
    sm = _LAYER_SM_CACHE.get(key)
    if sm is None:
        with _LAYER_SM_CACHE_LOCK:
            sm = _LAYER_SM_CACHE.get(key)
            if sm is None:
                sm = jax.shard_map(
                    body,
                    mesh=mesh,
                    in_specs=in_specs,
                    out_specs=out_specs,
                    check_vma=False,
                )
                _LAYER_SM_CACHE[key] = sm
    return sm(*args)
