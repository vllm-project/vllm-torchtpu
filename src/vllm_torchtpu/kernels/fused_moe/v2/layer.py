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

import functools
import threading
from typing import cast

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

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
    fp4_scale_rows,
    local_slab_rows,
    pair_block_hist,
    pow2_shift,
    ragged_stride_bound,
    routing_block,
    shard_count_vector,
    shard_expert_slabs,
    shard_push_tables_in_rows,
    shard_token_gather,
    shard_transport_tables_in_blocks,
    token_gather_window_rows,
    weight_form,
    weight_format_of_dtype,
)
from vllm_torchtpu.kernels.fused_moe.v2.kernel import (
    build_combine_kernel,
    build_fused_ep_moe_kernel,
    combine_step_tokens,
    rowquant_fp8,
)
from vllm_torchtpu.kernels.fused_moe.v2.plan_kernel import (
    PlanShape,
    plan_kernel_fits,
    routing_plan,
)
from vllm_torchtpu.kernels.fused_moe.v2.preprocessing import PreprocessTopology
from vllm_torchtpu.kernels.fused_moe.v2.router_ops import (
    finalize_normalized_router,
    normalized_router_block_rows,
    pallas_select,
    select_finalize_normalized_router,
)
from vllm_torchtpu.kernels.fused_moe.v2.token_parallel import (
    TokenReplicaLayout,
    replica_wire_rows,
)
from vllm_torchtpu.kernels.quantized_matmul.shared_expert import (
    silu_and_mul_with_clamp,
)
from vllm_torchtpu.kernels.quantized_matmul.util import (
    quantize_tensor,
    xla_quantized_matmul_rows,
)

# The scoring functions the router can apply to the gate logits. These
# mirror `layers/adapter/moe_routing._apply_scoring_fn` exactly.
SCORING_FNS = ("softmax", "sigmoid", "sqrtsoftplus")


def _shared_expert_mid(x_q, x_scale, w13, s13, *, out_dtype, limit):
    """The shared expert from its quantized rows to its down matmul's
    quantized input (see fused_ep_moe_v2's shared_gate_up)."""
    gate_up = xla_quantized_matmul_rows(x_q, x_scale, w13, s13, out_dtype)
    gate, up = jnp.split(gate_up, 2, axis=-1)
    return quantize_tensor(silu_and_mul_with_clamp(gate, up, limit), w13.dtype)


def _unwritten(shape, dtype, owner):
    """A device buffer no op writes, for a caller that writes every element.

    `owner` (any array of the caller's, never read) makes each call distinct:
    identical operand-less calls are merged into one buffer across layers,
    and every layer's in-place writes into it after the first then cost a copy
    of the whole buffer.
    """
    return pl.pallas_call(
        lambda owner_ref, out: None,
        out_shape=jax.ShapeDtypeStruct(shape, dtype),
        in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        name="unwritten",
    )(owner)


def _apply_scoring_fn(logits, scoring_fn, *, specialize_softplus=False):
    """Gate logits -> f32 routing scores."""
    scores = logits.astype(jnp.float32)
    if scoring_fn == "softmax":
        return jax.nn.softmax(scores, axis=-1)
    if scoring_fn == "sigmoid":
        return jax.nn.sigmoid(scores)
    if scoring_fn == "sqrtsoftplus":
        if specialize_softplus:
            return jnp.sqrt(
                jnp.maximum(scores, jnp.float32(0))
                + jnp.log1p(jnp.exp(-jnp.abs(scores)))
            )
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


# Largest (lookups x mirror sublanes) one-hot the scale lookup builds; above
# it the 2-D gather stays (only the DSpark draft envelope, 720 x 264, is
# measured).
_ONEHOT_SCALE_MAX_CELLS = 1 << 19


def _lookup_row_scales(arrival_scales, scl, shift):
    """``arrival_scales[scl >> shift, scl & (tile_m - 1)]``, bit for bit.

    For small mirrors the gather lowers to slow scalar reads, so the row is
    picked by a one-hot matmul instead. An f32 matmul would spread one NaN of
    the table over a whole column (0 * NaN = NaN), and unwritten mirror
    entries can be NaN, so the matmul runs on the f32 bit pattern split into
    two 16-bit halves: each is an exact small integer in f32, a one-hot row
    picks it exactly at HIGHEST precision, and the lane is selected in
    integers. NaN payloads, infinities, -0.0 and denormals come back intact.
    """
    sublanes, tile_m = arrival_scales.shape
    sub = jnp.right_shift(scl, shift)
    lane = scl & (tile_m - 1)
    if (
        arrival_scales.dtype != jnp.float32
        or scl.size * sublanes > _ONEHOT_SCALE_MAX_CELLS
    ):
        return arrival_scales[sub, lane]
    shape = scl.shape
    sub, lane = sub.reshape(-1), lane.reshape(-1)
    raw = lax.bitcast_convert_type(arrival_scales, jnp.uint32)
    halves = jnp.concatenate(
        [(raw >> 16).astype(jnp.float32), (raw & 0xFFFF).astype(jnp.float32)], axis=1
    )
    hit = (sub[:, None] == jnp.arange(sublanes, dtype=sub.dtype)[None]).astype(
        jnp.float32
    )
    picked = jnp.dot(hit, halves, precision=lax.Precision.HIGHEST).astype(jnp.uint32)
    word = (picked[:, :tile_m] << 16) | picked[:, tile_m:]
    keep = lane[:, None] == jnp.arange(tile_m, dtype=lane.dtype)[None]
    word = jnp.sum(jnp.where(keep, word, jnp.uint32(0)), axis=1, dtype=jnp.uint32)
    return lax.bitcast_convert_type(word, jnp.float32).reshape(shape)


def _combine_arrivals(
    arrivals,
    arrival_scales,
    pos,
    mirror_pos,
    topk_weights,
    out_dtype,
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
    Everywhere else the gather is not offloaded and there is no round trip to
    remove, so the fused XLA epilogue below stays.

    Both paths fold the arrival row's scale and the router weight into one
    coefficient over K * t_local values, so each of the K * t_local * hidden
    elements is multiplied once rather than twice.
    """
    t_local, topk = pos.shape
    recv_rows, lane_blocks, lanes = arrivals.shape
    mirror_sublanes, tile_m = arrival_scales.shape
    hidden = lane_blocks * lanes
    # A gather clamps an out-of-range index to the last one; a DMA does not,
    # and a sublane index clamped on its own would pair the last sublane with
    # the wrong lane. Neither position is ever negative.
    rows = jnp.minimum(pos, recv_rows - 1)
    shift = pow2_shift(tile_m, "the mirror's lane count")
    scl = jnp.minimum(mirror_pos, mirror_sublanes * tile_m - 1)
    row_scales = _lookup_row_scales(arrival_scales, scl, shift)
    coef = row_scales * topk_weights.astype(jnp.float32)
    if combine_step_tokens(t_local):
        combine = build_combine_kernel(
            t_local=t_local,
            topk=topk,
            hidden=hidden,
            lane_blocks=lane_blocks,
            wire_dtype=arrivals.dtype,
            out_dtype=out_dtype,
        )
        return combine(arrivals, coef, rows)
    rows_fp8 = arrivals[pos.T.reshape(-1)]  # f8 [K*t, lane blocks, 128]
    coef_k = coef.T.reshape(-1)  # k-major [K*t_local]
    terms = []
    for k in range(topk):
        slot_rows = lax.slice(
            rows_fp8, (k * t_local, 0, 0), ((k + 1) * t_local, lane_blocks, lanes)
        )
        slot_coef = lax.slice(coef_k, (k * t_local,), ((k + 1) * t_local,))
        terms.append(slot_rows.astype(jnp.float32) * slot_coef[:, None, None])
    return sum(terms).astype(out_dtype).reshape(t_local, hidden)


def _exchange_layout(t_local, topk, e_total, quantized):
    """(scale offset, count offset, width) of the flat routing payload.

    ONE all-gather carries everything the other shards need to know about
    this shard's tokens: the selections, the row scales the wire quantized
    them by, and the per-expert pair counts the routing plan exchanges. The
    plan's own count collective disappears into this one, and the selections
    arrive already flat -- the pair grid the plan reads is a reshape of the
    gathered payload rather than a [T, topk] array whose 10 live lanes sit in
    a 128-lane tile.

    Section starts and total width are aligned to ``HIDDEN_LANE_BLOCK`` so
    every unpack slice is a view and the SparseCore-offloaded all-gather
    operates on lane-aligned rows even when ``e_total`` includes spare slots
    that are not a multiple of 128: an expert layout with spare slots (392 or
    416 physical experts) was the first odd count, and the unaligned gather
    failed XLA's offload-collective config builder at compile time
    (offload_collective_config_builder.h:236). Padding the tail keeps every
    existing width exactly as it was.
    """
    idx = align_up(t_local * topk, HIDDEN_LANE_BLOCK)
    scale = align_up(t_local, HIDDEN_LANE_BLOCK) if quantized else 0
    return idx, idx + scale, align_up(idx + scale + e_total, HIDDEN_LANE_BLOCK)


def _pack_routing_exchange(pairs, scale_bits, counts, layout):
    """The flat i32 payload: pairs [t*K], row-scale bits [t], counts [E].

    The router weight stays local: the destination combine applies it in f32
    from its own copy, so the wire never carries it.
    """
    scale_at, count_at, width = layout
    parts = [pairs, jnp.zeros((scale_at - pairs.size,), jnp.int32)]
    if scale_bits is not None:
        parts += [
            scale_bits,
            jnp.zeros((count_at - scale_at - scale_bits.size,), jnp.int32),
        ]
    parts += [counts, jnp.zeros((width - count_at - counts.size,), jnp.int32)]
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


def _to_slots(topk_idx, expert_slot, row_base, *, onehot=False):
    """Selected global ids [rows, K] -> slots under an [experts, R] table.

    Row r's selection of e takes replica (row_base + r) mod (replicas of e),
    so a replicated expert's rows split evenly over its copies within every
    step. Positions are kept, so the k combine terms keep their order.

    `onehot` reads the selected expert's table row through one one-hot
    matmul instead of two gathers: XLA offloads a small gather to the
    SparseCore and the TensorCore waits for it, while this is one small dot.
    Same values: each output is one table entry (< 2**24) times 1.0 at
    HIGHEST precision.
    """
    experts, replicas = expert_slot.shape
    n_rep = jnp.sum(expert_slot >= 0, axis=1, dtype=jnp.int32)
    e = jnp.clip(topk_idx, 0, experts - 1)
    token = row_base + lax.broadcasted_iota(jnp.int32, topk_idx.shape, 0)
    # TODO(Wenqin): Modulo replica selection suits flat all-to-all fabrics
    # (e.g., NVLink), but on TPU it ignores ICI topology and local-rank
    # locality; explore topology-aware replica routing later.
    if not onehot:
        replica = lax.rem(token, jnp.take(n_rep, e, axis=0))
        flat = e * replicas + replica
        return jnp.take(expert_slot.reshape(-1), flat, axis=0)
    hit = (e.reshape(-1, 1) == jnp.arange(experts, dtype=jnp.int32)).astype(jnp.float32)
    rows = jnp.concatenate([n_rep[:, None], expert_slot], axis=1).astype(jnp.float32)
    picked = jnp.dot(hit, rows, precision=lax.Precision.HIGHEST).astype(jnp.int32)
    replica = lax.rem(token.reshape(-1), picked[:, 0])
    slot = jnp.sum(
        jnp.where(
            replica[:, None] == jnp.arange(replicas, dtype=jnp.int32), picked[:, 1:], 0
        ),
        axis=1,
    )
    return slot.reshape(topk_idx.shape).astype(jnp.int32)


def _to_slots_by_pair(topk_idx, expert_slot, row_base, *, tokens, slots):
    """`_to_slots(..., onehot=True)`, bit for bit, with the pairs on lanes.

    The [rows * K, experts] one-hot and the [rows * K, replicas] picks of
    `_to_slots` keep a handful of live lanes per row, padded to full tiles,
    and its integer remainder is emulated per element. Here the table is
    transposed so the pairs run along lanes, its entries (slot + 1, replica
    count) go through one bfloat16 matmul as bytes (each output one byte
    times 1.0: exact), and the replica is token - floor((token + 0.5) / n) * n
    in float32, exact for token < 2**20 and n <= replicas (the quotient sits
    at least 0.5 / n from an integer). n == 0 takes the token itself, as the
    integer remainder by zero does. `tokens` bounds row_base + rows and
    `slots` the table's entries, both static; past those ranges it is
    `_to_slots` itself.
    """
    experts, replicas = expert_slot.shape
    rows, k = topk_idx.shape
    if tokens >= 2**20 or slots >= 2**16 - 1 or replicas >= 2**16:
        return _to_slots(topk_idx, expert_slot, row_base, onehot=True)
    pairs = rows * k
    e = jnp.clip(topk_idx, 0, experts - 1).reshape(1, pairs)
    token = (row_base + lax.broadcasted_iota(jnp.int32, (rows, k), 0)).reshape(1, pairs)
    n_rep = jnp.sum(expert_slot >= 0, axis=1, dtype=jnp.int32)
    table = jnp.concatenate([n_rep[None, :], (expert_slot + 1).T], axis=0)
    hit = (lax.broadcasted_iota(jnp.int32, (experts, pairs), 0) == e).astype(
        jnp.bfloat16
    )
    planes = jnp.concatenate([table & 255, table >> 8], axis=0).astype(jnp.bfloat16)
    picked = jnp.dot(planes, hit, preferred_element_type=jnp.float32).astype(jnp.int32)
    picked = picked[: replicas + 1] | (picked[replicas + 1 :] << 8)
    n = picked[:1]
    nf = jnp.maximum(n, 1).astype(jnp.float32)
    quot = jnp.floor((token.astype(jnp.float32) + 0.5) / nf).astype(jnp.int32)
    replica = jnp.where(n == 0, token, token - quot * n)
    slot = jnp.sum(
        jnp.where(
            replica == lax.broadcasted_iota(jnp.int32, (replicas, pairs), 0),
            picked[1:] - 1,
            0,
        ),
        axis=0,
    )
    return slot.reshape(rows, k)


def _repeat_bits(bits, repeats):
    """jnp.repeat(bits, repeats) for i32 `bits` [n] as one one-hot matmul
    over the four bytes of each word.

    XLA spells the repeat as a [n, repeats] broadcast (one word in each
    128-lane row) and then flattens it; this builds the lane-dense
    [n / 128, 128 * repeats] result directly. Exact for any bit pattern: each
    output is one byte (< 256, exact in bf16) times 1.0, summed with zeros in
    f32.
    """
    (n_in,) = bits.shape
    lanes = HIDDEN_LANE_BLOCK
    n = align_up(n_in, lanes)
    bits = jnp.pad(bits, (0, n - n_in))
    shifts = 8 * jnp.arange(4, dtype=jnp.int32)[:, None, None]
    planes = (
        jnp.right_shift(bits.reshape(1, n // lanes, lanes), shifts) & 255
    ).reshape(4 * n // lanes, lanes)
    spread = (
        jnp.arange(lanes * repeats, dtype=jnp.int32)[None, :] // repeats
        == jnp.arange(lanes, dtype=jnp.int32)[:, None]
    ).astype(jnp.bfloat16)
    out = jnp.dot(
        planes.astype(jnp.bfloat16), spread, preferred_element_type=jnp.float32
    ).astype(jnp.int32)
    out = out.reshape(4, n // lanes, lanes * repeats)
    word = out[0] | (out[1] << 8) | (out[2] << 16) | (out[3] << 24)
    return word.reshape(n * repeats)[: n_in * repeats]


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


def _unpermute_load_to_ep_rank_order(counts, *, g_local, mesh_ep_ranks):
    """Reorder a ``[e_total]`` slot-count vector from mesh order to EP-rank order."""
    if mesh_ep_ranks is None:
        return counts
    ep = len(mesh_ep_ranks)
    if tuple(mesh_ep_ranks) == tuple(range(ep)):
        return counts
    inv = [mesh_ep_ranks.index(r) for r in range(ep)]
    return counts.reshape(ep, g_local)[jnp.asarray(inv, dtype=jnp.int32)].reshape(-1)


# Local tokens at or above which the activation all-gather is enqueued ahead
# of the slab scatters. Measured, not chosen: +2.80% at t_local 2048 and
# -0.01 / -7.81 / -1.92 / -1.94% at 1024 / 256 / 64 / 32, because the scatters
# lose ~90 us of cover to buy a ~129 us hoist and only the largest shape's
# plan is long enough to pay for it.
AGQ_MIN_LOCAL_TOKENS = 1024


def density_build_kwargs(e_total, e_logical, ep, num_tokens, topk, capacity):
    """Builder kwargs that keep an expert layout's density choices those of
    the unplaced build, or {} when the layout adds no slots.

    A layout's spare (staging) slots never hold rows, and replicas split an
    expert's rows without adding any, so a shard's rows spread over its
    logical experts: occupied_slots is that count, and density_rows_alloc is
    the slab the same token bucket gets without the extra slots
    (kernel.density_choices).
    """
    g_local = e_total // ep
    occupied_slots = min(g_local, -(-e_logical // ep))
    if occupied_slots == g_local:
        return {}
    return {
        "occupied_slots": occupied_slots,
        "density_rows_alloc": ragged_stride_bound(
            num_tokens, topk, e_logical, capacity
        ),
    }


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
    scoring_fn="softmax",
    score_bias=None,
    hash_topk_ids=None,
    expert_slot=None,
    expert_load=None,
    routed_scaling_factor=1.0,
    token_replica_groups=None,
    logical_intermediate_size=None,
    stage="fused",
    routed=None,
    gather_positions=None,
    preprocess_topology: PreprocessTopology | None = None,
    plan_kernel: bool = False,
    dispatch_chunks: int = 1,
    shared_gate_up=None,
    shared_limit=None,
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
    The fp4 tables may instead come row-padded and flat, [experts * rows,
    2 * inter] and [experts * rows, hidden] with rows from
    host.fp4_scale_rows(K, rhs_qb, padded=True), which reads the same values
    and keeps a per-call relayout of the tables out of the program.
    Both are taken in the kernel's own operand layout, so a table shaped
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
    It changes routing-plan construction only, never the core kernel.
    plan_kernel builds that sharded plan in one Pallas kernel (plan_kernel.py)
    where plan_kernel_fits admits the shape, with the same kernel operands;
    other shapes, and the SparseCore pair scatter, keep the XLA plan.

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

    hash_topk_ids [tokens, topk] i32 replaces the router's selection with
    expert ids the caller already chose -- DeepSeek-V4's bottom layers look
    theirs up in a static table indexed by token id rather than scoring the
    gate. The gate logits are still required and still scored: the selection
    comes from the table but the WEIGHTS are the scores at the selected ids,
    which is what the reference hash router does. Everything downstream of
    selection -- renormalization, the routed scale, the empty-row mask,
    dispatch, the matmuls and the combine -- is the top-k path unchanged.

    score_bias is [experts] f32, replicated, or [tokens, experts] f32 sharded
    like gating when the bias differs per token. Either way it shifts only
    the selection.

    expert_slot [experts, R] i32, replicated, places the experts: the
    weights' expert axis is in SLOT order, and row e lists the slots holding
    global expert e, padded with -1 past its last replica. A token's
    selection of e goes to replica (global token row) mod (replicas of e), so
    a replicated expert's rows split evenly over its copies. The gating and
    score_bias stay [.., experts] while the weights have ep * slots-per-shard
    rows. Selection -- top-k or the hash table, its ties, its weights and the
    order of the k slots -- runs on global ids exactly as without it; only the
    selected ids are mapped to slots before dispatch. Each token therefore
    gets the same experts and the same arithmetic, on whichever shard holds
    them. None is the identity: slot e holds expert e.

    expert_load [e_total] i32, replicated, is a routed-row accumulator: with
    it the layer returns (output, expert_load + this step's rows per physical
    slot), the counts every shard already holds from the routing exchange.
    The caller donates the operand and writes the result back (fused stage
    only). None leaves the program as it is.

    dispatch_chunks splits the activation all-gather (fused stage) into that
    many all-gathers of consecutive local row ranges, each fed by the row
    quantization of its own range only. A producer that computes the layer
    input range by range then has each range's gather in flight while it
    computes the next. The chunks' gathers land end to end in one buffer and
    only the token-gather index follows them; values are unchanged.

    shared_gate_up (w13, s13), replicated, is the per-channel FP8 gate/up
    projection of the layer's shared expert, with swiglu limit
    `shared_limit` (fused stage only). The layer also returns, last, the
    expert's down-projection input for this shard's rows, quantized: the
    pair `quantize_tensor(h, w13.dtype)` of h = the clamped SiLU-and-mul of
    `xla_quantized_matmul(x, w13, s13)`, op for op what the model's MLP
    computes before its down matmul (whose weight has w13's dtype). All of
    it but the row quantization of x runs while the expert kernel's pushes
    are on the wire (the kernel's split build).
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
    #
    # The four-bit tables also come in one more form, the row-padded flat
    # [E * rows, N] of host.fp4_scale_rows: a 2-D device buffer has only one
    # layout, so unlike the 3-D table it cannot be stored in a layout the
    # kernel then has to undo on every call. Both tables take the same form.
    pad_scale_rows = (
        form.has_scales
        and form.scale_layout == "per_contraction_block"
        and w1_scale.ndim == 2
    )
    if pad_scale_rows:
        for name, s, k, n in (
            ("w1_scale", w1_scale, hidden, 2 * inter),
            ("w2_scale", w2_scale, inter, hidden),
        ):
            want = (e_total * fp4_scale_rows(k, rhs_qb, padded=True), n)
            if tuple(s.shape) != want:
                raise ValueError(
                    f"{name} layout {tuple(s.shape)} is not the row-padded "
                    f"flat per_contraction_block form {want} the kernel "
                    "takes"
                )
    elif form.has_scales:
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
    # Global experts the router scores; without a layout, one slot each.
    e_router = gating.shape[1] if expert_slot is not None else e_total
    if T % ep or gating.shape != (T, e_router):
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
    # route pads its outputs to these rows, which the torch op's fake can size
    # without a guard on the token count; compute drops the padding again.
    t_wire = replica_wire_rows(T // ep, len(token_layout.groups[0]), U32_SUBLANE_TILE)
    T = ep * t_local
    P = jax.sharding.PartitionSpec
    stride_bound = ragged_stride_bound(T, topk, e_total, capacity)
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
    has_expert_slot = expert_slot is not None
    if scoring_fn not in SCORING_FNS:
        raise ValueError(f"scoring_fn must be one of {SCORING_FNS}; got {scoring_fn!r}")
    if has_score_bias and score_bias.shape not in (
        (e_router,),
        (gating.shape[0], e_router),
    ):
        raise ValueError(
            f"score_bias must be one value per global expert, [{e_router}], "
            f"or one such row per token; got {tuple(score_bias.shape)}"
        )
    row_bias = score_bias is not None and score_bias.ndim == 2
    if has_expert_slot and (
        expert_slot.ndim != 2
        or expert_slot.shape[0] != e_router
        or expert_slot.dtype != jnp.int32
        or e_total < e_router
    ):
        raise ValueError(
            f"expert_slot must be i32 [{e_router}, replicas] over {e_total} "
            f"slots; got {jnp.dtype(expert_slot.dtype).name}"
            f"{tuple(expert_slot.shape)}"
        )
    has_shared = shared_gate_up is not None
    if has_shared and (
        len(shared_gate_up) != 2 or shared_limit is None or stage != "fused"
    ):
        raise ValueError(
            "shared_gate_up is (w13, s13) with a shared_limit, on the fused stage"
        )
    has_expert_load = expert_load is not None
    if has_expert_load:
        if stage != "fused":
            raise ValueError("expert_load is accumulated by the fused stage only")
        if expert_load.shape != (e_total,) or expert_load.dtype != jnp.int32:
            raise ValueError(
                f"expert_load must be i32 [{e_total}], one count per physical "
                f"slot; got {jnp.dtype(expert_load.dtype).name}"
                f"{tuple(expert_load.shape)}"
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
    from vllm_torchtpu.kernels.fused_moe.v2.preprocessing import (
        supports_activation_gather,
    )
    from vllm_torchtpu.kernels.fused_moe.v2.scatter import can_scatter_pair

    use_split_sc = (
        preprocess_topology is not None
        and stage == "fused"
        and weight_format == WeightFormat.FP4
        and supports_activation_gather(t_local * hidden)
        and can_scatter_pair(
            T * topk,
            ragged_stride,
            act_scale_slab_rows(ragged_stride) * HIDDEN_LANE_BLOCK,
        )
    )

    dispatch_chunks = int(dispatch_chunks)
    if dispatch_chunks > 1 and (
        stage != "fused"
        or use_split_sc
        or t_local % (dispatch_chunks * U32_SUBLANE_TILE)
    ):
        raise ValueError(
            f"dispatch_chunks={dispatch_chunks} needs the fused stage without "
            f"the split-SparseCore gather and {t_local} local rows divisible "
            f"into chunks of whole {U32_SUBLANE_TILE}-row tiles"
        )
    chunk_rows = t_local // dispatch_chunks

    layout = _exchange_layout(t_local, topk, e_total, form.quantized_activations)
    plan_shape = PlanShape(
        ep=ep,
        e_total=e_total,
        topk=topk,
        t_local=t_local,
        block=block,
        tile_m=capacity,
        shard_stride=ragged_stride,
        scale_at=layout[0],
        count_at=layout[1],
        width=layout[2],
    )
    # The plan kernel stands in for the sharded XLA plan, not for the
    # SparseCore pair scatter, which builds the token gather and scale slab
    # its own way.
    use_plan_kernel = (
        plan_kernel
        and bool(sharded_plan)
        and form.quantized_activations
        and not use_split_sc
        and plan_kernel_fits(plan_shape)
    )
    kfn = build_fused_ep_moe_kernel(
        g_local=g_local,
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
        pad_scale_rows=pad_scale_rows,
        logical_intermediate_size=logical_intermediate_size,
        **({"packed_tables": True} if use_plan_kernel else {}),
        # A layout's spare (staging) slots never hold rows: estimate density
        # over the logical experts per shard, with the unplaced slab.
        **density_build_kwargs(e_total, e_router, ep, T, topk, capacity),
    )

    wire_width = _exchange_layout(t_wire, topk, e_total, form.quantized_activations)[-1]

    def unpack_operands(scales_gating_biases):
        """(w1 scale, w2 scale, gate, hash ids, score bias, expert slot,
        expert load, shared gate/up, bias iterator)."""
        # The scales come before the gating logits and the biases after
        # them, which is the operand order the scaled formats have always
        # had: a format that supplies no scales drops them out of the middle
        # rather than moving anything that stayed.
        operands = iter(scales_gating_biases)
        if pad_scale_rows:
            # [G * rows, N] -> [G, rows, N]: whole sublane tiles per expert,
            # so this is a bitcast of the operand rather than a relayout.
            w1s_l = next(operands).reshape(
                g_local, fp4_scale_rows(hidden, rhs_qb, padded=True), 2 * inter
            )
            w2s_l = next(operands).reshape(
                g_local, fp4_scale_rows(inter, rhs_qb, padded=True), hidden
            )
        else:
            w1s_l = next(operands) if form.has_scales else None
            w2s_l = next(operands) if form.has_scales else None
        gate_l = next(operands)
        hash_l = next(operands) if has_hash_ids else None
        score_bias_l = next(operands) if has_score_bias else None
        expert_slot_l = next(operands) if has_expert_slot else None
        expert_load_l = next(operands) if has_expert_load else None
        shared_l = tuple(next(operands) for _ in range(2)) if has_shared else None
        return (
            w1s_l,
            w2s_l,
            gate_l,
            hash_l,
            score_bias_l,
            expert_slot_l,
            expert_load_l,
            shared_l,
            operands,
        )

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
        if dispatch_chunks > 1:
            # One quantization per chunk, so a chunk's gather waits on its
            # own rows only. Each chunk is quantized from a buffer of its own
            # (the barrier): a slice fused into the row quantization rounds
            # differently from the whole-batch quantization it replaces.
            chunks = [
                quantize_rows(
                    lax.optimization_barrier(
                        rows_bf16[c * chunk_rows : (c + 1) * chunk_rows]
                    )
                )
                for c in range(dispatch_chunks)
            ]
            q_l = [q for q, _ in chunks]
            row_scale_l = (
                jnp.concatenate([scale for _, scale in chunks])
                if form.quantized_activations
                else None
            )
        else:
            q_l, row_scale_l = quantize_rows(rows_bf16)
        return gate_l, hash_l, q_l, row_scale_l

    def quantize_rows(rows_bf16):
        """Wire rows [rows, lane blocks, 128] and their row scale."""
        if form.quantized_activations:
            q, row_scale = rowquant_fp8(rows_bf16)
        else:
            # The rows go on the wire as they arrived. There is no scale to
            # carry, so nothing downstream builds or ships one.
            q, row_scale = rows_bf16, None
        q = q.reshape(-1, hidden // HIDDEN_LANE_BLOCK, HIDDEN_LANE_BLOCK)
        return q, row_scale

    def join_tail(q_g, q_tail):
        """q_g with the last dispatch chunk's gathered rows written in."""
        return lax.dynamic_update_slice_in_dim(
            q_g, q_tail, (dispatch_chunks - 1) * ep * chunk_rows, 0
        )

    def chunk_major_rows(rows):
        """Token numbers (shard-major) as rows of the dispatch chunks'
        gathers taken end to end: chunk, then shard, then row in chunk."""
        src = rows // t_local
        t = rows - src * t_local
        chunk = t // chunk_rows
        return chunk * (ep * chunk_rows) + src * chunk_rows + (t - chunk * chunk_rows)

    def select_local(gate_l, hash_l, score_bias_l, row_scale_l, expert_slot_l, rank_l):
        """Top-k, router weights, and this shard's routing payload.

        Returns the router weights [t_local, topk], the flat routing payload
        _pack_routing_exchange builds, and the local pair blocks and their
        histogram the routing plan reads alongside the gathered payload.
        """
        me = rank_l[0, 0]
        if row_bias:
            score_bias_l = token_layout.split(score_bias_l, me)
        select_rows = MAX_ROUTING_BLOCK
        while t_local % select_rows:
            select_rows //= 2
        normalized_rows = normalized_router_block_rows(
            gate_l,
            topk=topk,
            scoring_fn=scoring_fn,
            renormalize=renormalize,
            has_bias=score_bias_l is not None,
            has_hash=hash_l is not None,
        )
        scores = _apply_scoring_fn(
            gate_l, scoring_fn, specialize_softplus=normalized_rows is not None
        )
        if normalized_rows is not None:
            select_rows = normalized_rows
        # A placed layer maps logical ids to slots between selection and
        # finalization (`_to_slots`), so it takes the unfused route: the
        # fused finalize writes the invalid-id sentinel, which `_to_slots`
        # would clip onto a real expert's slot.
        fused_finalize = (
            normalized_rows is not None
            and expert_slot_l is None
            and (
                mesh_ep_ranks is None
                or tuple(mesh_ep_ranks) == tuple(range(len(mesh_ep_ranks)))
            )
        )
        # Mask invalid IDs only after remapping: the sentinel is not an expert.
        if fused_finalize:
            assert score_bias_l is not None
            topk_weights, topk_idx, row_routes = select_finalize_normalized_router(
                scores + score_bias_l.astype(jnp.float32),
                scores,
                gate_l,
                scale=routed_scaling_factor,
                invalid_id=e_total,
            )
        else:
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
                    scores + score_bias_l.astype(jnp.float32),
                    topk=topk,
                    block_rows=select_rows,
                    weight_scores=scores,
                    normalize=normalized_rows is not None,
                )
            if expert_slot_l is not None:
                # Selection ran on global ids; only now do they become slots. A
                # replicated expert's rows split over its copies by global row
                # (see _to_slots).
                topk_idx = _to_slots_by_pair(
                    topk_idx, expert_slot_l, me * t_local, tokens=T, slots=e_total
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
            if normalized_rows is not None:
                topk_weights, topk_idx, row_routes = finalize_normalized_router(
                    gate_l,
                    topk_weights,
                    topk_idx,
                    scale=routed_scaling_factor,
                    invalid_id=e_total,
                )
            else:
                row_routes = _row_routes(scores, gate_l)
                if renormalize:
                    denom = jnp.maximum(topk_weights.sum(axis=-1, keepdims=True), 1e-20)
                    topk_weights = topk_weights / jnp.where(row_routes, denom, 1.0)
                if routed_scaling_factor != 1.0:
                    topk_weights = topk_weights * jnp.float32(routed_scaling_factor)
                topk_weights = jnp.where(row_routes, topk_weights, 0.0)
                topk_idx = jnp.where(row_routes, topk_idx, jnp.int32(e_total))
        # A count of the masked rows would be the other half of this: an
        # incident today is degraded output against a completely clean log.
        # It is not added here because the only in-trace channel for it,
        # jax.debug.print, makes the program refuse to lower for TPU from a
        # host, which is how this repository verifies that a change served
        # the same program. A counter belongs in a metrics channel outside
        # the trace.
        # One all-gather carries the indices, the row scales where the rows
        # were quantized, and the per-expert pair counts the routing plan
        # would otherwise exchange in a collective of its own.
        local_blocks = topk_idx.astype(jnp.int32).reshape(
            t_local * topk // block, block
        )
        block_hist = pair_block_hist(local_blocks, e_total)
        scale_bits_l = (
            None
            if row_scale_l is None
            else (
                lax.bitcast_convert_type(
                    row_scale_l[:, 0].astype(jnp.float32), jnp.int32
                )
            )
        )
        packed = _pack_routing_exchange(
            local_blocks.reshape(-1), scale_bits_l, block_hist.sum(axis=0), layout
        )
        return topk_weights, packed, local_blocks, block_hist, row_routes

    def finish(
        q_g,
        kernel_tables,
        token_gather,
        scale_slab,
        expert_rows,
        slab_base,
        visit,
        counts,
        pos,
        mirror_pos,
        topk_weights,
        row_routes,
        rank_l,
        w1_l,
        w2_l,
        w1s_l,
        w2s_l,
        bias_it,
        out_dtype,
        updated_load,
        overlap,
    ):
        """Kernel and combine from the routing plan's tables."""
        recv_rows = align_up(t_local * topk + (ROWBLK - 1) * e_total, ROWBLK)
        # The bias tables are per expert and per output channel on every
        # weight format, so they take one layout: [G, N].
        w1b_k = next(bias_it).reshape(g_local, 2 * inter) if has_w1_bias else None
        w2b_k = next(bias_it).reshape(g_local, hidden) if has_w2_bias else None
        arrivals, arrival_scales, *shared_out = kfn(
            kernel_tables,
            token_gather,
            expert_rows,
            slab_base,
            q_g,
            scale_slab,
            w1_l,
            w2_l,
            w1s_l,
            w2s_l,
            w1b_k,
            w2b_k,
            recv_rows=recv_rows,
            visit=visit,
            counts=counts,
            rank=rank_l,
            overlap=overlap,
        )
        combined = _combine_arrivals(
            arrivals,
            arrival_scales,
            pos,
            mirror_pos,
            topk_weights,
            out_dtype,
        )
        # A row that routed nowhere read arrival rows nobody wrote; its weight is
        # zero, but zero times an unwritten NaN is not.
        combined = jnp.where(row_routes, combined, jnp.zeros_like(combined))
        out = token_layout.restore(combined, ax)
        outs = (out,) + (() if updated_load is None else (updated_load,))
        outs += tuple(shared_out[0]) if shared_out else ()
        return outs if len(outs) > 1 else out

    def step_load(exchange, expert_load_l):
        """The accumulator plus the step's rows per physical slot in EP-rank
        order, summed over every source rank: identical on every shard, so
        the accumulator stays replicated."""
        if expert_load_l is None:
            return None
        rows_by_dest = _unpack_routing_exchange(
            exchange, layout, t_local, topk, e_total
        )[2]
        return expert_load_l + _unpermute_load_to_ep_rank_order(
            rows_by_dest.sum(axis=0).astype(jnp.int32),
            g_local=g_local,
            mesh_ep_ranks=mesh_ep_ranks,
        )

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
        expert_load_l=None,
        q_tail=None,
        overlap=None,
    ):
        """Plan, kernel and combine over the gathered rows and payload.

        q_tail, with chunked dispatch, is the last chunk's gather, not yet
        written into q_g. overlap is the kernel's (work, operands).
        """
        updated_load = step_load(exchange, expert_load_l)
        if use_plan_kernel:
            if q_tail is not None:
                q_g = join_tail(q_g, q_tail)
            plan = routing_plan(exchange, rank_l, plan_shape)
            token_gather = plan.token_gather
            if dispatch_chunks > 1:
                token_gather = token_gather.at[:ragged_stride].set(
                    chunk_major_rows(token_gather[:ragged_stride])
                )
            if gather_positions is not None:
                head = token_gather[:ragged_stride]
                src = head // t_local
                head = jnp.asarray(gather_positions, jnp.int32)[src] * t_local + (
                    head - src * t_local
                )
                token_gather = token_gather.at[:ragged_stride].set(head)
            return finish(
                q_g,
                (plan.packed,),
                token_gather,
                plan.scale_slab,
                None,
                None,
                None,
                plan.count_lanes,
                plan.pos,
                plan.mirror_pos,
                topk_weights,
                row_routes,
                rank_l,
                w1_l,
                w2_l,
                w1s_l,
                w2s_l,
                bias_it,
                out_dtype,
                updated_load,
                overlap,
            )
        me = rank_l[0, 0]
        pairs_g, scale_bits_g, rows_by_dest = _unpack_routing_exchange(
            exchange, layout, t_local, topk, e_total
        )
        gathered = GatheredPairs(
            expert_blocks=pairs_g.reshape(T * topk // block, block),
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
            tile_m=capacity,
            shard_stride=ragged_stride,
        )
        if sharded_plan:
            routing = build_routing_tables_sharded(
                None, me, gathered=gathered, **plan_kw
            )
        else:
            routing = build_routing_tables(pairs_g.reshape(T, topk), **plan_kw)
        block_tables = shard_transport_tables_in_blocks(
            routing, me, e_total=e_total, ep=ep
        )
        row_tables = shard_push_tables_in_rows(routing, me, e_total=e_total, ep=ep)
        # Both slab tables scatter onto this shard's own slab. The rows of
        # the other shards are dropped where they are computed rather than
        # built into a replicated slab and sliced away afterwards.
        slab_row = local_slab_rows(routing, me, shard_stride=ragged_stride)
        # The two slab scatters and the activation all-gather are offloaded to
        # the SAME SparseCore. Ordering the scatters behind the collective
        # enqueues it 129 us earlier and costs them the cover they had; that
        # trade measures +2.80% at 2048 local tokens and negative at every
        # smaller shape, so it is taken only where the routing plan in front
        # of the collective is longer than the scatters behind it. Same bits
        # either way; only the queue moves.
        #
        # With chunked dispatch the barrier holds back the last chunk's gather
        # rather than its join into q_g: the scatters still queue behind the
        # last gather (the earlier ones are issued under the ranges after
        # them), and the join, a TensorCore copy reading nothing they write,
        # is left free to run inside their wait (compilation/moe_schedule.py
        # places it there).
        if not use_split_sc and t_local >= AGQ_MIN_LOCAL_TOKENS:
            if q_tail is None:
                slab_row, q_g = lax.optimization_barrier((slab_row, q_g))
            else:
                slab_row, q_tail = lax.optimization_barrier((slab_row, q_tail))
        if q_tail is not None:
            q_g = join_tail(q_g, q_tail)
        merged_scale_bits = None
        if use_split_sc:
            from vllm_torchtpu.kernels.fused_moe.v2.scatter import scatter_pair

            token_gather, merged_scale_bits = scatter_pair(
                slab_row,
                jnp.repeat(cast(jax.Array, scale_bits_g), topk),
                ragged_stride,
                act_scale_slab_rows(ragged_stride) * HIDDEN_LANE_BLOCK,
                topk,
            )
        else:
            token_gather = shard_token_gather(
                routing, me, shard_stride=ragged_stride, rows=slab_row
            )
        if dispatch_chunks > 1:
            token_gather = chunk_major_rows(token_gather)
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
        token_gather = jnp.pad(token_gather, (0, token_gather_window_rows(capacity)))
        # The activation row scale, scattered onto the slab row each routed
        # pair computes on. It exists only where the rows were quantized.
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
        if form.quantized_activations:
            scale_bits = _repeat_bits(cast(jax.Array, scale_bits_g), topk)
            scale_rows = act_scale_slab_rows(ragged_stride)
            scale_slab = lax.bitcast_convert_type(
                merged_scale_bits
                if merged_scale_bits is not None
                else (
                    jnp.zeros((scale_rows * HIDDEN_LANE_BLOCK,), jnp.int32)
                    .at[slab_row]
                    .add(scale_bits, mode="drop")
                ),
                jnp.float32,
            ).reshape(scale_rows, HIDDEN_LANE_BLOCK)
        else:
            scale_slab = None
        expert_rows, slab_base = shard_expert_slabs(routing, me, e_total=e_total, ep=ep)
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
        return finish(
            q_g,
            kernel_tables,
            token_gather,
            scale_slab,
            expert_rows,
            slab_base,
            visit,
            counts,
            pos,
            mirror_pos,
            topk_weights,
            row_routes,
            rank_l,
            w1_l,
            w2_l,
            w1s_l,
            w2s_l,
            bias_it,
            out_dtype,
            updated_load,
            overlap,
        )

    def local_fn(x_l, rank_l, w1_l, w2_l, *scales_gating_biases):
        """One shard's half of the layer: route, dispatch, kernel, combine."""
        (
            w1s_l,
            w2s_l,
            gate_l,
            hash_l,
            score_bias_l,
            expert_slot_l,
            expert_load_l,
            shared_l,
            bias_it,
        ) = unpack_operands(scales_gating_biases)
        gate_l, hash_l, q_l, row_scale_l = quantize_local(x_l, rank_l, gate_l, hash_l)
        overlap = None
        if shared_l is not None:
            w13, s13 = shared_l
            x_q, x_scale = quantize_tensor(x_l, w13.dtype)
            overlap = (
                functools.partial(
                    _shared_expert_mid, out_dtype=x_l.dtype, limit=shared_limit
                ),
                (x_q, x_scale, w13, s13),
            )
        q_tail = None
        if use_split_sc:
            from jax.experimental.compute_on import compute_on

            from vllm_torchtpu.kernels.fused_moe.v2.topology_all_gather import (
                all_gather,
            )

            q_g = all_gather(
                q_l, ax, (preprocess_topology.masks, preprocess_topology.wire_map)
            )
            with jax.named_scope("moe_early_ag_route"):
                topk_weights, packed, local_blocks, block_hist, row_routes = (
                    select_local(
                        gate_l, hash_l, score_bias_l, row_scale_l, expert_slot_l, rank_l
                    )
                )
            with jax.named_scope("moe_metadata_ag"):
                exchange = compute_on(
                    lambda p: lax.all_gather(p, ax, axis=0, tiled=True),
                    compute_type="tpu_sparsecore",
                    out_memory_spaces=jax.memory.Space.Device,
                    compiler_options={"sparse_core_config": {"core_ids": [0]}},
                )(packed).reshape(ep, layout[-1])
        else:
            if dispatch_chunks > 1:
                # Each chunk's gather is copied into its rows of one buffer as
                # it lands, the last one's in compute_local. The buffer is
                # never initialized (every row is written), and a concatenate
                # instead would be one more copy of all of them after the last
                # gather.
                q_g = _unwritten(
                    (ep * t_local,) + q_l[0].shape[1:], q_l[0].dtype, q_l[0]
                )
                for c, q in enumerate(q_l[:-1]):
                    q_g = lax.dynamic_update_slice_in_dim(
                        q_g,
                        lax.all_gather(q, ax, axis=0, tiled=True),
                        c * ep * chunk_rows,
                        0,
                    )
                q_tail = lax.all_gather(q_l[-1], ax, axis=0, tiled=True)
            else:
                q_g = lax.all_gather(q_l, ax, axis=0, tiled=True)
            topk_weights, packed, local_blocks, block_hist, row_routes = select_local(
                gate_l, hash_l, score_bias_l, row_scale_l, expert_slot_l, rank_l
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
            expert_load_l,
            q_tail,
            overlap,
        )

    def route_fn(x_l, rank_l, w1_l, w2_l, *scales_gating_biases):
        """stage="route": the wire rows, router weights and payload."""
        del w1_l, w2_l
        _, _, gate_l, hash_l, score_bias_l, expert_slot_l, _, _, _ = unpack_operands(
            scales_gating_biases
        )
        gate_l, hash_l, q_l, row_scale_l = quantize_local(x_l, rank_l, gate_l, hash_l)
        topk_weights, packed, *_ = select_local(
            gate_l, hash_l, score_bias_l, row_scale_l, expert_slot_l, rank_l
        )
        pad = t_wire - t_local
        q_l = jnp.pad(q_l, ((0, pad), (0, 0), (0, 0)))
        topk_weights = jnp.pad(topk_weights, ((0, pad), (0, 0)))
        packed = jnp.pad(packed, (0, wire_width - layout[-1]))
        return q_l, topk_weights, packed[None, :]

    def compute_fn(x_l, rank_l, w1_l, w2_l, *scales_gating_biases_routed):
        """stage="compute": the layer from route's outputs, rows gathered."""
        *scales_gating_biases, q_g, topk_weights, packed = scales_gating_biases_routed
        w1s_l, w2s_l, _, _, _, _, _, _, bias_it = unpack_operands(scales_gating_biases)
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
    # silently bias the wrong ones. A per-token bias rides with the gating
    # rows instead.
    score_bias_args = (score_bias,) if has_score_bias else ()
    hash_args = (hash_topk_ids,) if has_hash_ids else ()
    # Replicated for the same reason: it is indexed by global expert id.
    expert_slot_args = (expert_slot,) if has_expert_slot else ()
    expert_load_args = (expert_load,) if has_expert_load else ()
    # Replicated: every shard holds the whole shared expert.
    shared_args = tuple(shared_gate_up) if has_shared else ()
    in_specs = (
        (P(ax),) * (5 + len(scale_args) + len(hash_args))
        + (P(ax) if row_bias else P(),) * len(score_bias_args)
        + (P(),) * (len(expert_slot_args) + len(expert_load_args) + len(shared_args))
        + (P(ax),) * len(bias_args)
    )
    args = (
        (x, rank, w1, w2)
        + scale_args
        + (gating,)
        + hash_args
        + score_bias_args
        + expert_slot_args
        + expert_load_args
        + shared_args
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
        use_plan_kernel,
        x.dtype,
        w1.dtype,
        w2.dtype,
        form.has_scales and w1_scale.dtype,
        pad_scale_rows,
        gating.dtype,
        has_w1_bias and w1_bias.dtype,
        has_w2_bias and w2_bias.dtype,
        scoring_fn,
        has_score_bias and cast(jax.Array, score_bias).dtype,
        row_bias,
        has_hash_ids and hash_topk_ids.dtype,
        has_expert_slot and tuple(cast(jax.Array, expert_slot).shape),
        has_expert_load,
        float(routed_scaling_factor),
        stage,
        gather_positions,
        logical_intermediate_size,
        dispatch_chunks,
        has_shared and tuple((a.shape, a.dtype) for a in shared_args),
        float(shared_limit) if has_shared else None,
    )
    fused_specs = (
        (P(ax),)
        + ((P(),) if has_expert_load else ())
        + ((P(ax), P(ax)) if has_shared else ())
    )
    body, out_specs = {
        "fused": (local_fn, fused_specs if len(fused_specs) > 1 else P(ax)),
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
