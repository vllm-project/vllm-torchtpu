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

from vllm_torchtpu.kernels.collectives import tp_all_reduce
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
    absorb_list_entries,
    act_scale_slab_rows,
    align_up,
    build_routing_tables,
    build_routing_tables_sharded,
    expert_visit_list,
    local_slab_rows,
    pair_block_hist,
    pow2_shift,
    presum_absorbed,
    presum_supported,
    ragged_stride_bound,
    routing_block,
    shard_absorb_list,
    shard_count_vector,
    shard_expert_slabs,
    shard_push_tables_in_rows,
    shard_slab_scatter,
    shard_token_gather,
    shard_transport_tables_in_blocks,
    slab_scatter_buffer,
    slab_scatter_operands,
    slab_token_gather,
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
from vllm_torchtpu.kernels.fused_moe.v2.router_ops import pallas_select
from vllm_torchtpu.kernels.fused_moe.v2.token_parallel import (
    TokenReplicaLayout,
    replica_wire_rows,
)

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
    elements is multiplied once rather than twice. A slot with a zero router
    weight (a row that routed nowhere: its weights are zeroed) gets a zero
    coefficient and adds zero, not zero times the arrival row and mirror
    lane it reads, which nobody wrote.
    """
    t_local, topk = pos.shape
    recv_rows, lane_blocks, lanes = arrivals.shape
    mirror_sublanes, tile_m = arrival_scales.shape
    hidden = lane_blocks * lanes
    # A gather clamps an out-of-range index to the last one; a DMA does not,
    # and a sublane index clamped on its own would pair the last sublane with
    # the wrong lane. Neither position is ever negative.
    rows = jnp.minimum(pos, recv_rows - 1)
    coef = topk_weights.astype(jnp.float32)
    # An unquantized wire moves no scale mirror (the kernel's `moves_mirror`):
    # its row scales are all one.
    if arrivals.dtype != jnp.bfloat16:
        shift = pow2_shift(tile_m, "the mirror's lane count")
        scl = jnp.minimum(mirror_pos, mirror_sublanes * tile_m - 1)
        coef = coef * arrival_scales[jnp.right_shift(scl, shift), scl & (tile_m - 1)]
        # A routeless slot's mirror lane was never written either: keep its
        # coefficient the zero its weight is, not zero times that lane.
        coef = jnp.where(topk_weights != 0, coef, 0.0)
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
        c = slot_coef[:, None, None]
        terms.append(jnp.where(c != 0, slot_rows.astype(jnp.float32) * c, 0.0))
    return cast(jax.Array, sum(terms)).astype(out_dtype).reshape(t_local, hidden)


def _scores_at(scores, idx):
    """``jnp.take_along_axis(scores, idx, axis=-1)`` as a masked row sum on
    the TensorCore: one term per pick is the score, the rest are exact zeros,
    so each value is the gather's (a negative index wraps, one out of range
    reads NaN) as long as no score is -0.0, which the scoring functions
    (softmax, sigmoid, sqrtsoftplus) never give. XLA offloads that gather
    to the SparseCore, whose queue then holds it in front of the rows
    all-gather, so the all-gather could not be issued before the routing
    that feeds the gather."""
    n = scores.shape[-1]
    idx = jnp.where(idx < 0, idx + n, idx)
    hit = idx[:, :, None] == jnp.arange(n, dtype=idx.dtype)
    picked = jnp.sum(jnp.where(hit, scores[:, None, :], 0.0), axis=-1)
    return jnp.where((idx >= 0) & (idx < n), picked, jnp.nan)


def _exchange_layout(t_local, topk, e_total, quantized, weights=False):
    """(scale offset, weight offset, count offset, width) of the flat
    routing payload.

    ONE all-gather carries everything the other shards need to know about
    this shard's tokens: the selections, the row scales the wire quantized
    them by, and the per-expert pair counts the routing plan exchanges. The
    plan's own count collective disappears into this one, and the selections
    arrive already flat -- the pair grid the plan reads is a reshape of the
    gathered payload rather than a [T, topk] array whose 10 live lanes sit in
    a 128-lane tile.

    The router weights ride along only where the experts' shards need them
    (pre-summed returns, `host.presum_absorbed`).

    Section starts are lane-block aligned so every unpack slice is a view.
    """
    idx = align_up(t_local * topk, HIDDEN_LANE_BLOCK)
    scale = align_up(t_local, HIDDEN_LANE_BLOCK) if quantized else 0
    weight = idx if weights else 0
    return idx, idx + scale, idx + scale + weight, idx + scale + weight + e_total


def _pack_routing_exchange(pairs, scale_bits, counts, layout, weight_bits=None):
    """The flat i32 payload: pairs [t*K], row-scale bits [t], router weight
    bits [t*K] (pre-summed returns only), counts [E].

    Otherwise the router weight stays local: the destination combine applies
    it in f32 from its own copy, so the wire never carries it.
    """
    scale_at, weight_at, count_at, _ = layout
    parts = [pairs, jnp.zeros((scale_at - pairs.size,), jnp.int32)]
    if scale_bits is not None:
        parts += [
            scale_bits,
            jnp.zeros((weight_at - scale_at - scale_bits.size,), jnp.int32),
        ]
    if weight_bits is not None:
        parts += [
            weight_bits,
            jnp.zeros((count_at - weight_at - weight_bits.size,), jnp.int32),
        ]
    parts.append(counts)
    return jnp.concatenate([p for p in parts if p.size])


def _unpack_routing_exchange(exchange, layout, t_local, topk, e_total):
    """Inverse of _pack_routing_exchange over the gathered [ep, width] rows.

    Returns the gathered pairs [ep, t*K], the row-scale BIT PATTERNS [T] (the
    scale slab wants them as int32, so nothing is bitcast back), the [ep,
    e_total] count table and the router weights [ep, t*K] f32. The bits and
    the weights are None where the payload has none.
    """
    scale_at, weight_at, count_at, _ = layout
    ep = exchange.shape[0]
    pairs = lax.slice(exchange, (0, 0), (ep, t_local * topk))
    scale_bits = (
        None
        if scale_at == weight_at
        else lax.slice(exchange, (0, scale_at), (ep, scale_at + t_local)).reshape(-1)
    )
    weights = (
        None
        if weight_at == count_at
        else lax.bitcast_convert_type(
            lax.slice(exchange, (0, weight_at), (ep, weight_at + t_local * topk)),
            jnp.float32,
        )
    )
    counts = lax.slice(exchange, (0, count_at), (ep, count_at + e_total))
    return pairs, scale_bits, counts, weights


def _repeat_bits(bits, repeats):
    """jnp.repeat(bits, repeats) for i32 `bits` [n], as one 0/1 matmul over
    the four bytes of each word.

    XLA spells the repeat as a [n, repeats] broadcast (`repeats` live lanes
    in each 128-lane row) and then relayouts it flat; this builds the
    lane-dense [n / 128, 128 * repeats] result directly. Exact for any bit
    pattern: each output is one byte (< 256, exact in bf16) times 1.0,
    summed with zeros in f32.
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


# Local tokens at or above which the activation all-gather is enqueued ahead
# of the slab scatters. Measured, not chosen: +2.80% at t_local 2048 and
# -0.01 / -7.81 / -1.92 / -1.94% at 1024 / 256 / 64 / 32, because the scatters
# lose ~90 us of cover to buy a ~129 us hoist and only the largest shape's
# plan is long enough to pay for it. The default of `fused_ep_moe_v2`'s
# ``agq_min_local_tokens`` (None never fences); the MiniMax-M3 SP op passes
# its own (`fused_moe_ep.prebuild_fused_moe_ep_sp`).
AGQ_MIN_LOCAL_TOKENS = 1024

# Payload bytes a shard sends up to which ``small_exchange`` takes the Pallas
# gather, which holds every shard's payload in VMEM: the cap the TP all-reduce
# module's own small all-gather keeps (pallas_all_reduce._SMALL_GATHER_MAX_BYTES).
SMALL_EXCHANGE_MAX_BYTES = 256 << 10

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
    routed_scaling_factor=1.0,
    token_replica_groups=None,
    stage="fused",
    routed=None,
    gather_positions=None,
    wire_dtype=None,
    fp4_colscale=False,
    height_rungs=None,
    commit_slab=False,
    packed_scales=False,
    x_scale=None,
    tail_barrier=True,
    presum_rows=False,
    presum_chips=False,
    wire_hops=None,
    visit_ahead=False,
    agq_min_local_tokens=AGQ_MIN_LOCAL_TOKENS,
    one_scatter=False,
    small_exchange=False,
    layer=None,
    scale_row_axis=False,
    fence_operands=False,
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

    wire_dtype bf16 ships the computed rows unquantized where the format's
    wire is eight-bit (`host.weight_form`); None keeps the format's wire.
    fp4_colscale (four-bit weights) requantizes each weight chunk to e4m3
    with one scale per column before its matmul (`kernel.expert_ffn_colscale`).
    height_rungs and commit_slab are the kernel builder's (tile-height rung
    count; ship through the HBM slab rather than from the staging buffer).
    packed_scales (with fp4_colscale) takes the four-bit block scales as the
    grouped matmul stores them, bf16-pair words [experts, blocks, 1,
    N / 2] int32 (`megablox.scale_pairs`), widened inside the kernel.
    x_scale [tokens, 1] f32 (stage "fused", no token replicas, a format that
    quantizes its activations) says x already holds the rows quantized to
    the format's activation type with these per-row scales (x ~= x * scale
    dequantized): they go on the wire as they are, not dequantized and
    quantized again. The output is then bf16.
    tail_barrier=False builds the kernel without its all-pairs barrier after
    the transport drain (kernel.py's builder says when that is safe).
    presum_rows (stage "fused", sharded_plan, commit_slab, a bf16 wire)
    returns one row per (token, expert shard) rather than per pick: a
    token's picks on one remote shard are summed there, in f32 and scaled
    by their router weights' ratio, into the row of the pick that shard
    computes last (`host.presum_absorbed`), and only that row is pushed.
    presum_chips (with presum_rows, an even mesh whose shards 2c and 2c + 1
    are one chip's two cores) pre-sums the two cores' rows of a token owned
    off their chip once more, so the chip pushes one row per (token, chip)
    where their visits allow (`host.presum_absorbed`).
    wire_hops ([ep][ep] chip-link hops in mesh order, `host.mesh_wire_hops`)
    orders each expert slab's runs farthest chip first; None keeps the
    per-source order (`host.run_slot_order`). Mesh order: shards index the
    mesh, as remote copies address mesh positions.
    visit_ahead runs the kernel's visit-ahead schedule (the builder's
    ``visit_ahead``): scale tables fetched a visit ahead, a visit's last tile
    pushed from the next visit's first tile. Same arithmetic.
    agq_min_local_tokens: the local tokens from which the slab scatters
    wait for the activation all-gather (`AGQ_MIN_LOCAL_TOKENS`); None never
    makes them wait.
    one_scatter builds the token gather, the activation scale slab and the
    pre-sum list in one scatter (`host.shard_slab_scatter_flat`) rather than
    one each: the same tables in one SparseCore call. Without
    gather_positions the kernel then reads the scale slab and the lists in
    that call's buffer (the kernel builder's ``one_buffer``).
    fence_operands (with that buffer) fences only its scatter behind the
    activation all-gather where ``agq_min_local_tokens`` fences: its index
    and update are built before the rows land (same bits).
    small_exchange gathers the routing payload with the Pallas small
    all-gather (`tp_all_reduce.all_gather_small`: one barrier and a direct
    copy to every peer) rather than XLA's all-gather, which TPUs run as a
    synchronous all-reduce of the zero-padded payload, while a shard's
    payload fits `SMALL_EXCHANGE_MAX_BYTES`. Same bytes, in mesh order
    (shard i's payload from `rank` i).
    layer (int32[1], stage "fused") says w1, w2 and their scales are
    ``[L, ...]`` stacks of every layer's (the MK backbone layout), sharded
    over the mesh axis on their expert dim, and names this layer's row,
    which the kernel reads in place (its ``stacked`` build).
    scale_row_axis (fp4_colscale, f32 scales) takes the four-bit block
    scales as the grouped matmul stores them, [experts, blocks, 1, N], as
    packed_scales does its words: no relayout of the tables per call.

    hash_topk_ids [tokens, topk] i32 replaces the router's selection with
    expert ids the caller already chose -- DeepSeek-V4's bottom layers look
    theirs up in a static table indexed by token id rather than scoring the
    gate. The gate logits are still required and still scored: the selection
    comes from the table but the WEIGHTS are the scores at the selected ids,
    which is what the reference hash router does. Everything downstream of
    selection -- renormalization, the routed scale, the empty-row mask,
    dispatch, the matmuls and the combine -- is the top-k path unchanged.
    """
    form = weight_form(weight_format, wire_dtype)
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
    stacked = layer is not None
    if stacked and stage != "fused":
        raise ValueError(f"stacked weights take stage 'fused'; got {stage!r}")
    # Each stacked operand's own layer shape: the stack row the kernel reads.
    lead = 1 if stacked else 0
    T, hidden = x.shape
    e_total = w1.shape[lead]
    inter = w1.shape[lead + 2] // 2
    # Where the weight scales' layout is fixed: [E, N] per output channel,
    # [E, blocks, N] per contraction block, which is what the kernel's own
    # operands are. The scales are constants of the weights, so whatever
    # prepares the weights gives them that shape once; a reshape here would
    # instead stand between the parameter and the kernel call on every call,
    # and it is a layout change rather than free. A table carrying a
    # loader's singleton axes is refused rather than reshaped.
    if packed_scales:
        if not fp4_colscale:
            raise ValueError("packed_scales needs fp4_colscale")
        for name, s, n in (
            ("w1_scale", w1_scale, 2 * inter),
            ("w2_scale", w2_scale, hidden),
        ):
            want = (e_total, s.shape[lead + 1], 1, n // 2)
            if (
                s.dtype != jnp.int32
                or s.ndim != 4 + lead
                or tuple(s.shape[lead:]) != want
            ):
                raise ValueError(
                    f"packed {name} {s.dtype}{tuple(s.shape)} is not the "
                    f"bf16-pair form int32{want}"
                )
    elif scale_row_axis:
        if not fp4_colscale:
            raise ValueError("scale_row_axis needs fp4_colscale")
        for name, s, n in (
            ("w1_scale", w1_scale, 2 * inter),
            ("w2_scale", w2_scale, hidden),
        ):
            want = (e_total, s.shape[lead + 1], 1, n)
            if s.ndim != 4 + lead or tuple(s.shape[lead:]) != want:
                raise ValueError(
                    f"{name} {s.dtype}{tuple(s.shape)} is not the grouped "
                    f"matmul's [experts, blocks, 1, N] form {want}"
                )
    elif form.has_scales:
        ndim = 3 if form.scale_layout == "per_contraction_block" else 2
        for name, s, n in (
            ("w1_scale", w1_scale, 2 * inter),
            ("w2_scale", w2_scale, hidden),
        ):
            if s.ndim != ndim + lead or s.shape[lead] != e_total or s.shape[-1] != n:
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
    fence_scatters = (
        agq_min_local_tokens is not None and t_local >= agq_min_local_tokens
    )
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
    has_x_scale = x_scale is not None
    if has_x_scale and (
        stage != "fused"
        or len(token_layout.groups[0]) > 1
        or not form.quantized_activations
        or x.dtype != form.act_dtype
        or x_scale.shape != (x.shape[0], 1)
    ):
        raise ValueError(
            "x_scale takes stage 'fused' rows already in the format's "
            f"activation type {jnp.dtype(form.act_dtype).name} with [tokens, 1] "
            f"scales and no token replicas; got {jnp.dtype(x.dtype).name} rows, "
            f"scales {tuple(x_scale.shape)}, stage {stage!r}"
        )
    if presum_rows and (
        stage != "fused"
        or not sharded_plan
        or not commit_slab
        or jnp.dtype(form.wire_dtype) != jnp.dtype(jnp.bfloat16)
        or not presum_supported(T, topk, e_total, capacity, hidden)
    ):
        raise ValueError(
            "presum_rows takes stage 'fused', sharded_plan, commit_slab, a "
            "bf16 wire and a step presum_supported accepts; got stage "
            f"{stage!r}, sharded_plan={sharded_plan}, commit_slab={commit_slab}, "
            f"wire {jnp.dtype(form.wire_dtype).name}, {T} tokens at top-{topk}"
        )
    if presum_chips and (
        not presum_rows
        or ep % 2
        or not presum_supported(T, topk, e_total, capacity, hidden, chips=True)
    ):
        raise ValueError(
            "presum_chips takes presum_rows, an even mesh and a step "
            f"presum_supported(chips=True) accepts; got presum_rows={presum_rows}, "
            f"ep={ep}, {T} tokens at top-{topk}"
        )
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
    # The kernel reads the one scatter's buffer as it is, unless the token
    # gather is remapped to a gather order after it.
    one_buffer = one_scatter and gather_positions is None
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
        wire_dtype=wire_dtype,
        fp4_colscale=bool(fp4_colscale),
        height_rungs=height_rungs,
        commit_slab=bool(commit_slab),
        packed_scales=bool(packed_scales),
        # Passed only when not default, so default builds keep their cache key.
        **({} if tail_barrier else {"tail_barrier": False}),
        **({"presum_rows": True} if presum_rows else {}),
        **({"stacked": True} if stacked else {}),
        **({"scale_row_axis": True} if scale_row_axis else {}),
        **({"relay_tokens": T} if presum_chips else {}),
        **({"one_buffer": True} if one_buffer else {}),
        **({"visit_ahead": True} if visit_ahead else {}),
    )

    layout = _exchange_layout(
        t_local, topk, e_total, form.quantized_activations, weights=presum_rows
    )
    wire_width = _exchange_layout(t_wire, topk, e_total, form.quantized_activations)[-1]

    def unpack_operands(scales_gating_biases):
        """(w1 scale, w2 scale, gate, hash ids, score bias, row scale, bias
        iterator)."""
        # The scales come before the gating logits and the biases after
        # them, which is the operand order the scaled formats have always
        # had: a format that supplies no scales drops them out of the middle
        # rather than moving anything that stayed.
        operands = iter(scales_gating_biases)
        w1s_l = next(operands) if form.has_scales else None
        w2s_l = next(operands) if form.has_scales else None
        gate_l = next(operands)
        hash_l = next(operands) if has_hash_ids else None
        score_bias_l = next(operands) if has_score_bias else None
        x_scale_l = next(operands) if has_x_scale else None
        return w1s_l, w2s_l, gate_l, hash_l, score_bias_l, x_scale_l, operands

    def quantize_local(x_l, rank_l, gate_l, hash_l, x_scale_l=None):
        """Split this shard's rows out of a replica group and quantize them
        (rows that come quantized, with ``x_scale_l``, are taken as they are).

        Returns the split gate and hash ids, the wire rows [t_local, lane
        blocks, 128] and their row scale (None where unquantized).
        """
        if x_scale_l is not None:
            q_l = x_l.reshape(t_local, hidden // HIDDEN_LANE_BLOCK, HIDDEN_LANE_BLOCK)
            return gate_l, hash_l, q_l, x_scale_l.astype(jnp.float32)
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

    def select_local(gate_l, hash_l, score_bias_l, row_scale_l):
        """Top-k, router weights, and this shard's routing payload.

        Returns the router weights [t_local, topk], the flat routing payload
        _pack_routing_exchange builds, and the local pair blocks and their
        histogram the routing plan reads alongside the gathered payload.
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
            topk_weights = _scores_at(scores, topk_idx)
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
            local_blocks.reshape(-1),
            scale_bits_l,
            block_hist.sum(axis=0),
            layout,
            lax.bitcast_convert_type(topk_weights, jnp.int32).reshape(-1)
            if presum_rows
            else None,
        )
        return topk_weights, packed, local_blocks, block_hist, row_routes

    def compute_local(
        q_g,
        exchange,
        local_blocks,
        block_hist,
        topk_weights,
        rank_l,
        w1_l,
        w2_l,
        w1s_l,
        w2s_l,
        bias_it,
        out_dtype,
        layer_l=None,
    ):
        """Plan, kernel and combine over the gathered rows and payload."""
        me = rank_l[0, 0]
        pairs_g, scale_bits_g, rows_by_dest, weights_g = _unpack_routing_exchange(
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
            wire_hops=wire_hops,
        )
        absorbed = None
        if presum_rows:
            weights_g = cast(jax.Array, weights_g).reshape(gathered.expert_blocks.shape)
            absorbed, absorber, ratio, relayed = presum_absorbed(
                gathered.expert_blocks,
                weights_g,
                rows_by_dest,
                e_total=e_total,
                ep=ep,
                t_local=t_local,
                topk=topk,
                chip_tile_m=capacity if presum_chips else None,
            )
        if sharded_plan:
            routing = build_routing_tables_sharded(
                None, me, gathered=gathered, absorbed=absorbed, **plan_kw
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
        # either way; only the queue moves. The row scales the scale slab
        # scatters are repeated per pick before the fence: they need only the
        # payload, and built behind it the repeat would wait for the rows to
        # land. The SP op (one_scatter) repeats them as `_repeat_bits` (same
        # words); other callers keep jnp.repeat.
        scale_bits = None
        if form.quantized_activations:
            repeat = _repeat_bits if one_scatter else jnp.repeat
            scale_bits = repeat(cast(jax.Array, scale_bits_g), topk)
        absorb = None
        if presum_rows:
            expert_rows, slab_base = shard_expert_slabs(
                routing, me, e_total=e_total, ep=ep
            )
            # TensorCore work under the activation all-gather; its scatter
            # (below) rides the SparseCore behind the same fence as the slab
            # scatters.
            absorb = shard_absorb_list(
                routing,
                me,
                gathered.expert_blocks,
                absorber,
                ratio,
                slab_row,
                expert_rows,
                slab_base,
                block_tables[2],
                e_total=e_total,
                ep=ep,
                t_local=t_local,
                topk=topk,
                shard_stride=ragged_stride,
                relayed=relayed,
                tile_m=capacity,
                wire_hops=wire_hops,
            )
        relay_rows = T if presum_chips else 0
        # fence_operands: the one scatter's index and update are built ahead
        # of the fence, on the TensorCore under the all-gather; only the
        # scatter itself waits for the rows (same ops, same bits).
        fence_ops = fence_scatters and fence_operands and one_buffer
        if fence_scatters and not fence_ops:
            slab_row, scale_bits, q_g, absorb = lax.optimization_barrier(
                (slab_row, scale_bits, q_g, absorb)
            )
        if one_buffer:
            # The scale slab and the lists stay in the one scatter's buffer,
            # where the kernel reads each at its section; the token gather is
            # clamped into a table of its own that reaches as far past the
            # slab as the kernel's fixed index window can copy
            # (`token_gather_window_rows`).
            gather_rows = ragged_stride + token_gather_window_rows(capacity)
            buf_size, operands = slab_scatter_operands(
                routing,
                shard_stride=ragged_stride,
                rows=slab_row,
                scale_bits=scale_bits,
                absorb=None if absorb is None else absorb[1:],
                relay_rows=relay_rows,
                min_size=gather_rows,
            )
            if fence_ops:
                operands, q_g = lax.optimization_barrier((operands, q_g))
            plan_buf = slab_scatter_buffer(buf_size, operands, raw_index=fence_ops)
            token_gather = slab_token_gather(routing, plan_buf, gather_rows)
            # The kernel reads the scale slab and the ratios as the f32 bits
            # they are, through views of the i32 buffer it is handed.
            scale_slab = plan_buf if form.quantized_activations else None
            if absorb is not None:
                absorb = (absorb[0], *[plan_buf] * (4 if relay_rows else 2))
        else:
            scale_flat = None
            if one_scatter:
                token_gather, scale_flat, entries = shard_slab_scatter(
                    routing,
                    me,
                    shard_stride=ragged_stride,
                    rows=slab_row,
                    scale_bits=scale_bits,
                    absorb=None if absorb is None else absorb[1:],
                    relay_rows=relay_rows,
                )
                if absorb is not None:
                    absorb = (absorb[0], *cast(tuple, entries))
            else:
                if absorb is not None:
                    absorb = (
                        absorb[0],
                        *absorb_list_entries(*absorb[1:], ragged_stride, relay_rows),
                    )
                token_gather = shard_token_gather(
                    routing, me, shard_stride=ragged_stride, rows=slab_row
                )
            if gather_positions is not None:
                # The rows were gathered in another order than the mesh's, so
                # token t -- row t % t_local of shard t // t_local -- sits in the
                # block of that shard's gather position. Only this index into
                # q_g moves; the plan, the pushes and the combine stay in mesh
                # order.
                src = token_gather // t_local
                token_gather = jnp.asarray(gather_positions, jnp.int32)[
                    src
                ] * t_local + (token_gather - src * t_local)
            # The kernel DMA-aligns each logical expert window down by as much as
            # 127 int32 rows and always copies a full fixed window. Pad after the
            # scatter (rather than enlarging its destination) so the off-shard
            # sentinel remains out of range and cannot write a live padding row.
            token_gather = jnp.pad(
                token_gather, (0, token_gather_window_rows(capacity))
            )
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
                scale_rows = act_scale_slab_rows(ragged_stride)
                if scale_flat is None:
                    scale_flat = (
                        jnp.zeros((scale_rows * HIDDEN_LANE_BLOCK,), jnp.int32)
                        .at[slab_row]
                        .add(scale_bits, mode="drop")
                    )
                scale_slab = lax.bitcast_convert_type(scale_flat, jnp.float32).reshape(
                    scale_rows, HIDDEN_LANE_BLOCK
                )
            else:
                scale_slab = None
        expert_rows, slab_base = shard_expert_slabs(routing, me, e_total=e_total, ep=ep)
        recv_rows = align_up(t_local * topk + (ROWBLK - 1) * e_total, ROWBLK)
        # The bias tables are per expert and per output channel on every
        # weight format, so they take one layout: [G, N].
        w1b_k = next(bias_it).reshape(g_local, 2 * inter) if has_w1_bias else None
        w2b_k = next(bias_it).reshape(g_local, hidden) if has_w2_bias else None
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
        arrivals, arrival_scales = kfn(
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
            **({} if absorb is None else {"absorb": absorb}),
            **({} if layer_l is None else {"layer": layer_l}),
        )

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
        if presum_rows:
            # An absorbed pick came back inside its absorber's row, scaled to
            # that row's weight: it adds nothing of its own.
            topk_weights = jnp.where(
                lax.dynamic_slice(
                    cast(jax.Array, absorbed).reshape(-1),
                    (me * t_local * topk,),
                    (t_local * topk,),
                ).reshape(t_local, topk),
                0.0,
                topk_weights,
            )
        # A row that routed nowhere combines to zero (`_combine_arrivals`).
        combined = _combine_arrivals(
            arrivals, arrival_scales, pos, mirror_pos, topk_weights, out_dtype
        )
        return token_layout.restore(combined, ax)

    def gather_payload(packed, rank_l):
        """Every shard's routing payload, [ep, width], in mesh order."""
        if small_exchange and layout[-1] * 4 <= SMALL_EXCHANGE_MAX_BYTES:
            gathered = tp_all_reduce.all_gather_small(packed.reshape(-1), rank_l, ep)
        else:
            gathered = lax.all_gather(packed, ax, axis=0, tiled=True)
        return gathered.reshape(ep, layout[-1])

    def local_fn(x_l, rank_l, w1_l, w2_l, *scales_gating_biases):
        """One shard's half of the layer: route, dispatch, kernel, combine."""
        layer_l = None
        if stacked:  # the layer row rides last
            *scales_gating_biases, layer_l = scales_gating_biases
        w1s_l, w2s_l, gate_l, hash_l, score_bias_l, x_scale_l, bias_it = (
            unpack_operands(scales_gating_biases)
        )
        gate_l, hash_l, q_l, row_scale_l = quantize_local(
            x_l, rank_l, gate_l, hash_l, x_scale_l
        )
        q_g = lax.all_gather(q_l, ax, axis=0, tiled=True)
        topk_weights, packed, local_blocks, block_hist, _ = select_local(
            gate_l, hash_l, score_bias_l, row_scale_l
        )
        exchange = gather_payload(packed, rank_l)
        return compute_local(
            q_g,
            exchange,
            local_blocks,
            block_hist,
            topk_weights,
            rank_l,
            w1_l,
            w2_l,
            w1s_l,
            w2s_l,
            bias_it,
            jnp.bfloat16 if has_x_scale else x_l.dtype,
            layer_l,
        )

    def route_fn(x_l, rank_l, w1_l, w2_l, *scales_gating_biases):
        """stage="route": the wire rows, router weights and payload."""
        del w1_l, w2_l
        _, _, gate_l, hash_l, score_bias_l, _, _ = unpack_operands(scales_gating_biases)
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
        w1s_l, w2s_l, _, _, _, _, bias_it = unpack_operands(scales_gating_biases)
        # Every block of q_g carries route's padding rows; drop them so token
        # t sits at row t of the mesh-order layout the kernel indexes.
        q_g = q_g.reshape(ep, t_wire, *q_g.shape[1:])[:, :t_local].reshape(
            ep * t_local, *q_g.shape[1:]
        )
        topk_weights = topk_weights[:t_local]
        packed = packed[:, : layout[-1]]
        exchange = gather_payload(packed, rank_l)
        local_blocks = packed[0, : t_local * topk].reshape(
            t_local * topk // block, block
        )
        block_hist = pair_block_hist(local_blocks, e_total)
        return compute_local(
            q_g,
            exchange,
            local_blocks,
            block_hist,
            topk_weights,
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
    x_scale_args = (x_scale,) if has_x_scale else ()
    # A stack's expert dim is its second: the mesh axis splits that.
    w_spec = P(None, ax) if stacked else P(ax)
    in_specs = (
        (P(ax), P(ax), w_spec, w_spec)
        + (w_spec,) * len(scale_args)
        + (P(ax),) * (1 + len(hash_args))
        + (P(),) * len(score_bias_args)
        + (P(ax),) * (len(x_scale_args) + len(bias_args))
    )
    args = (
        (x, rank, w1, w2)
        + scale_args
        + (gating,)
        + hash_args
        + score_bias_args
        + x_scale_args
        + bias_args
    )
    if routed is not None:
        args += tuple(routed)
        in_specs += (P(ax),) * len(routed)
    if stacked:
        args += (layer,)
        in_specs += (P(),)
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
        jnp.dtype(form.wire_dtype).name,
        bool(fp4_colscale),
        height_rungs,
        bool(commit_slab),
        bool(packed_scales),
        has_x_scale,
        bool(tail_barrier),
        bool(presum_rows),
        bool(presum_chips),
        wire_hops,
        bool(visit_ahead),
        fence_scatters,
        bool(one_scatter),
        bool(fence_operands),
        bool(small_exchange),
        stacked,
        bool(scale_row_axis),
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
