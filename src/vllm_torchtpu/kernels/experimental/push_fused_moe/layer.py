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
"""Serving layer of the push-dispatch fused EP MoE.

`fused_ep_moe_push` is v2's `fused_ep_moe_v2` (fused stage) with the fp8
activation all-gather replaced by push dispatch:

1. every shard sorts its own quantized rows by global expert while the
   routing exchange (an all-gather of the packed top-k, row scales and
   per-expert counts, as in v2) is in flight;
2. from the exchanged counts it builds the dispatch segment table -- one
   entry per (destination, expert) run of its rows, in each destination's
   expert visit order;
3. a SparseCore kernel pushes the runs of the first `sc_prepush` visit
   positions into every destination's expert slab before the TensorCore
   kernel starts, overlapped with the routing plan;
4. the TensorCore kernel pushes the remaining visit positions itself, one
   position ahead of its own compute, then computes and combines exactly
   like v2.

Only data movement changes; the plan, the FFN and the combine arithmetic are
v2's.
"""

import functools
import threading
from typing import cast

import jax
import jax.numpy as jnp
from jax import lax

from vllm_torchtpu.kernels.experimental.push_fused_moe import kernel as push_kernel
from vllm_torchtpu.kernels.experimental.push_fused_moe import (
    plan_kernel as push_plan_kernel,
)
from vllm_torchtpu.kernels.experimental.push_fused_moe.host import (
    build_routing_tables_sharded,
    local_sort_activations,
    local_sort_tokens,
    push_dispatch_segments,
    push_dispatch_tables,
    routing_pairs_from_tables,
    run_tables,
)
from vllm_torchtpu.kernels.experimental.push_fused_moe.kernel import (
    COMBINE_GROUP,
    DECODE_HEIGHT_RUNGS,
    DECODE_PUSH_TOKENS,
    PREFILL_HEIGHT_RUNGS,
    SMALL_DECODE_HEIGHT_RUNGS,
    SMALL_DECODE_PUSH_TOKENS,
    SMALL_DECODE_ROLL_TOP_RUNG,
    build_combine_decode_kernel,
    build_combine_fs_kernel,
    build_push_moe_kernel,
    decode_combine_applies,
    fold_scaled_add,
    fs_combine_chunk,
    rolled_ffn_fits,
)
from vllm_torchtpu.kernels.experimental.push_fused_moe.plan_kernel import (
    build_exchange_rows_tables,
    build_exchange_rows_tables_split,
    build_local_ranks,
    build_local_route,
    build_pair_rows,
    build_pair_tables,
    build_push_tables,
    chosen_slots,
    down_fits_slots,
    exchange_done_side,
    handover_fits,
    large_step_copy_slots,
    local_route_applies,
    pair_payload_rows,
    pair_tables_apply,
    wide_pair_tables_apply,
)
from vllm_torchtpu.kernels.experimental.push_fused_moe.routing import prepare_routing
from vllm_torchtpu.kernels.experimental.push_fused_moe.rowquant import (
    rowquant_applies,
    rowquant_fp8_rows,
)
from vllm_torchtpu.kernels.experimental.push_fused_moe.sc_dispatch import (
    sc_dispatch_chunk_2core,
)
from vllm_torchtpu.kernels.experimental.push_fused_moe.tc_exchange import (
    build_tc_exchange_all_gather,
    build_tc_exchange_all_gather_rows,
)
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
    fp4_scale_rows,
    kernel_intermediate,
    local_slab_rows,
    pair_block_hist,
    ragged_stride_bound,
    routing_block,
    shard_count_vector,
    shard_expert_slabs,
    shard_push_tables_in_rows,
    shard_transport_tables_in_blocks,
    weight_form,
    weight_format_of_dtype,
)
from vllm_torchtpu.kernels.fused_moe.v2.kernel import combine_step_tokens, rowquant_fp8
from vllm_torchtpu.kernels.fused_moe.v2.layer import (
    SCORING_FNS,
    _apply_scoring_fn,
    _combine_arrivals,
    _relabel_expert_ids_to_mesh_order,
    _row_routes,
    _unpack_routing_exchange,
    _unpermute_load_to_ep_rank_order,
    density_build_kwargs,
)
from vllm_torchtpu.kernels.fused_moe.v2.router_ops import pallas_select
from vllm_torchtpu.kernels.fused_moe.v2.token_parallel import TokenReplicaLayout
from vllm_torchtpu.kernels.quantized_matmul.shared_expert import (
    fp8_down_resident,
    fp8_swiglu_down,
    fp8_swiglu_gate_up,
    fp8_swiglu_gate_up_pair,
    fp8_swiglu_mlp,
    fp8_swiglu_mlp_pair,
    fused_shared_expert,
    shared_down_tuning,
)
from vllm_torchtpu.kernels.quantized_matmul.shared_expert import (
    is_pair_supported as shared_expert_pair_supported,
)
from vllm_torchtpu.kernels.quantized_matmul.shared_expert import (
    is_supported as shared_expert_fused,
)
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# The routing payload is padded to whole lane blocks: an unaligned payload
# (e.g. 192 experts) is lowered as an all-reduce, ~3x slower than the
# all-gather an aligned one gets.
EXCHANGE_WIDTH_ALIGN = 128
# light_prepush applies from this many local slots up: the heavy experts it
# takes off the pre-push need visits to arrive in (at DP16 the 9-slot kernel
# lost ~20 us a call with it while the 25-slot kernel held its time).
LIGHT_PREPUSH_MIN_SLOTS = 16
# Rows a shard up to which the routing-exchange kernel picks hot experts'
# copies (plan_kernel._copy_choice). The choice moves a whole expert, which
# pays while an expert's visit (its weight stream) is the cost, not its rows:
# the decode buckets and the CED decoder's 128/144/256-row prompt-tail steps.
COPY_CHOICE_TOKENS = 256


def decode_step_rows(rows, *, singleton, decode_combine):
    """Rows a shard computes a decode step at: any push-MoE step of at most
    DECODE_PUSH_TOKENS rows that whole COMBINE_GROUP tiles do not cover
    (a DSpark draft step carries its block size times its request bucket,
    e.g. 10 or 20 rows) runs at the next power-of-two bucket of at least
    COMBINE_GROUP rows, where the one-pass decode combine, the expert
    kernel's own pair tables and the chip-pair shared expert apply; the
    added rows route nowhere and are dropped."""
    if (
        not singleton
        or not decode_combine
        or rows % COMBINE_GROUP == 0
        or rows > DECODE_PUSH_TOKENS
    ):
        return rows
    return max(COMBINE_GROUP, 1 << (rows - 1).bit_length())


# Most routed pairs a shard whose pair tables the expert kernel builds
# itself (`fused_pair_tables`); a larger step runs the pair kernel. The
# in-kernel build grows with the square of the pair rows, and at three rows
# (the 64-token bucket) it costs the kernel more than the pair kernel's
# separate call does.
FUSED_PAIR_TABLES_MAX_PAIRS = 2 * 128


def arrival_rows(pairs, e_total, tight=False):
    """Rows of a shard's arrival buffer: its routed pairs plus each expert
    run's padding to a ROWBLK multiple. Only experts that receive rows pad, so
    at most min(pairs, e_total) runs do; `tight` sizes the buffer by that
    (a VMEM buffer), else by every expert padding (the HBM one)."""
    runs = min(pairs, e_total) if tight else e_total
    return align_up(pairs + (ROWBLK - 1) * runs, ROWBLK)


def _exchange_layout(t_local, topk, e_total, quantized):
    """(scale offset, count offset, width) of the flat routing payload: v2's
    layout with the width padded to EXCHANGE_WIDTH_ALIGN."""
    idx = align_up(t_local * topk, HIDDEN_LANE_BLOCK)
    scale = align_up(t_local, HIDDEN_LANE_BLOCK) if quantized else 0
    return idx, idx + scale, align_up(idx + scale + e_total, EXCHANGE_WIDTH_ALIGN)


def _pack_routing_exchange(pairs, scale_bits, counts, layout):
    """The flat i32 payload: pairs [t*K], row-scale bits [t], counts [E],
    zero-padded to the layout's width."""
    scale_at, count_at, width = layout
    # Padded in place rather than concatenated with zero arrays: XLA keeps
    # those zeros as HBM constants that the concatenation reads back.
    parts = [jnp.pad(pairs, (0, scale_at - pairs.size))]
    if scale_bits is not None:
        parts.append(jnp.pad(scale_bits, (0, count_at - scale_at - scale_bits.size)))
    parts.append(jnp.pad(counts, (0, width - count_at - counts.size)))
    return jnp.concatenate(parts)


def _combine_arrivals_fs(
    arrivals,
    arrival_scales,
    pos,
    mirror_pos,
    topk_weights,
    out_dtype,
    decode=True,
    fold=None,
    routes=None,
    tables=None,
    vmem_arrivals=False,
):
    """v2's `_combine_arrivals`, with the arrival-scale lookup done inside the
    combine kernel (see kernel._build_combine_fs_kernel) where that kernel
    applies, the one-pass decode combine (kernel._build_combine_decode_kernel)
    at decode sizes where `decode`, and v2's XLA epilogue everywhere else.

    `fold` = (keep [t_local] bool, addend [t_local, hidden], scale) returns
    kernel.fold_scaled_add(combined zeroed where not keep, addend, scale)
    instead, inside the fs kernel where it applies.

    `routes` [t_local] bool marks the tokens that route (None: all). The
    decode combine skips the rest and returns zero rows for them; the other
    paths still read them, and their rows are left for the caller to zero.
    With `fold`, the decode combine takes fold's keep as `routes`.
    `tables`: the decode combine's packed table (the fused push
    kernel's: arrival rows, sublanes, lanes), in place of `pos` and
    `mirror_pos`; or the tables the push kernel hands in SMEM
    (combine_smem): (that table, weights, keep flags), in place of those,
    `topk_weights` and the keep flags.
    `vmem_arrivals`: with such tables, `arrivals` and `arrival_scales` are
    the push kernel's VMEM outputs, read in place by the combine."""
    t_local, topk = topk_weights.shape
    recv_rows, lane_blocks, lanes = arrivals.shape
    mirror_sublanes, tile_m = arrival_scales.shape
    if tables is not None:
        if not (decode and decode_combine_applies(t_local)):
            raise ValueError("precomputed combine tables are the decode combine's")
        rows = scl = None
    else:
        # A DMA does not clamp an out-of-range index the way a gather does.
        # Neither position is ever negative.
        rows = jnp.minimum(pos, recv_rows - 1)
        scl = jnp.minimum(mirror_pos, mirror_sublanes * tile_m - 1)
    if decode and decode_combine_applies(t_local):
        combine = build_combine_decode_kernel(
            t_local=t_local,
            topk=topk,
            mirror_lanes=tile_m,
            lane_blocks=lane_blocks,
            wire_dtype=arrivals.dtype,
            out_dtype=out_dtype,
            out_scale=None if fold is None else fold[2],
            packed=tables is not None,
            smem_tables=isinstance(tables, tuple),
            vmem_arrivals=vmem_arrivals,
        )
        if fold is not None:
            # The kernel zeroes the tokens that do not route: fold's keep.
            routes = fold[0]
        elif routes is None:
            routes = jnp.ones((t_local,), jnp.bool_)
        addend = None if fold is None else fold[1]
        return combine(
            arrivals,
            arrival_scales,
            scl,
            topk_weights,
            rows,
            routes,
            addend,
            tables=tables,
        )
    # v2's step rule keeps its COMBINE_MIN_TOKENS floor; the fs kernel tiles
    # by its own chunk.
    if combine_step_tokens(t_local) and fs_combine_chunk(t_local, topk):
        combine = build_combine_fs_kernel(
            t_local=t_local,
            topk=topk,
            hidden=lane_blocks * lanes,
            lane_blocks=lane_blocks,
            wire_dtype=arrivals.dtype,
            out_dtype=out_dtype,
            out_scale=None if fold is None else fold[2],
        )
        operands = (arrivals, arrival_scales, scl, topk_weights, rows)
        return combine(*operands, *(() if fold is None else fold[:2]))
    combined = _combine_arrivals(
        arrivals, arrival_scales, pos, mirror_pos, topk_weights, out_dtype
    )
    return combined if fold is None else _fold(combined, *fold)


def _fold(combined, keep, addend, scale):
    """`_combine_arrivals_fs`'s `fold` on a combined output."""
    combined = jnp.where(keep[:, None], combined, jnp.zeros_like(combined))
    return fold_scaled_add(combined, addend, scale)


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


# Up to this many routed pairs (decode-sized steps) the scale slab is built on
# the TensorCore (_scale_slab_onehot); above it the SparseCore scatter stays.
ONEHOT_SCALE_SLAB_MAX_PAIRS = 4096


def _scale_slab_onehot(slab_row, scale_bits, scale_rows):
    """``zeros([scale_rows * 128]).at[slab_row].add(scale_bits, mode="drop")``
    as one one-hot matmul, returned as the f32 [scale_rows, 128] slab.

    Exact for any bit pattern on every row the expert kernel reads, because each
    routed pair lands on a slab row of its own: row r = 128 * hi + lo, an
    [4 * scale_rows, n] operand holds each pair's four bit-pattern bytes on its
    hi row and an [n, 128] one-hot picks its lo lane, so every output is one
    byte (< 256, exact in bf16) times 1.0 summed with zeros in f32. Rows past
    the slab (routing_pairs_from_tables' off-shard sentinel) match no hi row
    and drop. host.local_slab_rows instead sends every off-shard pair below
    this shard to the sink row `shard_stride`, inside the slab's spare
    sublane: there the byte sums carry and differ from the scatter-add's
    (equally meaningless) sum, which is harmless only because nothing reads
    that row (host.act_scale_slab_rows). plan_kernel._build_pair_tables builds the
    same slab in-kernel by the same argument. On the SparseCore the scatter delays the
    pre-push queued behind it; here it is one small matmul in VMEM.
    """
    lanes = HIDDEN_LANE_BLOCK
    (n,) = slab_row.shape
    hi = slab_row // lanes
    lo = slab_row % lanes
    shifts = 8 * jnp.arange(4, dtype=jnp.int32)
    planes = jnp.right_shift(scale_bits[None, :], shifts[:, None]) & 255  # [4, n]
    on_row = hi[None, :] == jnp.arange(scale_rows, dtype=jnp.int32)[:, None]
    a = jnp.where(on_row[None], planes[:, None, :], 0)
    a = a.astype(jnp.bfloat16).reshape(4 * scale_rows, n)
    b = (lo[:, None] == jnp.arange(lanes, dtype=jnp.int32)[None, :]).astype(
        jnp.bfloat16
    )
    out = jnp.dot(a, b, preferred_element_type=jnp.float32).astype(jnp.int32)
    out = out.reshape(4, scale_rows, lanes)
    word = out[0] | (out[1] << 8) | (out[2] << 16) | (out[3] << 24)
    return lax.bitcast_convert_type(word, jnp.float32)


_LAYER_SM_CACHE = {}
_LAYER_SM_CACHE_LOCK = threading.Lock()


def fused_ep_moe_push(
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
    logical_intermediate_size=None,
    preprocess_topology=None,
    sc_prepush=2,
    tc_exchange=False,
    height_rungs_override=0,
    tail_barrier=True,
    onehot_slots=False,
    hbm_staging=False,
    dispatch_ahead=1,
    matmul_scale_repeat=False,
    exchange_row_gather=False,
    bf16_sort_counts=False,
    slim_prepush_barrier=False,
    fused_dispatch_meta=False,
    table_kernel=False,
    exchange_tables=False,
    kernel_plan_tables=False,
    light_prepush=0,
    single_barrier=False,
    early_scale_scatter=0,
    split_exchange=False,
    onehot_scale_slab=False,
    pair_kernel=False,
    wide_pair_kernel=False,
    decode_combine=True,
    expert_slot=None,
    expert_load=None,
    shared_expert=None,
    shared_limit=None,
    shared_output_scale=None,
    shared_chip_pairs=None,
    replica_slots=0,
    copy_split_rows=0,
    copy_split_self=False,
    large_copy_choice=False,
    shared_row_copies=False,
    fused_pair_tables=False,
    exchange_done_in_shared=False,
    own_rows_direct=False,
    rowquant_kernel=False,
    shared_prequant=False,
    prefill_ladder=False,
    shared_down_in_kernel=False,
):
    """Run one MoE layer through the push-dispatch fused EP kernel.

    Same operands, contract and result as v2's `fused_ep_moe_v2` on its
    fused stage (see its docstring); `preprocess_topology` is accepted for
    call compatibility and unused, since no activation all-gather exists.

    `sc_prepush` is how many destination visit positions the SparseCore
    pushes before the TensorCore kernel: at least 1 (a smaller value raises),
    and a value above the experts per shard is clamped to it with a warning.
    `tc_exchange` runs the routing exchange as a TensorCore remote-DMA kernel
    instead of XLA's all-gather. `height_rungs_override` is the tile-height
    ladder's rung count or its heights for steps above the decode build
    (0 = the default; see kernel.tile_height_rungs); a decode step takes
    the decode build's (kernel.DECODE_HEIGHT_RUNGS).
    `tail_barrier=False` drops the kernel's closing all-pairs barrier (see
    kernel._build_push_moe_kernel), `onehot_slots` maps the layout's
    slots without gathers (see `_to_slots`), `hbm_staging` ships result
    tiles through the HBM contribution slab (ignored, even when True, by the
    decode build: see kernel.DECODE_PUSH_TOKENS) and `dispatch_ahead` is how many
    visit positions the TensorCore's dispatch pushes run ahead of its compute
    (see the kernel), `matmul_scale_repeat` builds the scale slab's per-pair
    activation scales with `_repeat_bits` instead of jnp.repeat, and
    `exchange_row_gather` (with `tc_exchange`) has the routing-exchange kernel
    also copy the expert-sorted activation rows, while it waits on its peers,
    instead of a TensorCore gather after it, `bf16_sort_counts` finds the
    expert-sorted token order with two single-pass bf16 matmuls
    (host._sorted_tokens_by_count), and `slim_prepush_barrier` keeps the run
    tables out of the pre-push barrier, and `fused_dispatch_meta` builds the
    pre-push counts, this shard's visit list and the kernel's remote-row
    count with the dispatch segments (host.push_dispatch_tables) instead of
    decoding them back out of them, and `table_kernel`
    builds the dispatch and shard tables in one TensorCore kernel
    (plan_kernel.build_push_tables) -- inside the routing-exchange kernel,
    while its row copies finish, with `exchange_tables`; with
    `kernel_plan_tables` the plan's small tables come from that kernel too
    (host.routing_pairs_from_tables); `light_prepush` (1 or 2) gives the
    SparseCore pre-push the lightest experts and orders the rest
    (plan_kernel._tables); `single_barrier` opens the expert kernel and the
    routing exchange with one barrier phase, not two; `early_scale_scatter`
    lets the scale-slab scatter run under the in-op shared expert (1: not
    held behind it; 2: nor behind the SparseCore pre-push); `split_exchange`
    (with `exchange_tables` and the in-op shared expert on its unfused path)
    runs the shared expert's gate_up projection while the routing exchange's
    rows are in flight (plan_kernel.build_exchange_rows_tables_split), and
    `onehot_scale_slab` builds the activation scale slab of a step with at
    most ONEHOT_SCALE_SLAB_MAX_PAIRS routed pairs on the TensorCore
    (`_scale_slab_onehot`) instead of a SparseCore scatter, and with
    `exchange_tables` and `kernel_plan_tables` `pair_kernel` builds such a
    step's per-pair tables and scale slab in one kernel from the exchanged
    payload (plan_kernel.build_pair_tables), and `wide_pair_kernel` builds a
    larger step's per-pair tables (plan_kernel.build_pair_rows) and its local
    sort (plan_kernel.build_local_ranks, the exchange kernel copying rows by
    its row map) in two kernels instead of ~60 XLA ops and an argsort, and
    `exchange_done_in_shared`, on a step whose pair tables the expert kernel
    builds (`fused_pair_tables`) with the chip-pair shared gate_up, runs the
    split exchange's done call inside that kernel, under its weight windows
    (plan_kernel.exchange_done_side), and the expert kernel copies the tables
    from HBM itself (kernel.build_push_moe_kernel's `tables_in_hbm`; with
    split gate/up halves the done hands it the tables in SMEM, its first
    slab's gate half and its first dispatch window instead: `w1_prefetch`), and
    `decode_combine` combines a step of at most kernel.COMBINE_TOKENS tokens a
    shard with the one-pass decode kernel instead of v2's XLA epilogue (on by
    default here, unlike the others: it was the only combine at those
    sizes before the knob existed). The caller
    (layers/adapter/fused_moe_ep.py) reads all of them from envs.

    `expert_slot` [experts, R] i32 and `expert_load` [e_total] i32 (both
    replicated, optional) are the expert-layout operands dynamic EPLB
    (#2523) passes. With `expert_slot`, the weights' expert axis is in
    physical slot order (e_total slots over the mesh) while gating and
    score_bias stay per logical expert: selection runs on logical ids, then
    each selected id e maps to slot expert_slot[e, (global row) mod
    (copies of e)] (`_to_slots`), so a replicated expert's rows split evenly
    over its copies. With `expert_load`, the layer returns (output,
    expert_load + this step's routed rows per physical slot); the counts are
    the routing exchange's, identical on every shard. Without either, the
    program is unchanged.

    `shared_expert` (w13, s13, w2, s2), replicated, is the layer's per-channel
    FP8 shared expert (`kernels/quantized_matmul/shared_expert.fp8_swiglu_mlp`
    with `shared_limit`). It is computed on this shard's rows after the
    SparseCore pre-push is issued and before the expert kernel, so it runs
    while the pre-push is in flight; the layer then also returns it, last.
    With `shared_output_scale` it returns instead the one output
    `shared + routed * shared_output_scale` (in the output dtype, each op
    rounded, as the MoE runner combines the two), the add done inside the
    combine (see kernel.fold_scaled_add).

    `shared_chip_pairs`, the mesh indices of each chip's two cores, splits a
    decode-sized step's shared-expert gate_up projection between the cores of
    each chip (`shared_expert.fp8_swiglu_gate_up_pair`): same outputs, half of
    w13 streamed per core.

    `shared_row_copies`, on the exchange-tables path where the shared expert
    runs as one fused kernel (shared_expert.is_supported: the prefill
    buckets), moves the routing exchange's expert-sorted row copies into that
    kernel: their per-row descriptor issue runs beside its MXU-bound matmuls
    instead of after the exchange's barrier. The SparseCore pre-push, which
    reads those rows, then follows the shared expert. Same rows, same outputs.

    `replica_slots` R > 0 places the weights' e_total slots as
    plan_kernel.replica_layout lays them out: each shard's first g_local - R
    slots hold its primary experts, the router's (gating's) ids in order,
    its last R primary slots hot experts, and its R spare slots copies of
    other shards' hot experts. Selection runs on the router's ids and every
    pair goes out on its primary slot; in a step of at most
    COPY_CHOICE_TOKENS rows a shard on the exchange-tables path the
    routing-exchange kernel then picks, from the exchanged counts, which copy
    each replicated expert with rows computes on (plan_kernel._copy_choice),
    the same choice on every shard. In a step it does not serve, each shard
    picks its pairs' copies from its own rows when `copy_split_rows` > 0
    (plan_kernel.large_step_copy_slots): the odd rows of a hot expert it
    routes at least that many rows to go to the copy, and with
    `copy_split_self` all of those rows of a hot expert the shard owns itself.
    With 0 those steps compute on the primaries. `large_copy_choice` then
    runs the exchange kernel's choice in those steps too, after the shards'
    own split: it moves a hot expert, from every source, onto a copy slot no
    source routes to when the copy's destination stays below the owner's
    modelled visit time (plan_kernel._copy_choice's `cost`). Every copy holds
    the same weights, so outputs are those of the unreplicated layout.

    `own_rows_direct` has the HBM-staged expert kernel read a shard's rows for
    its own experts from the sorted rows and write their results from VMEM,
    instead of copying both HBM to HBM (the kernel's `own_rows_direct`). It
    applies where the TensorCore pushes some visit positions (sc_prepush
    below the slots a shard holds) and the expert kernel builds no pair
    tables; elsewhere it changes nothing. Where it applies, `copy_split_self`
    is not. Outputs are the same either way.

    `rowquant_kernel` quantizes the routed rows of a step rowquant.py serves
    (the prefill buckets) in one kernel that reads the activations once
    (rowquant.rowquant_fp8_rows), instead of XLA's row max, scaled convert
    and row relayout. Same rows and scales.

    `shared_prequant`, where that kernel runs and the fused shared expert
    copies the sorted rows (`shared_row_copies`), has the same kernel also
    quantize the activations for the shared expert
    (shared_expert.quantize_rows), so the shared expert reads FP8 rows instead
    of reading and quantizing the bf16 ones itself. Same outputs.

    `prefill_ladder` gives a four-bit build of more than DECODE_PUSH_TOKENS
    rows a shard, at the default tile height and ladder, the tile heights
    kernel.PREFILL_HEIGHT_RUNGS instead of HEIGHT_RUNGS' two. Same outputs.

    `shared_down_in_kernel`, where the fused shared expert reads the
    prequantized rows (`shared_prequant`), leaves its down projection to the
    expert kernel, which runs it after the shard's own visits, while it waits
    for its peers' results (the kernel's `shared_down`); the shared kernel
    stops after gate/up and the row copies. Same outputs.
    """
    del preprocess_topology
    form = weight_form(weight_format)
    rhs_qb = QB4 if rhs_qb is None else int(rhs_qb)
    for name, w in (("w1", w1), ("w2", w2)):
        actual = weight_format_of_dtype(w.dtype)
        if actual != weight_format:
            raise ValueError(
                f"weight format {weight_format!r} takes "
                f"{jnp.dtype(form.weight_dtype).name} expert weights and "
                f"{name} is {jnp.dtype(w.dtype).name}"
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
    has_expert_slot = expert_slot is not None
    has_expert_load = expert_load is not None
    has_shared = shared_expert is not None
    if has_shared and (len(shared_expert) != 4 or shared_limit is None):
        raise ValueError("shared_expert is (w13, s13, w2, s2) with a shared_limit")
    if shared_output_scale is not None and not has_shared:
        raise ValueError(
            "shared_output_scale scales the routed output for a shared add"
        )
    replica_slots = int(replica_slots)
    # Global experts the router scores; without a layout, one slot each.
    e_logical = gating.shape[1] if has_expert_slot else e_total
    if replica_slots:
        (ax_,) = mesh.axis_names
        ep_ = mesh.shape[ax_]
        e_logical = e_total - ep_ * replica_slots
        if has_expert_slot or has_expert_load:
            raise ValueError("replica_slots places the slots itself: no expert_slot")
        if mesh_ep_ranks is not None and tuple(mesh_ep_ranks) != tuple(range(ep_)):
            raise ValueError("replica_slots takes the mesh order as EP order")
        if e_total % ep_ or gating.shape[1] != e_logical:
            raise ValueError(
                f"replica_slots {replica_slots}: {e_total} slots over {ep_} "
                f"shards hold the router's {gating.shape[1]} experts plus "
                f"{replica_slots} copies per shard"
            )
    if has_expert_slot and (
        expert_slot.ndim != 2
        or expert_slot.shape[0] != e_logical
        or expert_slot.dtype != jnp.int32
        or e_total < e_logical
    ):
        raise ValueError(
            f"expert_slot must be i32 [{e_logical}, replicas] over {e_total} "
            f"slots; got {jnp.dtype(expert_slot.dtype).name}"
            f"{tuple(expert_slot.shape)}"
        )
    if has_expert_load and (
        expert_load.shape != (e_total,) or expert_load.dtype != jnp.int32
    ):
        raise ValueError(
            f"expert_load must be i32 [{e_total}], one count per physical slot; "
            f"got {jnp.dtype(expert_load.dtype).name}{tuple(expert_load.shape)}"
        )
    inter, trimmed_weights = kernel_intermediate(
        w1.shape[2] // 2, logical_intermediate_size, rhs_qb
    )
    if w2.shape[1] != w1.shape[2] // 2:
        raise ValueError(
            f"w1 {tuple(w1.shape)} and w2 {tuple(w2.shape)} disagree on the "
            "stored intermediate width"
        )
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
                    f"flat per_contraction_block form {want} the kernel takes"
                )
    elif form.has_scales:
        ndim = 3 if form.scale_layout == "per_contraction_block" else 2
        for name, s, n in (
            ("w1_scale", w1_scale, 2 * inter),
            ("w2_scale", w2_scale, hidden),
        ):
            if s.ndim != ndim or s.shape[0] != e_total or s.shape[-1] != n:
                raise ValueError(
                    f"{name} layout {tuple(s.shape)} is not the "
                    f"{form.scale_layout} form the kernel takes"
                )
    (ax,) = mesh.axis_names
    ep = mesh.shape[ax]
    if mesh_ep_ranks is not None:
        mesh_ep_ranks = tuple(int(r) for r in mesh_ep_ranks)
        if tuple(sorted(mesh_ep_ranks)) != tuple(range(ep)):
            raise ValueError(
                f"mesh_ep_ranks must be a permutation of range({ep}); got "
                f"{mesh_ep_ranks}"
            )
    chip_pair_ids = None
    if shared_chip_pairs is not None:
        shared_chip_pairs = tuple(tuple(int(r) for r in g) for g in shared_chip_pairs)
        if any(len(g) != 2 for g in shared_chip_pairs) or sorted(
            r for g in shared_chip_pairs for r in g
        ) != list(range(ep)):
            raise ValueError(
                f"shared_chip_pairs must pair up the {ep} shards: {shared_chip_pairs}"
            )
        # [the mate's index, this shard's half] per shard.
        mates = {r: (g[1 - h], h) for g in shared_chip_pairs for h, r in enumerate(g)}
        chip_pair_ids = tuple(mates[r] for r in range(ep))
    copy_split_rows = int(copy_split_rows)
    if copy_split_rows and not replica_slots:
        raise ValueError("copy_split_rows places pairs on replica slots")
    g_local = e_total // ep
    if T % ep or gating.shape != (T, e_logical):
        raise ValueError(
            "input and gating rows must agree and partition evenly over EP"
        )
    token_layout = TokenReplicaLayout.create(
        ep=ep,
        input_rows=T // ep,
        groups=token_replica_groups,
        row_alignment=U32_SUBLANE_TILE,
    )
    in_rows = token_layout.local_rows
    t_local = decode_step_rows(
        in_rows,
        singleton=len(token_layout.groups[0]) == 1,
        decode_combine=decode_combine,
    )
    T = ep * t_local
    P = jax.sharding.PartitionSpec
    stride_bound = ragged_stride_bound(T, topk, e_total, capacity)
    if ragged_stride is None:
        ragged_stride = stride_bound
    if block is None:
        block = routing_block(t_local, topk)
    wide_pairs = bool(
        wide_pair_kernel
        and exchange_tables
        and kernel_plan_tables
        and wide_pair_tables_apply(t_local, topk, block)
    )
    if ragged_stride % capacity != 0 or ragged_stride < stride_bound:
        raise ValueError(
            f"ragged_stride {ragged_stride} must be a multiple of capacity "
            f"{capacity} and at least the no-drop bound {stride_bound}"
        )
    has_w1_bias = w1_bias is not None
    has_w2_bias = w2_bias is not None
    has_score_bias = score_bias is not None
    has_hash_ids = hash_topk_ids is not None
    if scoring_fn not in SCORING_FNS:
        raise ValueError(f"scoring_fn must be one of {SCORING_FNS}; got {scoring_fn!r}")
    if has_score_bias and score_bias.shape not in (
        (e_logical,),
        (gating.shape[0], e_logical),
    ):
        raise ValueError(
            f"score_bias must be one value per global expert, [{e_logical}], "
            f"or one such row per token; got {tuple(score_bias.shape)}"
        )
    row_bias = score_bias is not None and score_bias.ndim == 2
    if has_hash_ids and (
        hash_topk_ids.shape != (x.shape[0], topk)
        or not jnp.issubdtype(hash_topk_ids.dtype, jnp.integer)
    ):
        raise ValueError(
            f"hash_topk_ids must be integer expert ids [{x.shape[0]}, {topk}]; "
            f"got {hash_topk_ids.dtype}{tuple(hash_topk_ids.shape)}"
        )
    # Visit positions [0, n_pre) go out on the SparseCore before the kernel;
    # at least one, so the kernel always starts on rows that have landed.
    n_pre = int(sc_prepush)
    if n_pre < 1:
        raise ValueError(f"sc_prepush must be >= 1; got {sc_prepush}")
    if n_pre > g_local:
        logger.warning_once(
            "push fused EP MoE: sc_prepush %d exceeds the %d experts per shard; "
            "using %d",
            n_pre,
            g_local,
            g_local,
        )
        n_pre = g_local
    tc_exchange = bool(tc_exchange)
    exchange_row_gather = bool(exchange_row_gather)
    if kernel_plan_tables and not (table_kernel and sharded_plan):
        raise ValueError("kernel_plan_tables needs table_kernel and sharded_plan")
    if exchange_tables and not (table_kernel and exchange_row_gather):
        raise ValueError("exchange_tables needs table_kernel and exchange_row_gather")
    light_prepush = int(light_prepush)
    if light_prepush not in (0, 1, 2):
        raise ValueError(f"light_prepush is 0, 1 or 2; got {light_prepush}")
    if light_prepush and not table_kernel:
        raise ValueError("light_prepush orders the visits in the table kernel")
    if g_local < LIGHT_PREPUSH_MIN_SLOTS:
        light_prepush = 0
    if exchange_row_gather and not tc_exchange:
        raise ValueError(
            "exchange_row_gather needs the TensorCore exchange (tc_exchange)"
        )
    if not isinstance(height_rungs_override, tuple):
        height_rungs_override = int(height_rungs_override)
    tail_barrier = bool(tail_barrier)
    hbm_staging = bool(hbm_staging)
    roll_top_rung = False
    if t_local <= DECODE_PUSH_TOKENS and capacity == DECODE_HEIGHT_RUNGS[-1]:
        # The decode build: its ladder, and tiles shipped straight from VMEM,
        # since at these sizes the fabric is never the busy resource the
        # staging slab keeps the tile loop off (see the kernel's
        # `hbm_staging`). It also beats the DSpark drafter's own ladder
        # (tuned on its large steps) on the drafter's decode steps.
        small = t_local <= SMALL_DECODE_PUSH_TOKENS
        height_rungs_override = (
            SMALL_DECODE_HEIGHT_RUNGS if small else DECODE_HEIGHT_RUNGS
        )
        hbm_staging = False
        roll_top_rung = (
            small
            and SMALL_DECODE_ROLL_TOP_RUNG
            and rolled_ffn_fits(weight_format, hidden, inter, has_w1_bias)
        )
    elif (
        prefill_ladder
        and height_rungs_override == 0
        and capacity == PREFILL_HEIGHT_RUNGS[-1]
        and weight_format == WeightFormat.FP4
    ):
        # Measured on four-bit weights only, whose widening is the visit's
        # fixed cost (kernel.PREFILL_HEIGHT_RUNGS).
        height_rungs_override = PREFILL_HEIGHT_RUNGS
    layout = _exchange_layout(t_local, topk, e_total, form.quantized_activations)
    # The routing payload and the exchange kernel's row order in one kernel
    # (plan_kernel.build_local_route) where the exchange copies the rows.
    local_route = (
        tc_exchange
        and exchange_row_gather
        and not wide_pairs
        and local_route_applies(t_local, topk, layout)
    )
    # The copy choice runs in the exchange-tables kernel up to
    # COPY_CHOICE_TOKENS rows a shard; the per-pair tables (pair kernel, or
    # routing_pairs_from_tables) read it back.
    copy_replicas = (
        replica_slots
        if exchange_row_gather
        and exchange_tables
        and kernel_plan_tables
        and form.quantized_activations
        and (
            (t_local <= COPY_CHOICE_TOKENS and not wide_pairs)
            or (large_copy_choice and t_local > COPY_CHOICE_TOKENS)
        )
        else 0
    )
    # Above COPY_CHOICE_TOKENS the choice follows the shards' own split.
    large_copy_cost = bool(copy_replicas) and t_local > COPY_CHOICE_TOKENS

    # The pair tables inside the expert kernel (its `pair_tables`): the
    # decode steps build_pair_tables serves, on the split exchange (whose
    # start allocates the dispatch slab and its semaphores), with the
    # TensorCore pushing every visit position. Nothing then runs between the
    # exchange tables and the expert kernel but the shared expert.
    scale_rows = act_scale_slab_rows(ragged_stride)
    # Whether build_pair_tables' arithmetic (in the pair kernel or the expert
    # kernel) serves this step, from the exchanged payload's pair rows: the
    # split exchange then hands on exactly those rows.
    pair_kernel_tables = bool(
        kernel_plan_tables
        and pair_kernel
        and form.quantized_activations
        and pair_tables_apply(t_local, topk, layout[0], scale_rows)
    )
    fused_pairs = bool(
        fused_pair_tables
        and pair_kernel_tables
        and split_exchange
        and exchange_row_gather
        and exchange_tables
        and not wide_pairs
        and t_local * topk <= FUSED_PAIR_TABLES_MAX_PAIRS
        and decode_combine
        and decode_combine_applies(t_local)
    )
    # Every window past the last visit position issues the same program.
    dispatch_ahead = min(int(dispatch_ahead), g_local)
    # The expert kernel's own_rows_direct condition (fused pair tables serve
    # decode steps only, which are never staged): where own rows skip the
    # local HBM copies, the self split only adds ICI bytes.
    if own_rows_direct and hbm_staging and n_pre < g_local:
        copy_split_self = False

    # Read once: the layer's cache key below carries it.
    done_starts_gate_half = (
        bool(push_kernel.DONE_STARTS_FIRST_GATE_HALF)
        and push_kernel.splits_gate_up(weight_format, inter, logical_intermediate_size)
        and shared_expert is not None
        and handover_fits(hidden, shared_expert[0].shape[1] // 2)
    )

    done_dispatches = done_starts_gate_half and bool(push_kernel.DONE_DISPATCHES)
    early_rows = done_dispatches and bool(push_kernel.EARLY_FIRST_ROWS)
    stages_down = done_starts_gate_half and bool(push_kernel.DONE_STAGES_SHARED_DOWN)
    combine_smem = bool(fused_pairs and push_kernel.COMBINE_TABLES_IN_SMEM)
    vmem_arrivals = combine_smem and bool(push_kernel.COMBINE_ARRIVALS_IN_VMEM)
    # Where the exchange's done runs in the chip-pair shared gate_up (below),
    # its start also builds the routing payload and row order.
    route_knob = bool(local_route and push_plan_kernel.ROUTE_IN_EXCHANGE_START)

    def expert_kernel(
        fused,
        tables_in_hbm=False,
        shared_down=None,
        w1_prefetch=False,
        payload_in_vmem=False,
    ):
        return build_push_moe_kernel(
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
            trimmed_weights=trimmed_weights,
            push_tokens=t_local,
            sc_prepush=0 if fused else n_pre,
            height_rungs_override=height_rungs_override,
            roll_top_rung=roll_top_rung,
            tail_barrier=tail_barrier,
            hbm_staging=hbm_staging,
            dispatch_ahead=dispatch_ahead,
            single_barrier=bool(single_barrier),
            pair_tables=(
                (
                    ("block", block),
                    ("e_total", e_total),
                    ("replicas", copy_replicas),
                    ("scale_rows", scale_rows),
                    ("t_local", t_local),
                    ("topk", topk),
                )
                if fused
                else None
            ),
            tables_in_hbm=tables_in_hbm,
            own_rows_direct=bool(own_rows_direct),
            shared_down=shared_down,
            w1_prefetch=w1_prefetch,
            handed_dispatch=w1_prefetch and done_dispatches,
            early_first_rows=w1_prefetch and done_dispatches and early_rows,
            combine_smem=combine_smem and fused,
            vmem_arrivals=vmem_arrivals and fused,
            payload_in_vmem=payload_in_vmem,
            **density_build_kwargs(e_total, e_logical, ep, T, topk, capacity),
        )

    def exchange_all_gather(packed, rank_l):
        """The routing exchange all-gather of the flat i32 payload."""
        if tc_exchange:
            return build_tc_exchange_all_gather(
                ep=ep, width=packed.size, single_barrier=bool(single_barrier)
            )(packed, rank_l[0, 0])
        return lax.all_gather(packed, ax, axis=0, tiled=True)

    def unpack_operands(scales_gating_biases):
        """(w1 scale, w2 scale, gate, hash ids, score bias, slot table, load
        accumulator, shared expert, bias iterator)."""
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
        shared_l = tuple(next(operands) for _ in range(4)) if has_shared else None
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

    def quantize_local(x_l, rank_l, gate_l, hash_l, shared=False):
        """v2's: split this shard's rows out of a replica group, quantize.

        With `shared`, also the rows quantized for the fused shared expert
        where the rowquant kernel serves them, else None."""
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
        quantized = form.quantized_activations
        if quantized and rowquant_kernel and rowquant_applies(rows_bf16):
            q_l, row_scale_l, *shared_q = rowquant_fp8_rows(rows_bf16, shared=shared)
            return gate_l, hash_l, q_l, row_scale_l, tuple(shared_q) or None
        if quantized:
            q_l, row_scale_l = rowquant_fp8(rows_bf16)
        else:
            q_l, row_scale_l = rows_bf16, None
        q_l = q_l.reshape(t_local, hidden // HIDDEN_LANE_BLOCK, HIDDEN_LANE_BLOCK)
        return gate_l, hash_l, q_l, row_scale_l, None

    def select_local(
        gate_l, hash_l, score_bias_l, row_scale_l, expert_slot_l, rank_l, route=False
    ):
        """v2's: top-k, router weights, and this shard's routing payload;
        with `route` (the exchange start builds the payload), the payload is
        (pairs, row-scale bits) and there is no early sort."""
        me = rank_l[0, 0]
        if row_bias:
            score_bias_l = token_layout.split(score_bias_l, me)
        scores = _apply_scoring_fn(gate_l, scoring_fn)
        select_rows = MAX_ROUTING_BLOCK
        while t_local % select_rows:
            select_rows //= 2
        if hash_l is not None:
            topk_idx = hash_l.astype(jnp.int32)
            topk_weights = jnp.take_along_axis(scores, topk_idx, axis=-1)
            if expert_slot_l is not None:
                topk_idx = _to_slots(
                    topk_idx, expert_slot_l, me * t_local, onehot=onehot_slots
                )
        elif score_bias_l is None:
            topk_weights, topk_idx = pallas_select(
                scores, topk=topk, block_rows=select_rows
            )
        else:
            topk_weights, topk_idx = pallas_select(
                scores + score_bias_l.astype(jnp.float32),
                topk=topk,
                block_rows=select_rows,
                weight_scores=scores,
            )
        if expert_slot_l is not None and hash_l is None:
            topk_idx = _to_slots(
                topk_idx, expert_slot_l, me * t_local, onehot=onehot_slots
            )
        if replica_slots:
            # Router id -> its primary slot, past the copies of lower shards.
            primaries = g_local - replica_slots
            topk_idx = topk_idx + replica_slots * (topk_idx // primaries)
        topk_idx = _relabel_expert_ids_to_mesh_order(
            topk_idx, g_local=g_local, mesh_ep_ranks=mesh_ep_ranks
        )
        # A row carrying no real score routes nowhere (see v2).
        row_routes = _row_routes(scores, gate_l)
        if renormalize:
            denom = jnp.maximum(topk_weights.sum(axis=-1, keepdims=True), 1e-20)
            topk_weights = topk_weights / jnp.where(row_routes, denom, 1.0)
        if routed_scaling_factor != 1.0:
            topk_weights = topk_weights * jnp.float32(routed_scaling_factor)
        topk_weights = jnp.where(row_routes, topk_weights, 0.0)
        topk_idx = jnp.where(row_routes, topk_idx, jnp.int32(e_total))
        if replica_slots and copy_split_rows and (not copy_replicas or large_copy_cost):
            # After the padding rows route nowhere, so only real rows count.
            topk_idx = large_step_copy_slots(
                topk_idx,
                ep=ep,
                g=g_local,
                replicas=replica_slots,
                split_rows=copy_split_rows,
                me=rank_l[0, 0] if copy_split_self else None,
            )
        local_blocks = topk_idx.astype(jnp.int32).reshape(
            t_local * topk // block, block
        )
        pairs = local_blocks.reshape(-1)
        if wide_pairs:
            # (counts, seg_start, row map, payload words); the payload carries
            # each pair's rank with its expert, for build_pair_rows.
            local_ranks = build_local_ranks(
                pairs, e_total=e_total, topk=topk, block=block
            )
            block_hist, counts, pairs = None, local_ranks[0], local_ranks[3]
        else:
            local_ranks = None
            block_hist = pair_block_hist(local_blocks, e_total)
            counts = block_hist.sum(axis=0)
        scale_bits_l = (
            None
            if row_scale_l is None
            else (
                lax.bitcast_convert_type(
                    row_scale_l[:, 0].astype(jnp.float32), jnp.int32
                )
            )
        )
        early_sort = None
        if route:
            packed = (pairs, scale_bits_l)
        elif local_route:
            packed, tok, seg_start = build_local_route(
                pairs, scale_bits_l, topk=topk, e_total=e_total, layout=layout
            )
            early_sort = (tok, seg_start)
        else:
            packed = _pack_routing_exchange(pairs, scale_bits_l, counts, layout)
        return (
            topk_weights,
            packed,
            local_blocks,
            block_hist,
            row_routes,
            local_ranks,
            early_sort,
        )

    def compute_local(
        q_sorted,
        seg_start,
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
        pre_tables=None,
        x_l=None,
        shared_fn=None,
        exchange_slab=None,
        copy_moved=None,
        dispatch=None,
        shared_down=None,
    ):
        """Dispatch tables, SparseCore pre-push, plan, kernel and combine.

        `pre_tables`, where the exchange kernel already built them, are
        build_push_tables' outputs; `shared_fn(x_l)`, the shared expert (or
        what is left of it), computed between the pre-push and the kernel;
        `copy_moved`, the exchange kernel's copy choice flags (`copy_replicas`);
        `dispatch`, the (slab, receive semaphores) the exchange start
        allocated for an expert kernel that builds the pair tables itself;
        `shared_down`, (w2, s2) where shared_fn stops after gate/up and the
        expert kernel runs the down projection."""
        me = rank_l[0, 0]
        fused = dispatch is not None
        n_pre_l = 0 if fused else n_pre
        sd_build = None
        if shared_down is not None:
            sd_inter, sd_k = shared_down[0].shape
            down_width, depth, split = shared_down_tuning(t_local, sd_k, sd_inter)
            # At most 512 columns a window (the T1024 tuning's), which fits
            # beside the expert kernel's weight slots; a window's width does
            # not change its products.
            sd_build = (t_local, sd_k, sd_inter, min(down_width, 512), depth, split)
        kfn = expert_kernel(fused, shared_down=sd_build)
        pairs_g, scale_bits_g, rows_by_dest = _unpack_routing_exchange(
            exchange, layout, t_local, topk, e_total
        )
        # The step's rows per physical slot, summed over every source rank:
        # identical on every shard, so the accumulator stays replicated.
        updated_load = (
            None
            if expert_load_l is None
            else expert_load_l
            + _unpermute_load_to_ep_rank_order(
                rows_by_dest.sum(axis=0).astype(jnp.int32),
                g_local=g_local,
                mesh_ep_ranks=mesh_ep_ranks,
            )
        )
        with jax.named_scope("moe_dispatch_tables"):
            runs = run_tables(rows_by_dest)
            shard_tables = None
            if pre_tables is not None:
                seg, dmeta, visit, counts_sc, *shard_tables = pre_tables
            elif table_kernel:
                seg, dmeta, visit, counts_sc, *shard_tables = build_push_tables(
                    rows_by_dest,
                    seg_start,
                    me,
                    ep=ep,
                    n_pre=n_pre_l,
                    tile_m=capacity,
                    light_prepush=light_prepush,
                )
            elif fused_dispatch_meta:
                seg, dmeta, _, visit, counts_sc = push_dispatch_tables(
                    runs[3],
                    runs[2],
                    rows_by_dest,
                    me,
                    seg_start,
                    e_total=e_total,
                    ep=ep,
                    n_pre=n_pre_l,
                )
            else:
                seg, dmeta, visit_all = push_dispatch_segments(
                    runs[3],
                    runs[2],
                    rows_by_dest,
                    me,
                    seg_start,
                    e_total=e_total,
                    ep=ep,
                )
                recv_by_e = dmeta[g_local + 1 : 2 * g_local + 1]
                S = ep * g_local
                seg_n = jnp.bitwise_and(seg[:S], 65535).reshape(g_local, ep)
                seg_remote = (jnp.arange(ep)[None, :] != me).astype(jnp.int32)
                visit = lax.dynamic_slice(visit_all, (me, 0), (1, g_local)).reshape(
                    g_local
                )
                # Rows landing here at each pre-pushed visit position.
                vis_s = visit[:n_pre_l]
                hit_s = (
                    vis_s[:, None] == jnp.arange(g_local, dtype=jnp.int32)[None, :]
                ) & (vis_s[:, None] >= 0)
                rows_at_v = jnp.sum(jnp.where(hit_s, recv_by_e[None, :], 0), axis=1)
                # The kernel waits only the remote rows IT sends: positions >= n_pre.
                n_rem_tc = (
                    jnp.sum(seg_n[n_pre_l:] * seg_remote).astype(jnp.int32).reshape(1)
                )
                dmeta = jnp.concatenate(
                    [dmeta[: 2 * g_local + 1], n_rem_tc, dmeta[2 * g_local + 2 :]]
                )
                # SparseCore core c pushes the positions v with v % 2 == c.
                counts_sc = jnp.stack(
                    [
                        jnp.sum(rows_at_v[0:n_pre_l:2]),
                        jnp.sum(rows_at_v[1:n_pre_l:2]),
                        jnp.sum(seg_n[0:n_pre_l:2] * seg_remote),
                        jnp.sum(seg_n[1:n_pre_l:2] * seg_remote),
                    ]
                ).astype(jnp.int32)
        # Compute the pre-push operands before the routing plan, so XLA
        # launches the SparseCore dispatch ahead of it and the two overlap.
        # The plan reads pairs_g, so it follows the barrier either way; the
        # run tables only add a layout copy at it (`slim_prepush_barrier`).
        barriered_runs = () if slim_prepush_barrier else tuple(runs)
        # The shared expert's rows come out of the same barrier as the
        # pre-push operands, so it cannot be scheduled ahead of them.
        shared_x = (x_l,) if shared_fn is not None else ()
        # q_sorted is None when the fused shared expert copies the rows
        # (shared_row_copies): an empty pytree through the barrier.
        (
            q_sorted,
            seg,
            counts_sc,
            dmeta,
            visit,
            pairs_g,
            scale_bits_g,
            *rest,
        ) = lax.optimization_barrier(
            (q_sorted, seg, counts_sc, dmeta, visit, pairs_g, scale_bits_g)
            + shared_x
            + barriered_runs
        )
        shared_x, barriered_runs = rest[: len(shared_x)], rest[len(shared_x) :]
        if not slim_prepush_barrier:
            runs = barriered_runs
        shared_out = ()
        if q_sorted is None:
            # The shared expert's kernel copies the rows the pre-push reads.
            with jax.named_scope("moe_shared_expert"):
                shared_res, q_sorted = shared_fn(*shared_x)
            # With shared_down: the intermediate (hq, hs) the kernel finishes.
            shared_out = tuple(shared_res) if shared_down else (shared_res,)
        slab = (
            dispatch[0]
            if fused
            else sc_dispatch_chunk_2core(
                q_sorted,
                seg,
                counts_sc,
                ep=ep,
                g_local=g_local,
                v0=0,
                v1=n_pre_l,
                slab_rows=ragged_stride,
                name=f"moe_sc_prepush_2c_s{n_pre_l}",
                rank=me,
            )
        )
        if shared_fn is not None and not shared_out:
            with jax.named_scope("moe_shared_expert"):
                shared_out = (shared_fn(*shared_x),)
        plan_kw = dict(
            e_total=e_total,
            ep=ep,
            t_local=t_local,
            block=block,
            tile_m=capacity,
            shard_stride=ragged_stride,
        )
        gathered = None
        # The wide path's payload carries ranked words, not expert ids.
        if sharded_plan and not wide_pairs:
            gathered = GatheredPairs(
                expert_blocks=pairs_g.reshape(T * topk // block, block),
                local_blocks=local_blocks,
                block_hist=block_hist,
                rows_by_dest=rows_by_dest,
                n_tokens=T,
                topk=topk,
            )
        pair_tables = None
        routing_inputs = None
        routing = None
        pair_slab = None
        pair_inputs = None
        if wide_pairs:
            # The per-pair lookups, from the payload's ranked pairs.
            assert shard_tables is not None
            pos_k, mirror_k, slab_row = build_pair_rows(
                exchange_slab,
                *shard_tables[4],
                me,
                ep=ep,
                t_local=t_local,
                topk=topk,
                e_total=e_total,
                shard_stride=ragged_stride,
                replicas=copy_replicas,
                moved=copy_moved,
            )
            pair_tables = (pos_k, mirror_k)
        elif fused:
            # The expert kernel builds them (and the scale slab) itself.
            assert shard_tables is not None and exchange_slab is not None
            pair_inputs = (
                (exchange_slab, *shard_tables[4])
                + (() if copy_moved is None else (copy_moved,))
                + (dispatch[1],)
            )
            slab_row = None
        elif pair_kernel_tables and exchange_slab is not None:
            # The per-pair lookups and the scale slab, from the payload.
            assert shard_tables is not None
            pos_k, mirror_k, pair_slab = build_pair_tables(
                exchange_slab,
                *shard_tables[4],
                me,
                ep=ep,
                t_local=t_local,
                topk=topk,
                block=block,
                e_total=e_total,
                scale_rows=scale_rows,
                replicas=copy_replicas,
                moved=copy_moved,
            )
            pair_tables = (pos_k, mirror_k)
            slab_row = None
        elif kernel_plan_tables:
            # The table kernel built the plan's small tables; only the
            # per-pair lookups are left.
            assert shard_tables is not None
            if copy_moved is not None:
                # Its bases are per primary slot already; the slab rows
                # follow the pairs onto their chosen slots.
                gathered = gathered._replace(
                    expert_blocks=chosen_slots(
                        gathered.expert_blocks,
                        copy_moved,
                        ep=ep,
                        g=g_local,
                        replicas=copy_replicas,
                    )
                )
            pair_tables = routing_pairs_from_tables(
                me,
                gathered,
                *shard_tables[4],
                e_total=e_total,
                ep=ep,
                t_local=t_local,
                block=block,
                shard_stride=ragged_stride,
            )
            slab_row = pair_tables[2]
        elif sharded_plan and shard_tables is None:
            # The sharded plan's consumer inputs, through the fused routing
            # metadata (routing.prepare_routing) where it admits the shape.
            assert gathered is not None
            routing_inputs = prepare_routing(me, gathered, tuple(runs), **plan_kw)
            slab_row = routing_inputs.slab_row
        else:
            if sharded_plan:
                routing = build_routing_tables_sharded(me, gathered, runs, **plan_kw)
            else:
                routing = build_routing_tables(pairs_g.reshape(T, topk), **plan_kw)
            # Both slab tables scatter onto this shard's own slab. The rows of
            # the other shards are dropped where they are computed rather than
            # built into a replicated slab and sliced away afterwards.
            slab_row = local_slab_rows(routing, me, shard_stride=ragged_stride)
        # Keep the scale-slab scatter (a SparseCore offload) behind the
        # pre-push on the SparseCore queue. The shared expert joins here, so
        # the expert kernel, which reads the slab, cannot start before it.
        # The pair kernel's finished slab takes the slab rows' place.
        slab_in = slab_row if pair_slab is None else pair_slab
        if early_scale_scatter == 2:
            # Nor behind the pre-push: the scatter may take the SparseCore
            # first; the light pre-push still lands under the shared expert.
            slab_in, scale_bits_g = lax.optimization_barrier((slab_in, scale_bits_g))
        elif early_scale_scatter:
            # The shared expert joins after the scatter instead (below), so
            # the scatter's SparseCore work can run under it.
            slab_in, scale_bits_g, slab = lax.optimization_barrier(
                (slab_in, scale_bits_g, slab)
            )
        else:
            slab_in, scale_bits_g, slab, *shared_out = lax.optimization_barrier(
                (slab_in, scale_bits_g, slab) + shared_out
            )
        # The activation row scale, scattered onto the slab row each routed
        # pair computes on (v2's scale slab; see there).
        if fused:
            scale_slab = None
        elif form.quantized_activations and pair_slab is not None:
            scale_slab = slab_in
        elif form.quantized_activations:
            slab_row = slab_in
            scale_bits = (
                _repeat_bits(cast(jax.Array, scale_bits_g), topk)
                if matmul_scale_repeat
                else jnp.repeat(cast(jax.Array, scale_bits_g), topk)
            )
            if onehot_scale_slab and slab_row.size <= ONEHOT_SCALE_SLAB_MAX_PAIRS:
                scale_slab = _scale_slab_onehot(slab_row, scale_bits, scale_rows)
            else:
                scale_slab = lax.bitcast_convert_type(
                    jnp.zeros((scale_rows * HIDDEN_LANE_BLOCK,), jnp.int32)
                    .at[slab_row]
                    .add(scale_bits, mode="drop"),
                    jnp.float32,
                ).reshape(scale_rows, HIDDEN_LANE_BLOCK)
        else:
            scale_slab = None
        if fused and shared_out:
            # The shared expert stays ahead of the expert kernel (it reads
            # the weights XLA stages behind the shared gate_up).
            pair_inputs, slab, *shared_out = lax.optimization_barrier(
                (pair_inputs, slab) + tuple(shared_out)
            )
        if early_scale_scatter and shared_out and scale_slab is not None:
            scale_slab, slab, *shared_out = lax.optimization_barrier(
                (scale_slab, slab) + tuple(shared_out)
            )
        # The expert kernel takes its five per-(expert, destination) tables
        # [ep, g_local] (kernel.py, where they are unpacked); the table kernel
        # and prepare_routing build them so, the v2 shard tables [g_local, ep].
        if shard_tables is not None:
            kernel_tables, expert_rows, slab_base, counts, _ = shard_tables
        elif routing_inputs is not None:
            kernel_tables = routing_inputs.kernel_tables
            expert_rows = routing_inputs.expert_rows
            slab_base = routing_inputs.slab_base
            counts = routing_inputs.counts
        else:
            assert routing is not None
            block_tables = shard_transport_tables_in_blocks(
                routing, me, e_total=e_total, ep=ep
            )
            row_tables = shard_push_tables_in_rows(routing, me, e_total=e_total, ep=ep)
            expert_rows, slab_base = shard_expert_slabs(
                routing, me, e_total=e_total, ep=ep
            )
            counts = shard_count_vector(
                routing, expert_rows, me, e_total=e_total, ep=ep
            )
            kernel_tables = tuple(
                t.T for t in (*block_tables[:3], block_tables[5], row_tables[0])
            )
        recv_rows = arrival_rows(t_local * topk, e_total, vmem_arrivals and fused)
        w1b_k = next(bias_it).reshape(g_local, 2 * inter) if has_w1_bias else None
        w2b_k = next(bias_it).reshape(g_local, hidden) if has_w2_bias else None
        arrivals, arrival_scales, *combine_tables = kfn(
            kernel_tables,
            expert_rows,
            slab_base,
            q_sorted,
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
            dispatch=(seg, dmeta),
            slab=slab,
            pair_inputs=pair_inputs,
            shared_down_inputs=(
                None if shared_down is None else (*shared_out, *shared_down)
            ),
            combine_inputs=(
                (topk_weights, row_routes) if fused and combine_smem else None
            ),
        )
        if shared_down is not None:
            *combine_tables, shared_res = combine_tables
            shared_out = (shared_res,)

        # The destination's own table: one arrival row per selection slot.
        if combine_tables:
            pos = mirror_pos = None  # the kernel's combine_tables stand in
        elif pair_tables is not None:
            pos, mirror_pos = pair_tables[0], pair_tables[1]
        elif routing_inputs is not None:
            pos, mirror_pos = routing_inputs.pos, routing_inputs.mirror_pos
        elif sharded_plan:
            pos = cast(ShardRoutingTables, routing).pos
            mirror_pos = cast(ShardRoutingTables, routing).mirror_pos
        else:
            pos = lax.dynamic_slice(
                cast(RoutingTables, routing).arrival_row,
                (me * t_local, 0),
                (t_local, topk),
            )
            mirror_pos = lax.dynamic_slice(
                cast(RoutingTables, routing).mirror_row,
                (me * t_local, 0),
                (t_local, topk),
            )
        return combine_out(
            arrivals,
            arrival_scales,
            combine_tables,
            pos,
            mirror_pos,
            topk_weights,
            row_routes,
            out_dtype,
            shared_out,
            updated_load,
        )

    def combine_out(
        arrivals,
        arrival_scales,
        combine_tables,
        pos,
        mirror_pos,
        topk_weights,
        row_routes,
        out_dtype,
        shared_out,
        updated_load,
    ):
        """The combine (with the folded shared add) and the layer's outputs."""
        # A row that routed nowhere read arrival rows nobody wrote; its weight is
        # zero, but zero times an unwritten NaN is not: such rows are zeroed.
        fold = None
        if shared_output_scale is not None:
            if shared_out[0].dtype != out_dtype:
                raise ValueError(
                    f"the shared output is {shared_out[0].dtype}, the routed "
                    f"{jnp.dtype(out_dtype).name}: the folded add takes one dtype"
                )
            # The shared expert ran on the shard's own rows, the combine's
            # only when no replica group splits them.
            if len(token_layout.groups[0]) != 1:
                raise ValueError("the folded shared add needs unsplit token rows")
            fold = (row_routes.reshape(-1), shared_out[0], shared_output_scale)
            shared_out = ()
        combined = _combine_arrivals_fs(
            arrivals,
            arrival_scales,
            pos,
            mirror_pos,
            topk_weights,
            out_dtype,
            decode=decode_combine,
            fold=fold,
            routes=row_routes.reshape(-1),
            # The packed table, or (combine_smem) the three handed in SMEM.
            tables=(
                None
                if not combine_tables
                else tuple(combine_tables)
                if combine_smem
                else combine_tables[0]
            ),
            vmem_arrivals=vmem_arrivals and bool(combine_tables),
        )
        if fold is None:
            combined = jnp.where(row_routes, combined, jnp.zeros_like(combined))
        out = token_layout.restore(combined, ax)
        outs = (out,) + (() if updated_load is None else (updated_load,))
        outs += tuple(shared_out)
        return outs if len(outs) > 1 else out

    def compute_local_hbm_tables(
        tables,
        pair_operands,
        q_sorted,
        dispatch,
        topk_weights,
        row_routes,
        w1_l,
        w2_l,
        w1s_l,
        w2s_l,
        bias_it,
        out_dtype,
        rank_l,
        x_l,
        shared_fn,
        w1_prefetched=None,
        staged_down=None,
    ):
        """compute_local after the shared gate_up kernel ran the exchange's done
        call (`exchange_done_in_shared`): the shared expert's down projection,
        the expert kernel on the tables that call left in HBM, the combine.
        `w1_prefetched`: the gate/up weight slots that call started visit 0's
        slab into, with their semaphores (expert kernel's w1_prefetch);
        `staged_down`: (the semaphore of the down weight that call copied into
        those slots, its column scales), for the down projection instead of
        shared_fn's."""
        with jax.named_scope("moe_shared_expert"):
            if staged_down is None:
                shared_out = (shared_fn(x_l),)
            else:
                # Reads the slots: the barrier below puts the expert kernel,
                # which writes them, after this.
                shared_out = (
                    fp8_down_resident(x_l, w1_prefetched[0], *staged_down, index=1),
                )
        # The shared expert stays ahead of the expert kernel (it reads the
        # weights XLA stages behind the shared gate_up).
        tables, pair_operands, q_sorted, slab, *shared_out = lax.optimization_barrier(
            (tables, pair_operands, q_sorted, dispatch[0]) + shared_out
        )
        recv_rows = arrival_rows(t_local * topk, e_total, vmem_arrivals)
        w1b_k = next(bias_it).reshape(g_local, 2 * inter) if has_w1_bias else None
        w2b_k = next(bias_it).reshape(g_local, hidden) if has_w2_bias else None
        # Only the done-in-shared path comes here: the exchange start built
        # the payload (route_knob) and the peers' payloads landed in VMEM.
        kernel = expert_kernel(
            True,
            True,
            w1_prefetch=w1_prefetched is not None,
            payload_in_vmem=route_knob,
        )
        arrivals, arrival_scales, *combine_tables = kernel(
            tables,
            None,
            None,
            q_sorted,
            None,
            w1_l,
            w2_l,
            w1s_l,
            w2s_l,
            w1b_k,
            w2b_k,
            recv_rows=recv_rows,
            visit=None,
            counts=None,
            rank=rank_l,
            dispatch=None,
            slab=slab,
            pair_inputs=pair_operands + (dispatch[1],),
            w1_prefetched=w1_prefetched,
            combine_inputs=(topk_weights, row_routes) if combine_smem else None,
        )
        return combine_out(
            arrivals,
            arrival_scales,
            combine_tables,
            None,
            None,
            topk_weights,
            row_routes,
            out_dtype,
            shared_out,
            None,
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
        pre_tables = None
        exchange_slab = None
        copy_moved = None
        shared_in, shared_fn = x_l, None
        # On its unfused path the shared expert splits around the exchange.
        split_shared = (
            split_exchange
            and exchange_row_gather
            and exchange_tables
            and shared_l is not None
            and not shared_expert_fused(x_l, *shared_l)
        )
        # Every shard runs the same step size, so both cores of a chip take
        # the same branch.
        pair_shared = (
            shared_chip_pairs is not None
            and shared_l is not None
            and shared_expert_pair_supported(x_l, *shared_l)
        )
        # The fused shared expert copies the exchange's sorted rows itself.
        rows_in_shared = bool(
            shared_row_copies
            and exchange_row_gather
            and exchange_tables
            and shared_l is not None
            and not split_shared
            and not pair_shared
            and shared_expert_fused(x_l, *shared_l)
        )
        gate_l, hash_l, q_l, row_scale_l, shared_q = quantize_local(
            x_l,
            rank_l,
            gate_l,
            hash_l,
            shared=bool(
                shared_prequant and rows_in_shared and len(token_layout.groups[0]) == 1
            ),
        )
        if shared_q is not None:
            # fused_shared_expert takes the (rows, scales) pair as its x.
            shared_in = shared_q
        # The expert kernel runs the down projection of the prequantized rows.
        shared_down = (
            (shared_l[2], shared_l[3])
            if shared_down_in_kernel
            and shared_q is not None
            and shared_down_tuning(*x_l.shape, shared_l[2].shape[0]) is not None
            else None
        )
        # The exchange start builds the routing payload (route_knob) on the
        # path whose done runs in the chip-pair shared gate_up.
        route_in_start = bool(
            route_knob
            and fused_pairs
            and split_shared
            and pair_shared
            and exchange_done_in_shared
            and expert_load_l is None
        )
        (
            topk_weights,
            packed,
            local_blocks,
            block_hist,
            row_routes,
            local_ranks,
            early_sort,
        ) = select_local(
            gate_l,
            hash_l,
            score_bias_l,
            row_scale_l,
            expert_slot_l,
            rank_l,
            route=route_in_start,
        )
        gate_up, mlp = fp8_swiglu_gate_up, fp8_swiglu_mlp
        if pair_shared:
            pair_kw = dict(rank=rank_l[0, 0], pairs=chip_pair_ids)
            gate_up = functools.partial(fp8_swiglu_gate_up_pair, **pair_kw)
            mlp = functools.partial(fp8_swiglu_mlp_pair, **pair_kw)
        if shared_l is not None:
            assert shared_limit is not None
            w13, s13, w2, s2 = shared_l
            if split_shared:
                shared_fn = functools.partial(fp8_swiglu_down, w2=w2, s2=s2)
            else:
                shared_fn = functools.partial(
                    mlp, w13=w13, s13=s13, w2=w2, s2=s2, limit=shared_limit
                )
        # The expert kernel builds the pair tables itself on the split
        # exchange, whose start then also allocates its dispatch slab.
        fused = fused_pairs and split_shared
        # The chip-pair shared gate_up kernel is the exchange's done call too;
        # expert_load (summed from the exchanged counts in XLA) needs done's.
        done_in_shared = (
            fused and pair_shared and exchange_done_in_shared and expert_load_l is None
        )
        dispatch = None
        if exchange_row_gather:
            # The sorted rows are copied by the exchange kernel itself.
            if route_in_start:
                # The exchange start sorts the rows itself.
                tok = seg_start = None
            elif wide_pairs:
                # The row map: build_local_ranks' scatter form of `tok`.
                _, seg_start, tok, _ = local_ranks
            elif early_sort is not None:
                tok, seg_start = early_sort
            else:
                with jax.named_scope("moe_early_qsort"):
                    tok, seg_start = local_sort_tokens(
                        local_blocks.reshape(-1),
                        block_hist.sum(axis=0),
                        e_total=e_total,
                        topk=topk,
                        bf16_counts=bf16_sort_counts,
                    )
            table_kw = dict(
                ep=ep,
                width=layout[-1],
                n_rows=t_local * topk if route_in_start else tok.shape[0],
                count_at=layout[1],
                e_total=e_total,
                n_pre=0 if fused else n_pre,
                tile_m=capacity,
                light_prepush=light_prepush,
                single_barrier=bool(single_barrier),
                scatter_rows=wide_pairs,
                replicas=copy_replicas,
                copy_cost=large_copy_cost,
            )
            if split_shared:
                start, done = build_exchange_rows_tables_split(
                    **table_kw,
                    # The payload rows the pair tables read, where they apply.
                    payload_pair_rows=(
                        pair_payload_rows(t_local, topk) if pair_kernel_tables else 1
                    ),
                    dispatch_slab=(
                        (
                            (
                                ragged_stride,
                                hidden // HIDDEN_LANE_BLOCK,
                                HIDDEN_LANE_BLOCK,
                            ),
                            jnp.dtype(form.act_dtype).name,
                            g_local,
                        )
                        if fused
                        else None
                    ),
                    route=(
                        (topk, t_local, e_total, layout, packed[1] is not None)
                        if route_in_start
                        else None
                    ),
                )
                if route_in_start:
                    handle = start(*packed, rank_l[0, 0], q_l)
                else:
                    handle = start(packed, rank_l[0, 0], q_l, tok)
                dispatch = handle[1] if fused else None
                # The shared expert's gate_up runs while the rows are in flight.
                shared_in, handle = lax.optimization_barrier((shared_in, handle))
                side_out = None
                w1_prefetch = None
                stage = False
                if (
                    done_in_shared
                    and done_starts_gate_half
                    and expert_kernel(True, True).prefetches
                ):
                    spec = expert_kernel(True, True, w1_prefetch=True).w1_prefetch
                    w1_prefetch = (w1_l, spec, push_kernel.WEIGHT_DMA_PRIORITY)
                    stage = stages_down and down_fits_slots(spec.slots, w2)
                with jax.named_scope("moe_shared_expert"):
                    if done_in_shared:
                        side, unpack_done = exchange_done_side(
                            handle,
                            q_l,
                            ep=ep,
                            count_at=layout[1],
                            e_total=e_total,
                            tile_m=capacity,
                            light_prepush=light_prepush,
                            replicas=copy_replicas,
                            copy_cost=large_copy_cost,
                            w1_prefetch=w1_prefetch,
                            staged_down=w2 if stage else None,
                            x_in_vmem=route_in_start,
                        )
                        shared_in, side_out = gate_up(
                            shared_in, w13, s13, limit=shared_limit, side=side
                        )
                    else:
                        shared_in = gate_up(shared_in, w13, s13, limit=shared_limit)
                if done_in_shared:
                    # The handle is spent: its buffers are the kernel's
                    # aliased outputs now, and a later use would copy them.
                    shared_in, side_out = lax.optimization_barrier(
                        (shared_in, side_out)
                    )
                else:
                    shared_in, handle = lax.optimization_barrier((shared_in, handle))
                if done_in_shared:
                    q_sorted, tables, pair_operands, *w1_prefetched = unpack_done(
                        side_out
                    )
                    staged_down = (w1_prefetched.pop(), s2) if stage else None
                    return compute_local_hbm_tables(
                        tables,
                        pair_operands,
                        q_sorted,
                        dispatch,
                        topk_weights,
                        row_routes,
                        w1_l,
                        w2_l,
                        w1s_l,
                        w2s_l,
                        bias_it,
                        x_l.dtype,
                        rank_l,
                        shared_in,
                        shared_fn,
                        *w1_prefetched,
                        staged_down=staged_down,
                    )
                outs = done(handle, q_l, seg_start)
            elif exchange_tables:
                outs = build_exchange_rows_tables(
                    **table_kw, copy_rows=not rows_in_shared
                )(packed, rank_l[0, 0], q_l, tok, seg_start)
                if rows_in_shared:
                    shared_fn = functools.partial(
                        fused_shared_expert,
                        w13=w13,
                        s13=s13,
                        w2=w2,
                        s2=s2,
                        limit=shared_limit,
                        rows=q_l,
                        row_map=tok,
                        scatter_rows=wide_pairs,
                        gate_up_only=shared_down is not None,
                    )
            else:
                outs = None
                exchange, q_sorted = build_tc_exchange_all_gather_rows(
                    ep=ep,
                    width=layout[-1],
                    n_rows=tok.shape[0],
                    single_barrier=bool(single_barrier),
                )(packed, rank_l[0, 0], q_l, tok)
            if outs is not None:
                if copy_replicas:
                    *outs, copy_moved = outs
                exchange, q_sorted, *pre_tables, exchange_slab = outs
            exchange = exchange.reshape(ep, layout[-1])
        else:
            # Issue the routing exchange before the local sort, so the sort
            # runs on the TensorCore while the exchange is in flight.
            my_counts = block_hist.sum(axis=0)
            packed, q_l, local_blocks, my_counts = lax.optimization_barrier(
                (packed, q_l, local_blocks, my_counts)
            )
            exchange = exchange_all_gather(packed, rank_l).reshape(ep, layout[-1])
            with jax.named_scope("moe_early_qsort"):
                q_sorted, seg_start = local_sort_activations(
                    local_blocks.reshape(-1),
                    my_counts,
                    q_l,
                    e_total=e_total,
                    topk=topk,
                    bf16_counts=bf16_sort_counts,
                )
        exchange, q_sorted, seg_start = lax.optimization_barrier(
            (exchange, q_sorted, seg_start)
        )
        return compute_local(
            q_sorted,
            seg_start,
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
            pre_tables,
            shared_in,
            shared_fn,
            exchange_slab,
            copy_moved,
            dispatch,
            shared_down,
        )

    bias_args = tuple(b for b in (w1_bias, w2_bias) if b is not None)
    scale_args = (w1_scale, w2_scale) if form.has_scales else ()
    # `rank` rides the mesh axis so each shard reads its own index out of it;
    # see v2 for why a torch_tpu caller must pass it as a real operand.
    if rank is None:
        rank = jnp.arange(ep, dtype=jnp.int32).reshape(ep, 1)
    score_bias_args = (score_bias,) if has_score_bias else ()
    hash_args = (hash_topk_ids,) if has_hash_ids else ()
    # Replicated like the score bias: indexed by global expert / slot id.
    expert_slot_args = (expert_slot,) if has_expert_slot else ()
    expert_load_args = (expert_load,) if has_expert_load else ()
    # Replicated: every shard holds the whole shared expert.
    shared_args = () if shared_expert is None else tuple(shared_expert)
    in_specs = (
        (P(ax),) * (5 + len(scale_args) + len(hash_args))
        # A per-token score bias rides with the gating rows.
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
    # What decode_step_rows pads each operand's rows with; None for operands
    # that carry no token rows.
    row_fill = (
        (0, None, None, None)
        + (None,) * len(scale_args)
        + (-jnp.inf,)  # gating: padded rows route nowhere
        + (0,) * len(hash_args)
        + (0 if row_bias else None,) * len(score_bias_args)
        + (None,) * (len(expert_slot_args) + len(expert_load_args) + len(shared_args))
        + (None,) * len(bias_args)
    )
    NS = jax.sharding.NamedSharding
    args = tuple(jax.device_put(a, NS(mesh, sp)) for a, sp in zip(args, in_specs))
    key = (
        mesh,
        T,
        in_rows,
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
        pad_scale_rows,
        gating.dtype,
        has_w1_bias and w1_bias.dtype,
        has_w2_bias and w2_bias.dtype,
        scoring_fn,
        has_score_bias and cast(jax.Array, score_bias).dtype,
        row_bias,
        has_hash_ids and cast(jax.Array, hash_topk_ids).dtype,
        has_expert_slot and tuple(cast(jax.Array, expert_slot).shape),
        has_expert_load,
        float(routed_scaling_factor),
        logical_intermediate_size,
        trimmed_weights,
        n_pre,
        tc_exchange,
        height_rungs_override,
        roll_top_rung,
        tail_barrier,
        bool(onehot_slots),
        hbm_staging,
        dispatch_ahead,
        bool(matmul_scale_repeat),
        exchange_row_gather,
        bool(bf16_sort_counts),
        bool(slim_prepush_barrier),
        bool(fused_dispatch_meta),
        bool(table_kernel),
        bool(exchange_tables),
        bool(kernel_plan_tables),
        has_shared and tuple((a.shape, a.dtype) for a in shared_args),
        float(shared_limit) if has_shared and shared_limit is not None else False,
        None if shared_output_scale is None else float(shared_output_scale),
        int(light_prepush),
        bool(single_barrier),
        int(early_scale_scatter),
        bool(split_exchange),
        bool(onehot_scale_slab),
        bool(pair_kernel),
        bool(wide_pair_kernel),
        bool(decode_combine),
        shared_chip_pairs,
        replica_slots,
        copy_split_rows,
        bool(copy_split_self),
        bool(large_copy_choice),
        bool(shared_row_copies),
        fused_pairs,
        bool(exchange_done_in_shared),
        bool(own_rows_direct),
        bool(rowquant_kernel),
        bool(shared_prequant),
        bool(prefill_ladder),
        bool(shared_down_in_kernel),
        done_starts_gate_half,
        done_dispatches,
        early_rows,
        stages_down,
        combine_smem,
        vmem_arrivals,
        route_knob,
    )
    returns_shared = has_shared and shared_output_scale is None
    out_specs = (
        (P(ax),) + ((P(),) if has_expert_load else ()) + ((P(ax),) * returns_shared)
    )
    shard_fn = local_fn
    if t_local != in_rows:
        # decode_step_rows: the shard's rows padded to the bucket on entry
        # (gating -inf, so they route nowhere) and its row outputs cut back.
        row_outs = tuple(i for i, sp in enumerate(out_specs) if sp == P(ax))

        def shard_fn(*operands):
            operands = tuple(
                jnp.pad(
                    v,
                    ((0, t_local - in_rows),) + ((0, 0),) * (v.ndim - 1),
                    constant_values=fill,
                )
                if fill is not None
                else v
                for v, fill in zip(operands, row_fill, strict=True)
            )
            outs = local_fn(*operands)
            outs = outs if isinstance(outs, tuple) else (outs,)
            outs = tuple(
                o[:in_rows] if i in row_outs else o for i, o in enumerate(outs)
            )
            return outs if len(outs) > 1 else outs[0]

    out_specs = out_specs if len(out_specs) > 1 else out_specs[0]
    sm = _LAYER_SM_CACHE.get(key)
    if sm is None:
        with _LAYER_SM_CACHE_LOCK:
            sm = _LAYER_SM_CACHE.get(key)
            if sm is None:
                sm = jax.shard_map(
                    shard_fn,
                    mesh=mesh,
                    in_specs=in_specs,
                    out_specs=out_specs,
                    check_vma=False,
                )
                _LAYER_SM_CACHE[key] = sm
    return sm(*args)
