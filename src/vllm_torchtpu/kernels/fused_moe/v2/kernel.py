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
"""Fused expert-parallel MoE kernel: one Pallas TPU kernel computes the
expert half of an MoE layer for one expert-parallel shard and pushes each
result row to the shard that owns its token, so the layer needs no dense
combine reduce-scatter."""

import functools
import math
import threading
from typing import cast

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import envs

# The layout constants this kernel is built against, and the host module
# whose accounting decides what it may declare.
from vllm_torchtpu.kernels.fp8_wire import quant_apply, row_scale, rowquant_fp8
from vllm_torchtpu.kernels.fused_moe.v2 import host
from vllm_torchtpu.kernels.fused_moe.v2.host import (
    FP4,
    FP8,
    HIDDEN_LANE_BLOCK,
    OUT_PARITIES,
    PACK4,
    QB4,
    ROWBLK,
    align_up,
)

# The clamped GPT-OSS activation is the grouped-matmul kernel's own tested
# implementation, called here rather than copied.
from vllm_torchtpu.kernels.megablox.gmm_v2 import silu_and_mul_with_clamp, swigluoai
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

DN = (((1,), (0,)), ((), ()))
# The single-axis mesh name the layer's shard_map uses.
AXIS = "d"
# Columns of the intermediate the requantization does at a time. Chunking
# it keeps the live bf16 intermediate down; the width is a tuned choice.
QCHUNK = 512
# Output columns the four-bit FFN contracts at a time.
FP4_OUTPUT_CHUNK = 256
# Widest and narrowest output columns per weight-stream DMA on the
# single-slot fp4 path. DeepSeek-V4's 6144-wide gate/up and 7168-wide down
# slabs measured faster at 1024-column chunks than whole, and faster again
# at 2048 and 1792.
MAX_STREAM_CHUNK = 2048
MIN_STREAM_CHUNK = 1024


def stream_chunk(width):
    """Output columns per weight-stream DMA of a `width`-column slab: the
    widest whole number of FP4_OUTPUT_CHUNK that divides it, at most
    MAX_STREAM_CHUNK. 0 if none is MIN_STREAM_CHUNK or wider; the slab then
    moves whole."""
    for chunk in range(MAX_STREAM_CHUNK, MIN_STREAM_CHUNK - 1, -FP4_OUTPUT_CHUNK):
        if width % chunk == 0:
            return chunk
    return 0


# How many tile heights the FFN body is emitted at, where it is emitted at
# more than one. A tile runs the smallest rung that covers its live rows, so
# an expert's short tail tile stops computing a full tile_m of rows nothing
# will commit. Every rung is another copy of the body in the program text --
# which is why this is a handful of heights and not one per ROWBLK -- and the
# top rung is always tile_m, so a full tile is unchanged. Overridable per
# process by MOE_FUSED_EP_V2_HEIGHT_RUNGS_OVERRIDE, read at BUILD time.
HEIGHT_RUNGS = 4
# The two-rung ladder's short rung: a multiple of this many rows, and no
# shorter than LOW_RUNG_MIN (the shortest height measured on the fp4 path).
LOW_RUNG_ALIGN = 16
LOW_RUNG_MIN = 32
# DMA priority the weight refills take, so that they stay off the in-order
# queue the token gather issues on.
WEIGHT_DMA_PRIORITY = 1
# The collective this kernel's barrier and remote copies belong to. Shared
# with any other collective kernel built with the same id.
COLLECTIVE_ID = 0
# The jax whose private ref-level bitcast the four-bit weight stream binds
# to. Recorded so the failure names the version this was built against
# rather than only the version that broke it.
_REF_BITCAST_JAX_VERSION = "0.10.2"
# The scalar-prefetch operands, in the order the kernel body unpacks them.
# The grid spec is told the total, so a table cannot be added on one side
# without the other.
# These are what the KERNEL takes, which is no longer everything the
# builders return: the two totals and the visit count are rows of the
# count table instead, and the push source is the same table as the
# commit offset, so it rides once. The builders' own signatures are
# unchanged and the values the kernel stopped taking leave the program
# with the rest of the dead code.
N_TRANSPORT_TABLES = 4  # of the seven shard_transport_tables_in_blocks has
N_PUSH_TABLES = 1  # of the three shard_push_tables_in_rows has
N_SLAB_TABLES = 2  # what shard_expert_slabs returns: (rows, base)
N_VISIT_TABLES = 1  # the visit list; its count is a row of the table below
N_COUNT_TABLES = 1  # shard_count_vector: [N_COUNTS, ep] i32
# This shard's index along the expert-parallel axis, as an i32[1] operand.
# Upstream reads it with `lax.axis_index`, which lowers to `partition-id`;
# vllm-torchtpu reaches this kernel through torch_tpu's `jax.export` bridge,
# which recompiles the serialized module and whose SPMD partitioner rejects
# that instruction ("partitionId instruction is not supported for SPMD
# partitioning"). Passing the index as data is what the PCP streaming kernels
# in this tree already do for the same reason.
N_RANK_TABLES = 1
N_PREFETCH = (
    N_TRANSPORT_TABLES
    + N_PUSH_TABLES
    + N_SLAB_TABLES
    + N_VISIT_TABLES
    + N_COUNT_TABLES
    + N_RANK_TABLES
)
# The HBM operands, in the order the kernel body unpacks them. Only these
# two are on every build: the rest -- the activation row scale, the two
# weight scale tables, the two expert bias tables -- are there where the
# weight format and the model carry them, and each absent one has to drop
# out of the MIDDLE of the tuple, leaving the operands after it in place.
N_STAGING_INPUTS = 2  # token-gather table and ungathered token buffer
N_WEIGHT_SLABS = 2  # the gate/up and down weight slabs
N_SCALE_TABLES = 2  # a weight scale table per matmul, where the format has
#                     them

# The FFN activations this kernel can fuse. "silu" is the default and the
# only one the kernel carried before the selector existed; "swigluoai" is
# the clamped GPT-OSS form and "silu_and_mul_with_clamp" from DeepSeek-V4
ACT_FNS = ("silu", "swigluoai", "silu_and_mul_with_clamp")


def _apply_act(gate, up, act_fn):
    """The FFN activation, on the POST-SCALE gate and up halves.

    Both weight forms reach here with the accumulator already multiplied
    by its scales, which the clamped forms require: their clip is defined
    on the true activation value, not on a raw accumulator.
    """
    if act_fn == "silu":
        return jax.nn.silu(gate) * up
    if act_fn == "swigluoai":
        return swigluoai(gate, up)
    if act_fn == "silu_and_mul_with_clamp":
        return silu_and_mul_with_clamp(gate, up)
    raise NotImplementedError(
        f"the fused EP MoE kernel fuses {ACT_FNS}; got {act_fn!r}"
    )


def tile_height_rungs(tile_m, rows_alloc, g_local, ep):
    """The ascending static tile heights a build emits, ending at tile_m.

    Equally spaced so that a tail tile's rounding-up waste is bounded by one
    step. A tile height must be a whole number of ROWBLK -- it is the unit
    every commit offset is in -- so a tile_m that does not divide into whole
    ROWBLK steps keeps the single full height it had.

    Only a TAIL tile is short, so the rungs pay in proportion to the share of
    tiles that are tails, while their cost -- a copy of the FFN body in the
    program text per rung -- is paid by every tile. A build gets them only
    where a routed expert is expected to fit inside one tile, which is where
    every tile is the tail: `rows_alloc` bounds the shard slab for the case
    of every routed row landing on one shard, so `ep` shards' worth of it is
    what a shard's `g_local` experts actually expect to hold.

    A two-rung ladder puts its short rung at the expected per-expert load
    (mean plus two standard deviations of a uniform routing, rounded up to
    LOW_RUNG_ALIGN rows and at least LOW_RUNG_MIN) when that is below the
    half-tile, since at decode almost every expert is a single short tile.
    """
    rungs = envs.MOE_FUSED_EP_V2_HEIGHT_RUNGS_OVERRIDE or HEIGHT_RUNGS
    step = tile_m // rungs
    if (
        rungs < 2
        or step % ROWBLK
        or step * rungs != tile_m
        or rows_alloc > ep * g_local * tile_m
    ):
        return (tile_m,)
    if rungs == 2:
        mean = rows_alloc / (ep * g_local)
        low = -(-int(math.ceil(mean + 2 * math.sqrt(mean))) // LOW_RUNG_ALIGN)
        low = max(low * LOW_RUNG_ALIGN, LOW_RUNG_MIN)
        if low < step and low % ROWBLK == 0:
            return (low, tile_m)
    return tuple(range(step, tile_m + 1, step))


def _absmax_rows(x):
    return jnp.max(jnp.abs(x), axis=-1, keepdims=True)


def wire_row_and_scale(
    acc2, mid_scale, *, w2s=None, w2b=None, wire_dtype=FP8, tile_m=None
):
    """One tile's rows as they go on the wire, and the scale that rides with
    them.

    The tile epilogue: apply the intermediate row scale, apply the
    per-channel weight scale where the format has one, add the down bias
    where the model carries one, and quantize for the wire where the wire is
    eight-bit. Every line is plain jnp on values, so it lives here rather
    than inside the Pallas body -- the down bias is the only operand
    placement in the layer with no host-side witness otherwise, and its
    add-once property is the one correctness claim the biases commit makes.

    mid_scale is None for the formats whose second matmul took bf16 rows and
    whose accumulator is therefore already the true value. w2s is the
    per-channel weight scale the four-bit path has already folded into its
    block sums and passes as None. w2b is the down bias, which lands on the
    POST-SCALE row and before the wire quantization: expert parallelism
    shards the second matmul on the expert axis rather than on its
    contraction, so a routed row's whole down projection is computed in one
    place and this add happens exactly once for it. The destination's
    per-slot router weight then weights the bias per selected expert, which
    is what the sum over selected experts wants.

    An unquantized wire carries the row as it is, against a scale mirror of
    exactly one, so the destination combine reads one transport for every
    format and multiplying by it changes no value. The mirror is 16 bytes
    per row against a row of 2 * hidden, so keeping it costs well under one
    percent of the wire.
    """
    down = acc2 if mid_scale is None else acc2 * mid_scale
    if w2s is not None:
        down = down * w2s
    if w2b is not None:
        down = down + w2b
    down_bf16 = down.astype(jnp.bfloat16)
    if wire_dtype is FP8:
        return rowquant_fp8(down_bf16)
    rows = tile_m if tile_m is not None else down_bf16.shape[0]
    return down_bf16, jnp.ones((rows, 1), jnp.float32)


def _intermediate_rows(acc1, act_scale, inter, *, w1s, act_fn, w1b, requantize=True):
    """acc1's gate and up halves through the activation, as the second
    matmul's left-hand side.

    Returns that left-hand side and the row scale the caller still owes what
    the second matmul produces. Every weight format shares this; what
    differs is what the halves owe before the activation and whether the
    result goes back through a quantization on the way out.

    act_scale is the activation row scale a quantized activation owes its
    accumulator, and is None where the rows were never quantized. w1s is the
    per-channel weight scale the eight-bit and integer paths still owe their
    halves, which the four-bit path has already folded into acc1 and passes
    as None. requantize is False for the formats whose second matmul takes
    bf16 rows directly; those return a row scale of None, because the
    accumulator they produce is already the true value.
    """

    def half(lo, hi):
        """One post-scale half of the accumulator, columns [lo, hi)."""
        scaled = acc1[:, lo:hi]
        if act_scale is not None:
            scaled = scaled * act_scale
        if w1s is not None:
            scaled = scaled * w1s[:, lo:hi]
        return scaled

    mid_chunks, amax = [], None
    for c0 in range(0, inter, QCHUNK):
        c1 = min(c0 + QCHUNK, inter)
        gate = half(c0, c1)
        up = half(inter + c0, inter + c1)
        # The gate and up biases land on the POST-SCALE halves, before the
        # activation: the clamped form's clip is defined on the true
        # activation value, so a bias added to a raw accumulator would clip
        # against the wrong scale. w1b is the [1, 2 * inter] gate|up row.
        if w1b is not None:
            gate = gate + w1b[:, c0:c1]
            up = up + w1b[:, inter + c0 : inter + c1]
        chunk = _apply_act(gate, up, act_fn).astype(jnp.bfloat16)
        mid_chunks.append(chunk)
        if requantize:
            chunk_amax = _absmax_rows(chunk)
            amax = chunk_amax if amax is None else jnp.maximum(amax, chunk_amax)
    if not requantize:
        return jnp.concatenate(mid_chunks, axis=-1), None
    mid_scale, mid_sinv, usable = row_scale(amax)
    sinv_bf16 = mid_sinv.astype(jnp.bfloat16)
    mid_q = jnp.concatenate(
        [quant_apply(chunk, sinv_bf16, usable) for chunk in mid_chunks], axis=-1
    )
    return mid_q, mid_scale


def _chunked_dot(lhs, rhs_chunk, n_chunks, kb):
    """Contract lhs against a weight handed over one contraction chunk at a
    time, summing the chunks' partial products.

    Four-bit and integer weights both reach the matrix unit through a
    widening, and a whole widened slab does not fit beside the buffered
    ones, so both contract in chunks. rhs_chunk(b) returns contraction chunk
    b already in an element type the matrix unit takes.
    """
    acc = None
    for b in range(n_chunks):
        part = lax.dot_general(
            lhs[:, b * kb : (b + 1) * kb],
            rhs_chunk(b),
            DN,
            preferred_element_type=jnp.float32,
        )
        acc = part if acc is None else acc + part
    return acc


def expert_ffn_fp8(act_q, act_scale, w1, w2, w1s, act_fn="silu", w1b=None):
    """One expert's FFN on eight-bit weights: the gate/up matmul, the
    activation, the intermediate requantization and the down matmul.

    act_q fp8 [m, k] and act_scale f32 [m, 1] are the row-quantized
    activation rows. Returns the down matmul's accumulator and the
    intermediate row scale the caller still has to apply to it.
    """
    inter = w1.shape[-1] // 2
    acc1 = lax.dot_general(act_q, w1, DN, preferred_element_type=jnp.float32)
    mid_q, mid_scale = _intermediate_rows(
        acc1, act_scale, inter, w1s=w1s, act_fn=act_fn, w1b=w1b
    )
    acc2 = lax.dot_general(mid_q, w2, DN, preferred_element_type=jnp.float32)
    return acc2, mid_scale


def expert_ffn_fp8_chunked(
    act_q, act_scale, part, w1s, *, n_w1, n_w2, act_fn="silu", w1b=None
):
    """expert_ffn_fp8 with each matmul taken in output-column chunks, for
    weights that stream through one VMEM slot a chunk at a time.

    part(which, c, contract) returns contract(rhs) for column chunk c of
    weight `which` (1 = gate/up, n_w1 chunks; 2 = down, n_w2 chunks), and is
    where the caller lands a chunk before it is read and refills it after.
    Splitting the OUTPUT columns leaves every output element one contraction
    over the whole of K, so the chunks concatenate to expert_ffn_fp8's
    accumulators and everything after them is that body's.
    """
    inter = w1s.shape[-1] // 2

    def contract_all(lhs, which, n):
        def contract(rhs):
            return lax.dot_general(lhs, rhs, DN, preferred_element_type=jnp.float32)

        parts = [part(which, c, contract) for c in range(n)]
        return parts[0] if n == 1 else jnp.concatenate(parts, axis=-1)

    acc1 = contract_all(act_q, 1, n_w1)
    mid_q, mid_scale = _intermediate_rows(
        acc1, act_scale, inter, w1s=w1s, act_fn=act_fn, w1b=w1b
    )
    acc2 = contract_all(mid_q, 2, n_w2)
    return acc2, mid_scale


def expert_ffn_blockscale(
    act_q,
    act_scale,
    w1_block,
    w2_block,
    w1s_blocks,
    w2s_blocks,
    *,
    qb=QB4,
    act_fn="silu",
    w1b=None,
):
    """One expert's FFN on block-scaled weights: the same body as
    expert_ffn_fp8 with each matmul summed over contraction blocks carrying
    their own scales, w1s_blocks [nb1, 2*inter] and w2s_blocks [nb2, hidden].

    Each contraction block carries its own scale, on blocks already widened
    to fp8: w1_block(b, n_start, n_end) and w2_block(b, n_start, n_end) return columns
    [n_start, n_end) of weight k-block b in fp8, and
    the widening is the CALLER's. It has to be, because it is a Mosaic
    bitcast on a VMEM reference, which has no host form and so cannot be
    shared with the eight-bit body the way the rest of this function is.
    Nothing below depends on what the block was stored as; every other line
    here runs on either, and a block-scaled integer-four form would reuse
    this body verbatim with a different bitcast in the reader.
    """
    n_blocks1, n_blocks2 = w1s_blocks.shape[0], w2s_blocks.shape[0]
    inter = w1s_blocks.shape[-1] // 2
    hidden = w2s_blocks.shape[-1]

    def contract(lhs, rhs_block, scales, n_blocks, n_out):
        chunks = []
        for n_start in range(0, n_out, FP4_OUTPUT_CHUNK):
            n_end = min(n_start + FP4_OUTPUT_CHUNK, n_out)
            acc = None
            for b in range(n_blocks):
                part = lax.dot_general(
                    lhs[:, b * qb : (b + 1) * qb],
                    rhs_block(b, n_start, n_end),
                    DN,
                    preferred_element_type=jnp.float32,
                )
                part = part * scales[b : (b + 1), n_start:n_end]
                acc = part if acc is None else acc + part
            assert acc is not None
            chunks.append(acc)
        return jnp.concatenate(chunks, axis=-1)

    acc1 = contract(act_q, w1_block, w1s_blocks, n_blocks1, 2 * inter)
    # The block scales are already inside acc1, so the halves this builds
    # are the true activation values and owe no further weight scale.
    mid_q, mid_scale = _intermediate_rows(
        acc1, act_scale, inter, w1s=None, act_fn=act_fn, w1b=w1b
    )
    acc2 = contract(mid_q, w2_block, w2s_blocks, n_blocks2, hidden)
    return acc2, mid_scale


def expert_ffn_bf16(act, w1, w2, act_fn="silu", w1b=None):
    """One expert's FFN on unquantized sixteen-bit weights.

    Nothing here is quantized and nothing is dequantized. The rows arrive as
    the caller produced them, the weights carry no scales, and the
    intermediate goes into the second matmul as the activation left it, so
    both accumulators are already the true values and there is no row scale
    to return: a model that did not ask for quantization gets none.

    Returns the down matmul's accumulator and None, where the quantized
    bodies return the intermediate row scale their caller still owes it.
    """
    inter = w1.shape[-1] // 2
    acc1 = lax.dot_general(act, w1, DN, preferred_element_type=jnp.float32)
    mid, _ = _intermediate_rows(
        acc1, None, inter, w1s=None, act_fn=act_fn, w1b=w1b, requantize=False
    )
    acc2 = lax.dot_general(mid, w2, DN, preferred_element_type=jnp.float32)
    return acc2, None


def expert_ffn_int8(
    act,
    w1_chunk,
    w2_chunk,
    w1s,
    *,
    n_chunks1,
    n_chunks2,
    kb=host.WIDEN_KCHUNK,
    act_fn="silu",
    w1b=None,
):
    """One expert's FFN on eight-bit INTEGER weights with per-channel scales.

    TPU v7's matrix unit has no integer input type (a generation with
    integer input could add a native int8 body as another weight form), so an
    integer weight cannot be contracted as it is stored: w1_chunk(b) and
    w2_chunk(b) return contraction chunk b already widened to bf16, the way
    the four-bit body's callers widen a scale block to fp8. Widening a whole
    slab would need a second slab beside the buffered ones, which is why
    both matmuls contract in chunks.

    Because the widening is to bf16, the rows are contracted unquantized and
    the intermediate stays bf16 too. The scales are per output channel, so
    they apply after the contraction, exactly where the eight-bit float path
    applies its own: w1s [1, 2 * inter] here, and the caller applies the
    second matmul's own per-channel scale to what this returns.

    Returns the down matmul's accumulator and None, for the same reason
    expert_ffn_bf16 does.
    """
    inter = w1s.shape[-1] // 2
    acc1 = _chunked_dot(act, w1_chunk, n_chunks1, kb)
    mid, _ = _intermediate_rows(
        acc1, None, inter, w1s=w1s, act_fn=act_fn, w1b=w1b, requantize=False
    )
    acc2 = _chunked_dot(mid, w2_chunk, n_chunks2, kb)
    return acc2, None


def _all_pairs_barrier(ep):
    """Barrier over every shard: transport peers are not only neighbours."""
    barrier_sem = pltpu.get_barrier_semaphore()
    for i in range(ep):
        pl.semaphore_signal(
            barrier_sem,
            inc=1,
            device_id=(jnp.int32(i),),
            device_id_type=pl.DeviceIdType.MESH,
        )
    pl.semaphore_wait(barrier_sem, ep)

    @functools.partial(pl.run_scoped, second=pltpu.SemaphoreType.REGULAR)
    def _(second):
        for i in range(ep):
            pl.semaphore_signal(
                second,
                inc=1,
                device_id=(jnp.int32(i),),
                device_id_type=pl.DeviceIdType.MESH,
            )
        pl.semaphore_wait(second, ep)


def _slot_copy(src, vm, sems, slot):
    """A copy of `src` into buffer slot `slot`, on that slot's semaphore."""
    return pltpu.make_async_copy(src, vm.at[slot], sems.at[slot])


def _rows_wait(sem, ref, rows):
    """Block until `rows` rows' worth of DMAs on `sem` have landed."""
    pltpu.make_async_copy(ref.at[pl.ds(0, rows)], ref.at[pl.ds(0, rows)], sem).wait()


def _and_nonempty(pred, rows):
    """`pred` and a nonzero length: a zero-length DMA must never issue."""
    return jnp.logical_and(pred, rows > 0)


def _tile_row_scales(window, row_base, tile_m):
    """One tile's activation row scales as the [tile_m, 1] column the FFN
    takes, out of the [sublanes, lanes] window its rows fall in.

    The slab holds one f32 per row in the dense lane-block layout the flat
    array already has, so row r is at sublane r / lanes, lane r % lanes.
    A tile's first row is row-block aligned but not lane-block aligned, so
    the tile straddles two sublanes: rotating the window's lanes by the
    first row's lane and selecting between each sublane and the one after
    it puts the tile's rows in order on one sublane, and the column the
    FFN wants is that sublane read the other way round.

    Every step here is a vector-unit operation on about a lane block of
    values, held beside two expert matmuls. The alternative is for the
    caller to build the column, which is a whole-slab retile in HBM.
    """
    lanes = HIDDEN_LANE_BLOCK
    resid = lax.rem(row_base, jnp.int32(lanes))
    rot = pltpu.roll(window, lanes - resid, 1)
    lane = lax.broadcasted_iota(jnp.int32, rot[:-1].shape, 1)
    rows = jnp.where(lane < lanes - resid, rot[:-1], rot[1:])
    return rows.reshape(-1)[:tile_m][:, None]


def _build_fused_ep_moe_kernel(
    *,
    g_local,
    capacity,
    hidden,
    inter,
    ep,
    weight_format=host.WeightFormat.FP8,
    rhs_qb=QB4,
    ragged_rows_alloc=None,
    act_fn="silu",
    has_w1_bias=False,
    has_w2_bias=False,
    w1s_expert_second_minor=False,
    w2s_expert_second_minor=False,
    fp8_stream_chunks=0,
):
    """Build the pallas_call and the function that invokes it.

    `w1s_expert_second_minor` / `w2s_expert_second_minor` take that
    per-contraction-block scale table as [blocks, G, N] rather than
    [G, blocks, N]; an expert's table is then a strided slice.

    `fp8_stream_chunks` (FP8 weights only, see fp8_stream_chunks_setting)
    streams each weight slab through the single slot of a distance-zero
    build in that many output-column chunks; 0 keeps the whole-slab waits.
    """
    if act_fn not in ACT_FNS:
        raise NotImplementedError(
            f"the fused EP MoE kernel fuses {ACT_FNS}; got {act_fn!r}"
        )
    # The kernel fetches lhs rows by index from the ungathered token buffer
    # [tokens, lane blocks, 128], using the token-gather table, and ships
    # results over an all-to-all carrying unweighted rows; it returns
    # (arrival rows, arrival scales f32). The element type of the staging and
    # of the wire is the weight format's, not a literal here.
    form = host.weight_form(weight_format)
    rhs_packed4 = weight_format == host.WeightFormat.FP4
    # The weight prefetch distance and the slot count it needs are chosen
    # below, once the shapes they are sized against have been checked: they
    # are a property of THIS build and not of the process, so everything
    # here reads the two locals and nothing reads a module constant.
    #
    # Everything from here to the ragged-stride check below tests a value
    # that came IN from the caller -- a model shape, a mesh width, a serving
    # config -- so each one refuses rather than asserts. An assert is the
    # right tool for this function's own arithmetic, like the slot relation
    # below, and the wrong tool for the caller's operands: `python
    # -O` and PYTHONOPTIMIZE are ordinary things to find in a container
    # image, and under them an assert lets the illegal configuration build
    # and be cached.
    if capacity % ROWBLK:
        raise ValueError(
            f"tile height {capacity} is not a whole number of {ROWBLK}-row "
            "blocks, which is the unit every transport here moves"
        )
    if rhs_packed4:
        # Tested before the modulo below rather than after it: every other
        # guard in this span was converted from an assert so that a caller's
        # operand is refused by name, and a block size of zero divided by
        # the operand first and came back as a ZeroDivisionError.
        if rhs_qb < 1:
            raise ValueError(
                f"the four-bit block size is {rhs_qb}; it is the number of "
                "contraction rows one weight scale covers and there is no "
                "block smaller than one row"
            )
        if hidden % rhs_qb or inter % rhs_qb:
            raise ValueError(
                f"the four-bit block size {rhs_qb} has to divide both "
                f"hidden={hidden} and inter={inter}; the kernel blocks BOTH "
                "matmuls at one block size"
            )
        # Packed rows per k-block must land on the u32 sublane tile.
        if rhs_qb % (host.U32_SUBLANE_TILE * PACK4):
            raise ValueError(
                f"the four-bit block size {rhs_qb} is not a whole number of "
                f"the packed-weight row tile "
                f"({host.U32_SUBLANE_TILE * PACK4} rows): {PACK4} four-bit "
                f"values pack into a 32-bit word and those words tile to "
                f"{host.U32_SUBLANE_TILE} sublanes"
            )
    # The widening chunk has to tile both contractions exactly.
    if weight_format == host.WeightFormat.INT8 and (
        hidden % host.WIDEN_KCHUNK or inter % host.WIDEN_KCHUNK
    ):
        raise ValueError(
            f"integer weights widen one {host.WIDEN_KCHUNK}-row "
            f"contraction chunk at a time, which has to divide both "
            f"hidden={hidden} and inter={inter}"
        )
    # True-length remote pushes: out_vm, contrib and recv take the per-row
    # [rows, lane blocks, 128] geometry, which row-granular offsets require.
    if (
        hidden < HIDDEN_LANE_BLOCK
        or hidden % HIDDEN_LANE_BLOCK
        or hidden > host.HIDDEN_MAX_BLOCKS * HIDDEN_LANE_BLOCK
    ):
        raise ValueError(
            f"hidden {hidden} is not between one and "
            f"{host.HIDDEN_MAX_BLOCKS} whole {HIDDEN_LANE_BLOCK}-lane "
            "blocks, which the per-row transport geometry requires"
        )
    # The intermediate axis had no floor at all, so an expert whose FFN has
    # no intermediate channels built a program and cached it: the estimate
    # for it clears the budget comfortably and every divisibility check
    # passes, because zero is a whole number of everything. The floor is one
    # lane block, the same rule and the same reason as the hidden axis
    # above -- an intermediate narrower than the vector unit's lane count is
    # not an FFN, and the diagnostic an operator eventually receives names a
    # reduction or a reshape rather than the weight that was empty.
    if inter < HIDDEN_LANE_BLOCK:
        raise ValueError(
            f"inter {inter} is narrower than one {HIDDEN_LANE_BLOCK}-lane "
            "block; an expert whose FFN has no intermediate channels to "
            "speak of is not a layer this kernel can serve"
        )
    lane_blocks = host.row_lane_blocks(hidden)
    has_scales = form.has_scales
    has_act_scale = form.quantized_activations
    # Pair steps. An expert whose rows overflow one tile by at most half a
    # tile would otherwise take a full tile plus a short one, and the short
    # one pays the whole per-tile weight cost (every fp4 block widened and
    # pushed again) for a few dozen rows. Such an expert runs ONE FFN pass of
    # up to pair_rows rows instead, and ships its result as the two logical
    # tiles it spans, so every transport offset and mirror sublane is the one
    # the two tiles would have had. Only the four-bit, ship-from-VMEM build
    # takes it, and only where an expert is expected to hold at least half a
    # tile, which is where overflowing one is common; elsewhere the extra FFN
    # body would only cost program size.
    pair_rows = capacity + capacity // 2
    pair_steps = bool(
        envs.MOE_FUSED_EP_V2_PAIR_STEPS
        and rhs_packed4
        and ragged_rows_alloc is not None
        and ragged_rows_alloc <= ep * g_local * capacity
        and 2 * ragged_rows_alloc >= ep * g_local * capacity
        and capacity % (2 * ROWBLK) == 0
        and host.TOKEN_GATHER_TILES_PER_WINDOW >= 2
    )
    stage_rows = pair_rows if pair_steps else capacity
    # The prefetch schedule this build can afford: the deepest runway whose
    # nbuf copies of one expert still leave the rest of the buffers inside
    # the budget, walked down from the ceiling one slot at a time. Every
    # operand it is sized against has been checked above, which is why the
    # choice is made here and not at the head of the function.
    slots = host.fit_weight_slots(
        g_local,
        capacity,
        hidden,
        inter,
        weight_format=weight_format,
        rhs_qb=rhs_qb,
        has_w1_bias=has_w1_bias,
        has_w2_bias=has_w2_bias,
        stage_rows=stage_rows,
    )
    if pair_steps and not slots.fits:
        # A pair step stages pair_rows rows. Where that misses the budget even
        # at distance zero, build one-tile steps, as without pair steps,
        # rather than refuse the shape.
        logger.info(
            "fused EP MoE: pair steps of %d rows need %.1fMiB of VMEM, over "
            "the %.1fMiB budget; building one-tile steps of %d rows",
            pair_rows,
            slots.vmem_bytes / 2**20,
            slots.limit / 2**20,
            capacity,
        )
        pair_steps = False
        stage_rows = capacity
        slots = host.fit_weight_slots(
            g_local,
            capacity,
            hidden,
            inter,
            weight_format=weight_format,
            rhs_qb=rhs_qb,
            has_w1_bias=has_w1_bias,
            has_w2_bias=has_w2_bias,
            stage_rows=stage_rows,
        )
    prefetch_distance = slots.distance
    nbuf = slots.nbuf
    # The relation the whole schedule rests on: a refill writes its slot
    # while the readers of `distance` earlier experts are still live, so
    # distance + 1 consecutive experts have to occupy distinct slots. This
    # function's own arithmetic, hence an assert.
    assert 0 <= prefetch_distance < nbuf, (
        f"weight prefetch distance {prefetch_distance} must satisfy "
        f"0 <= distance < nbuf={nbuf}, so that distance + 1 consecutive "
        "experts occupy distinct weight slots"
    )
    # Distance zero has no runway: one slot, and a visit starts its own
    # weights and then waits on them. Every prefetch site below is switched
    # on this rather than deleted, because the two schedules differ only in
    # WHERE the start happens -- a visit ahead, or at the visit's own head.
    prefetches = prefetch_distance > 0

    if fp8_stream_chunks and weight_format != host.WeightFormat.FP8:
        raise ValueError(
            f"fp8_stream_chunks={fp8_stream_chunks} streams eight-bit float "
            f"weights; this build's weights are {weight_format!r}"
        )
    # FP8 weights streamed through the one slot of a distance-zero build, in
    # output-column chunks (expert_ffn_fp8_chunked): a visit waits for each
    # chunk at its first read instead of for both whole slabs at its head, and
    # an expert's last tile starts the next expert's chunk as soon as it has
    # contracted its own. A build with a prefetch runway already overlaps the
    # refill with a whole visit, so it keeps its schedule.
    fp8_streams = bool(fp8_stream_chunks) and not prefetches
    # fp8_stream_chunks splits the gate/up slab; the down slab, half its bytes,
    # takes half as many chunks (at least one), so every chunk is one size.
    fp8_chunks = (fp8_stream_chunks, max(1, fp8_stream_chunks // 2))
    if fp8_streams:
        widths = (2 * inter, hidden)
        if any(
            width % n or (width // n) % HIDDEN_LANE_BLOCK
            for width, n in zip(widths, fp8_chunks)
        ):
            logger.warning(
                "fused EP MoE: %s FP8 weight-stream chunks do not split the "
                "%d-wide gate/up and %d-wide down slabs into whole %d-lane "
                "blocks; streaming each slab as one chunk",
                fp8_chunks,
                2 * inter,
                hidden,
                HIDDEN_LANE_BLOCK,
            )
            fp8_stream_chunks, fp8_chunks = 1, (1, 1)
    else:
        fp8_stream_chunks = 0
    # Whether each expert's weights are waited by the block that first reads
    # it rather than waiting at the beginning of each expert's visit: the
    # four-bit readers, and eight-bit float weights where they stream.
    streams_weights = rhs_packed4 or fp8_streams
    # Whether issue async copy the NEXT expert's weights as soon as we finish
    # reading the current expert's weights, instead of at the beginning of the
    # next expert's visit.
    #
    # The overlap is free in VMEM, because the next start writes the slot its
    # reader has just finished with: for example gate/up is dead from the
    # last gate/up block of an expert's last tile, which is overlapped with
    # a whole down matmul plus an epilogue.
    starts_next_weights = streams_weights and not prefetches
    # With one weight slot the next expert's slab can only be written where
    # this expert has finished reading it. Whole-slab DMAs make that the end
    # of the slab, so the next gate/up slab waits for this expert's whole
    # gate/up matmul and the next visit's first block waits for all of it.
    # Column chunks (stream_chunk output columns, whole numbers of the
    # reader's FP4_OUTPUT_CHUNK) let each chunk be refilled as soon as it
    # is retired, so the wire stays busy across visits; a slab's chunks are
    # all waited at its first read. Smaller chunks lose: every wait is a
    # scheduling fence in the unrolled matmul chain.
    # Only where an expert is expected to fit one tile (the bound the height
    # rungs use): a multi-tile visit re-reads the slab every tile, and the
    # per-chunk predicates then cost more than the refill overlap buys.
    w1_chunk, w2_chunk = stream_chunk(2 * inter), stream_chunk(hidden)
    chunk_of = {1: w1_chunk, 2: w2_chunk}
    # These are the four-bit readers' block hooks; streamed FP8 weights take
    # their chunks through expert_ffn_fp8_chunked instead (below).
    chunked_stream = (
        starts_next_weights
        and rhs_packed4
        and ragged_rows_alloc <= ep * g_local * capacity
        and w1_chunk > 0
        and w2_chunk > 0
    )
    n_w1_chunks = 2 * inter // w1_chunk if chunked_stream else 0
    n_w2_chunks = hidden // w2_chunk if chunked_stream else 0
    if fp8_streams:
        # Every FP8 matmul reads its slab a chunk at a time, on every tile: a
        # visit's first tile waits each chunk at its read and its last tile
        # refills it, so an expert of any tile count streams. The chunk's
        # matmul is a whole MXU pass on its own, which is why the four-bit
        # rule above (one tile per expert, or the predicates cost more than
        # they buy) does not carry over.
        n_w1_chunks, n_w2_chunks = fp8_chunks
        w1_chunk, w2_chunk = 2 * inter // n_w1_chunks, hidden // n_w2_chunks
        chunk_of = {1: w1_chunk, 2: w2_chunk}
    # Where an expert is expected to take more than one tile (the bound the
    # height rungs use), a streamed visit's middle tiles neither land nor
    # refill anything, so they get a second FFN body with whole-slab reads and
    # no chunk branches; every branch is a scheduling fence in the matmul chain.
    fp8_plain_middle = (
        fp8_streams
        and ragged_rows_alloc is not None
        and ragged_rows_alloc > ep * g_local * capacity
    )
    # Whether the weight slabs move as column-chunk copies on per-chunk sems.
    chunk_copies = chunked_stream or fp8_streams
    # A chunk-streamed visit's head waits only for its scale tables, which
    # otherwise start after the previous visit's tile loop, behind that
    # visit's down-slab chunks. A second scale slot lets them go out at the
    # head of the previous visit instead -- where VMEM has room for it.
    scale_slots = nbuf
    if (
        chunk_copies
        and has_scales
        and host.vmem_estimate_bytes(
            g_local,
            capacity,
            hidden,
            inter,
            nbuf,
            weight_format=weight_format,
            rhs_qb=rhs_qb,
            has_w1_bias=has_w1_bias,
            has_w2_bias=has_w2_bias,
            scale_slots=2,
            stage_rows=stage_rows,
        )
        <= slots.limit
    ):
        scale_slots = 2
    scales_ahead = scale_slots > nbuf
    if rhs_packed4:
        # Asked here, beside the other device reads, because the packed
        # four-bit layout is the one place a written-down device fact and a
        # queried one have to agree: the block-size check above uses the
        # constant and the buffers the accounting just sized used the
        # record.
        host.check_u32_sublane_tile()
    # The only thing standing between an over-budget model and a kernel that
    # will not fit. It must not be strippable. What it refuses is now only
    # what the descent above could not rescue: the figures it quotes are the
    # ones at distance zero, where the weight slabs are a single expert and
    # there is no runway left to give back.
    if not slots.fits:
        raise ValueError(
            f"the kernel's VMEM buffers need "
            f"{slots.vmem_bytes / 2**20:.1f}MiB, over the "
            f"{slots.limit / 2**20:.1f}MiB budget, for {g_local} local experts "
            f"of {hidden}x{inter} at capacity={capacity} with the weight "
            f"prefetch already given up (nbuf={nbuf}, one expert of weight "
            f"slabs). Nothing further is bought by shortening the runway; "
            f"the remaining levers are the tile height, the expert shape and "
            f"the number of local experts"
        )
    if fp8_streams:
        logger.info(
            "fused EP MoE: FP8 weights stream through the one weight slot in "
            "%d gate/up chunks of %d columns and %d down chunks of %d columns "
            "(%d scale slots; plain middle tiles: %s)",
            n_w1_chunks,
            w1_chunk,
            n_w2_chunks,
            w2_chunk,
            scale_slots,
            fp8_plain_middle,
        )
    if prefetch_distance < host.MAX_WEIGHT_PREFETCH_DISTANCE:
        logger.info(
            "fused EP MoE: %d local experts of %dx%d at capacity=%d fit at "
            "prefetch distance %d (%d weight slots, %.1fMiB of a %.1fMiB "
            "budget), below the ceiling of %d",
            g_local,
            hidden,
            inter,
            capacity,
            prefetch_distance,
            nbuf,
            slots.vmem_bytes / 2**20,
            slots.limit / 2**20,
            host.MAX_WEIGHT_PREFETCH_DISTANCE,
        )
    # ragged_rows_alloc must cover every tile READ as well as every commit
    # -- the shard's total rows plus tile_m, aligned to tile_m -- because a
    # tail tile reads a full window.
    if (
        ragged_rows_alloc is None
        or ragged_rows_alloc % ROWBLK
        or ragged_rows_alloc % capacity
    ):
        raise ValueError(
            f"ragged_rows_alloc {ragged_rows_alloc} must be a whole number "
            f"of both {ROWBLK}-row blocks and {capacity}-row tiles, because "
            "a tail tile reads a full window past the shard's last row"
        )
    tile_m = capacity  # the tile height IS the capacity
    tile_blocks = tile_m // ROWBLK
    # The mirror's unit is a tile, the run tables' unit is a block, and the
    # kernel converts between them with a shift.
    tile_block_shift = host.pow2_shift(tile_blocks, "tile_m // ROWBLK")
    tile_shift = host.pow2_shift(tile_m, "tile_m")
    # A tile's sublane of the scale mirrors is this many rows of mirror_lanes
    # (host.mirror_rows_per_tile): one row at up to a lane block.
    mirror_rows = host.mirror_rows_per_tile(tile_m)
    mirror_lanes = tile_m // mirror_rows
    height_rungs = tile_height_rungs(tile_m, ragged_rows_alloc, g_local, ep)
    if pair_steps:
        # A pair step's live rows are in (tile_m, pair_rows], so the pair
        # body is the top rung. The short rungs go: in a build whose experts
        # expect most of a tile, a short tile was almost only an overflow
        # tail, which the pair step now takes, and every FFN body is
        # instruction memory the hot loop pays for at every branch (with
        # rungs 64/128/192 the program is 59k bundles and each step stalls
        # ~1.8 us at its control-flow transitions; with 128/192 it is 45k).
        height_rungs = (tile_m, pair_rows)
    pair_extra = pair_rows - tile_m
    # Mirror sublanes one step stages: one per logical tile it spans.
    stage_tiles = -(-stage_rows // tile_m)
    # The contribution slab exists for one reason: to give the push an HBM
    # source. A tile is computed into `out_vm`, copied to `contrib_hbm`, then
    # read straight back out of it by the push that ships it -- two local
    # passes and, at the small buckets, about a quarter of the visit's DMA
    # enqueues, for a buffer nothing else reads. Where a build's experts are
    # expected to fit inside one tile -- the same bound the height ladder
    # above is emitted on -- the tile can be shipped from `out_vm` itself,
    # deleting the commits, the drain that gates them and the slab's traffic.
    # It costs a staging buffer that stays live until the wire has read it,
    # which is why a build whose visits carry several tiles keeps the slab:
    # there the wire is the busy resource and the round trip is what keeps
    # the tile loop off it.
    #
    # This subsumes the deferred commit drain the same bound used to select:
    # deferring a wait one visit is worth nothing once the wait is gone.
    push_from_vmem = ragged_rows_alloc <= ep * g_local * tile_m
    ls_window_rows = host.act_scale_window_rows(tile_m)
    # (first, count) of the scale sublanes a pair step's extra rows add.
    ls_pair_window = (
        ls_window_rows,
        host.act_scale_window_rows(stage_rows) - ls_window_rows,
    )
    gather_tiles = host.TOKEN_GATHER_TILES_PER_WINDOW
    gather_payload_rows = gather_tiles * tile_m
    gather_window_rows = host.token_gather_window_rows(tile_m)

    def kernel(*refs):
        it = iter(refs)
        # Block-unit transport tables, from shard_transport_tables_in_blocks.
        # Three of that builder's tables are the same array as another it
        # already ships, so each arrives once and the duplicates are derived
        # here instead of being prefetched again:
        #   push_src == contrib_off  -- a push reads its source at the offset
        #     the commit wrote it to;
        #   push_len == commit_len   -- `region_rows` IS `run_rows_aligned`
        #     reshaped, so slicing either at this shard gives one array;
        #   recv_row_off == push_dst << ROWBLK_SHIFT -- `recv_base` is a cumsum
        #     of ALIGNED run lengths, so the row offset is the block offset in
        #     rows. Asserted over eight shards and several routings by
        #     tests/kernels/fused_moe/test_fused_ep_moe_v2_tables.py; that test
        #     is what keeps this derivation honest if recv_base ever changes to
        #     track true lengths.
        (commit_start_sm, commit_len_sm, contrib_off_sm, push_dst_sm) = (
            next(it) for _ in range(N_TRANSPORT_TABLES)
        )
        # Row-unit push tables, from shard_push_tables_in_rows.
        (true_rows_sm,) = (next(it) for _ in range(N_PUSH_TABLES))
        # (rows, base) i32 [G] row-unit tables from shard_expert_slabs.
        (expert_rows_sm, expert_base_sm) = (next(it) for _ in range(N_SLAB_TABLES))
        # visit_sm[visit_i] is the real expert at compacted step visit_i.
        visit_sm = next(it)
        # The five counts, each still spread over the expert-parallel axis.
        counts_sm = next(it)
        # This shard's expert-parallel index, as data rather than
        # `lax.axis_index` -- see N_RANK_TABLES.
        rank_sm = next(it)

        def count(row):
            """Close one count's reduction on the scalar core.

            The host stopped a step early and left `ep` lanes to add. `ep`
            is a build-time constant, so this is a fixed run of scalar
            loads and adds: no loop, no dynamic bound, and nothing that
            reaches vector memory.
            """
            total = counts_sm[row, 0]
            for d in range(1, ep):
                total = total + counts_sm[row, d]
            return total

        # Consumed at the head and all through the visit loop, so it is
        # closed once here. The transport totals are closed in the drain
        # instead, where they are read, because that is the end of the
        # kernel and their arithmetic has everything before it to hide in.
        n_visit = count(host.COUNT_VISITS)
        # The full token-gather table stays in HBM. Two fixed SMEM windows
        # below stream only the rows the current expert tiles consume.
        token_gather_hbm = next(it)
        # lhs_hbm is the ungathered token buffer [tokens, lane blocks, 128].
        # The wire never ships the topk weight, so it is not an operand.
        lhs_hbm = next(it)
        # The activation row scale exists only where the rows were quantized.
        ls_hbm = next(it) if has_act_scale else None
        w1_hbm, w2_hbm = (next(it) for _ in range(2))
        # The weight scale tables exist only where the weights carry scales.
        w1s_hbm = next(it) if has_scales else None
        w2s_hbm = next(it) if has_scales else None
        # Optional per-expert bias tables, one row per local expert, in the
        # same [G, N] layout as the per-channel weight scales beside them.
        w1b_hbm = next(it) if has_w1_bias else None
        w2b_hbm = next(it) if has_w2_bias else None
        if rhs_packed4:
            # Packed-u32 weight stream: the four-bit [G, K, N] refs viewed as
            # [G, K//8, N] uint32, so the DMA moves half the bytes. This is
            # the ref-level view, and it is a PRIVATE jax method -- Pallas
            # exports pltpu.bitcast for the value-level widening below but
            # has no public equivalent for a ref. It carries no deprecation
            # entry, so if it moves it fails as a bare AttributeError from
            # inside a kernel body. Say what happened instead.
            if not hasattr(w1_hbm, "bitcast"):
                raise NotImplementedError(
                    f"the four-bit weight stream views a memory ref as "
                    f"packed 32-bit words through the private "
                    f"{type(w1_hbm).__name__}.bitcast, which the installed "
                    f"jax {jax.__version__} no longer carries; this kernel "
                    f"was built against jax {_REF_BITCAST_JAX_VERSION}. "
                    "There is no public Pallas equivalent for a ref-level "
                    "bitcast, so this needs a port rather than a rename."
                )
            w1_hbm = w1_hbm.bitcast(jnp.uint32)
            w2_hbm = w2_hbm.bitcast(jnp.uint32)
        recv_hbm = next(it)
        rscl_hbm = next(it)
        # A `push_from_vmem` build writes neither of these: they stay operands
        # for their row geometry, which the send waits count bytes against.
        contrib_hbm = next(it)
        cscl_hbm = next(it)
        # The two index windows, back to back in one ref: window `slot` is
        # rows [slot * gather_window_rows, +gather_window_rows). The row issue
        # folds the slot into its offset, so a token read is one load.
        token_gather_sm = next(it)
        token_gather_sm0 = token_gather_sm.at[pl.ds(0, gather_window_rows)]
        token_gather_sm1 = token_gather_sm.at[
            pl.ds(gather_window_rows, gather_window_rows)
        ]
        # In vmem_scratch_arrays order, which is what the scratch list is
        # built from: staging, weights, scale tables where they exist, the
        # bias tables each build asked for, the activation row scale where
        # it exists, then the wire buffer and its scale mirror.
        (lhs_vm, w1_vm, w2_vm) = (next(it) for _ in range(3))
        w1s_vm = next(it) if has_scales else None
        w2s_vm = next(it) if has_scales else None
        w1b_vm = next(it) if has_w1_bias else None
        w2b_vm = next(it) if has_w2_bias else None
        ls_vm = next(it) if has_act_scale else None
        out_vm = next(it)
        oscl_vm = next(it)  # [parities, mirror rows, tile_m / mirror rows] f32
        token_gather_sem0, token_gather_sem1 = (next(it) for _ in range(2))
        lhs_sems, w1_sems, w2_sems = (next(it) for _ in range(3))
        w1s_sems = next(it) if has_scales else None
        w2s_sems = next(it) if has_scales else None
        cp_sem = next(it)
        # One send sem per out_vm parity: with a shared sem the other parity's
        # bytes could satisfy a wait, and order is not promised. Where the
        # tile ships itself, the parity's own sem is what says the wire has
        # finished reading the staging slot, so the same split does double
        # duty -- it guards reuse as well as the final drain.
        if push_from_vmem:
            # Own-destination rows ride the remote sems: for either copy the
            # semaphore fires once the SOURCE has been read, which is exactly
            # what the reuse guard needs, and only this parity signals it.
            send_sems, recv_sem = (next(it) for _ in range(2))
            # Scale-mirror DMAs need their own sems: waits are per-buffer.
            send_scl_sems, recv_scl_sem = (next(it) for _ in range(2))
            commit_sems = commit_scl_sems = None
            mehop_sem = mehop_scl_sem = None
        else:
            commit_sems, send_sem, recv_sem = (next(it) for _ in range(3))
            (commit_scl_sems, send_scl_sem, recv_scl_sem) = (next(it) for _ in range(3))
            # Never cp_sem: its start+wait users must not consume these.
            mehop_sem = next(it)
            mehop_scl_sem = next(it)
        w1c_sems, w2c_sems = (next(it), next(it)) if chunk_copies else (None, None)

        me = rank_sm[0, 0]

        def sync(src, dst):
            """Copy `src` into `dst` and wait for it before returning."""
            copy = pltpu.make_async_copy(src, dst, cp_sem)
            copy.start()
            copy.wait()

        def w1_copy(expert, slot):
            """The gate/up weight slab of `expert`, into weight slot `slot`."""
            return _slot_copy(w1_hbm.at[expert], w1_vm, w1_sems, slot)

        def w2_copy(expert, slot):
            """The down weight slab of `expert`, into weight slot `slot`."""
            return _slot_copy(w2_hbm.at[expert], w2_vm, w2_sems, slot)

        def scale_table(hbm, expert, expert_second_minor):
            return hbm.at[:, expert] if expert_second_minor else hbm.at[expert]

        def w1_chunk_copy(expert, slot, c):
            """Gate/up column chunk `c` of `expert`, into weight slot `slot`."""
            assert w1c_sems is not None
            cols = pl.ds(c * w1_chunk, w1_chunk)
            return pltpu.make_async_copy(
                w1_hbm.at[expert, :, cols], w1_vm.at[slot, :, cols], w1c_sems.at[c]
            )

        def w2_chunk_copy(expert, slot, c):
            """Down column chunk `c` of `expert`, into weight slot `slot`."""
            assert w2c_sems is not None
            cols = pl.ds(c * w2_chunk, w2_chunk)
            return pltpu.make_async_copy(
                w2_hbm.at[expert, :, cols], w2_vm.at[slot, :, cols], w2c_sems.at[c]
            )

        def w1s_copy(expert, slot):
            assert w1s_hbm is not None
            table = scale_table(w1s_hbm, expert, w1s_expert_second_minor)
            return _slot_copy(table, w1s_vm, w1s_sems, slot)

        def w2s_copy(expert, slot):
            assert w2s_hbm is not None
            table = scale_table(w2s_hbm, expert, w2s_expert_second_minor)
            return _slot_copy(table, w2s_vm, w2s_sems, slot)

        def weight_starts(expert, slot, scale_slot=None):
            """Start every buffer slot `slot` holds for `expert`.

            In the order the body consumes them, which is also the order a
            single DMA queue will retire them -- WEIGHT_DMA_PRIORITY selects
            a queue, it does not reorder within one. The scale tables go
            first: they are half a megabyte and the first contraction block
            needs them, so they are all a streamed visit's head waits for.
            """
            if has_scales:
                scale_slot = slot if scale_slot is None else scale_slot
                w1s_copy(expert, scale_slot).start(priority=WEIGHT_DMA_PRIORITY)
                w2s_copy(expert, scale_slot).start(priority=WEIGHT_DMA_PRIORITY)
            if chunk_copies:
                for c in range(n_w1_chunks):
                    w1_chunk_copy(expert, slot, c).start(priority=WEIGHT_DMA_PRIORITY)
                for c in range(n_w2_chunks):
                    w2_chunk_copy(expert, slot, c).start(priority=WEIGHT_DMA_PRIORITY)
                return
            w1_copy(expert, slot).start(priority=WEIGHT_DMA_PRIORITY)
            w2_copy(expert, slot).start(priority=WEIGHT_DMA_PRIORITY)

        def weight_waits(expert, slot, scale_slot=None):
            """Wait for what the expert's first block needs.

            A streamed slab is not waited for here: its wait sits in the block
            that first reads it, where the wire has had longest to deliver, so
            this head waits for the scale tables alone. Every other format
            takes the slab in one matmul and keeps the whole-slab head wait.
            """
            if not streams_weights:
                w1_copy(expert, slot).wait()
                w2_copy(expert, slot).wait()
            if has_scales:
                scale_slot = slot if scale_slot is None else scale_slot
                w1s_copy(expert, scale_slot).wait()
                w2s_copy(expert, scale_slot).wait()

        def prologue():
            """Land the resident tables and start the first weight refills."""
            if has_w1_bias:
                sync(w1b_hbm, w1b_vm)
            if has_w2_bias:
                sync(w2b_hbm, w2b_vm)
            # Guarded on b < n_visit, matching the head waits. The range is
            # clamped to the visit-list length: at one local expert,
            # visit_sm[1] would be a statically out-of-bounds read before
            # the predicate could save it.
            for b in range(min(prefetch_distance, g_local)):

                @pl.when(jnp.int32(b) < n_visit)
                def _(b=b):
                    weight_starts(visit_sm[b], b)

            if starts_next_weights:
                # The first visit has nobody to start its weights for it.
                # They are local HBM reads, so they go out before the entry
                # barrier and land under it and under the first tile's row
                # gather instead of after both.
                @pl.when(n_visit > 0)
                def _():
                    weight_starts(visit_sm[0], 0, 0)

            # The first visit's index window is a local read too; only its
            # wait stays after the barrier, so this shard's barrier signal
            # is not held back by it.
            @pl.when(n_visit > 0)
            def _():
                issue_gather_window(expert_base_sm[visit_sm[0]], jnp.int32(0))

        def _start_next_gate_up(visit_i, slot, last_tile):
            """`() -> ()`: start the NEXT expert's gate/up slab, called from
            the reader of the block that retires this expert's.

            The reader is where the start belongs for the same reason the
            wait is: it is the only place that knows which block is being
            read. A later tile of this expert would still be reading the
            slab, so only the last tile starts the next one.
            """

            def start():
                @pl.when(jnp.logical_and(last_tile, visit_i + 1 < n_visit))
                def _():
                    w1_copy(visit_sm[visit_i + 1], slot).start(
                        priority=WEIGHT_DMA_PRIORITY
                    )

            return start

        def _chunk_hooks(expert, visit_i, slot, first_tile, last_tile):
            """`(before, after)`, each `(which, block, n_start) -> ()`, for a
            chunk-streamed visit: `before` lands every chunk of a slab at the
            slab's first block on the expert's first tile; `after` refills a
            chunk with the next visit's after its last block on the expert's
            last tile."""
            copies = {1: w1_chunk_copy, 2: w2_chunk_copy}
            last_block = {1: hidden // rhs_qb - 1, 2: inter // rhs_qb - 1}
            n_chunks = {1: n_w1_chunks, 2: n_w2_chunks}

            def before(which, block, n_start):
                # Every chunk of a slab is waited at the slab's first read. A
                # wait is a scheduling fence in the unrolled matmul chain, and
                # the refills (started a whole matmul earlier) have landed by
                # then, so one fence per slab is cheaper than one per chunk.
                if block or n_start:
                    return

                @pl.when(first_tile)
                def _():
                    for c in range(n_chunks[which]):
                        copies[which](expert, slot, c).wait()

            def after(which, block, n_start):
                ends_chunk = (n_start + FP4_OUTPUT_CHUNK) % chunk_of[which] == 0
                if block != last_block[which] or not ends_chunk:
                    return
                c = n_start // chunk_of[which]

                @pl.when(jnp.logical_and(last_tile, visit_i + 1 < n_visit))
                def _():
                    copies[which](visit_sm[visit_i + 1], slot, c).start(
                        priority=WEIGHT_DMA_PRIORITY
                    )

            return before, after

        def _fp8_chunk_parts(expert, visit_i, slot, first_tile, last_tile):
            """`part(which, c, contract)` for expert_ffn_fp8_chunked on a
            streamed FP8 visit.

            Lands chunk `c` of slab `which` (1 gate/up, 2 down) on the
            expert's first tile, before its first read; contracts it; and on
            the expert's last tile starts the next visit's chunk `c` into the
            columns just contracted, which nothing reads again. The start
            follows the contraction in program order, so the refill cannot
            overwrite columns the matmul has yet to read. A later tile of the
            same expert reads a chunk that is already whole, which is why both
            are predicated rather than issued per tile.
            """
            copies = {1: w1_chunk_copy, 2: w2_chunk_copy}
            slabs = {1: w1_vm, 2: w2_vm}

            def part(which, c, contract):
                copy = copies[which]

                @pl.when(first_tile)
                def _():
                    copy(expert, slot, c).wait()

                cols = pl.ds(c * chunk_of[which], chunk_of[which])
                out = contract(slabs[which][slot, :, cols])

                @pl.when(jnp.logical_and(last_tile, visit_i + 1 < n_visit))
                def _():
                    copy(visit_sm[visit_i + 1], slot, c).start(
                        priority=WEIGHT_DMA_PRIORITY
                    )

                return out

            return part

        def _slab_waiter(expert, slot, first_tile):
            """`(copy, block) -> ()`: land the slab that block `block` opens,
            on the expert's first tile.

            A streamed visit owes each slab exactly one wait, and block 0 --
            the first block of its matmul group -- is both where the wire has
            had the longest to deliver it and the only place in the group
            where no accumulation is in flight. Only the first tile owes
            anything: a later tile of the same expert reads a slab that is
            already whole, which is why the wait is predicated rather than
            issued per tile.
            """

            def wait(copy, block):
                if block:
                    return

                @pl.when(first_tile)
                def _():
                    copy(expert, slot).wait()

            return wait

        def _fp4_block_readers(
            slot, wait_slab=None, slab_retired=None, chunk_hooks=None
        ):
            """(w1_block, w2_block) fp4 block readers at weight slot `slot`.

            The one genuinely fp4 place in the kernel: everything around it
            is four-bit generic, and these two lines are where the packed
            words are read as fp4 (e2m1) rather than as some other four-bit
            element type.

            `wait_slab` is where a streamed slab is landed and
            `slab_retired` fires at the last read of the gate/up one: the
            reader is the one place that knows which block is about to be
            contracted, so it is the one place either can sit without
            costing a block of runway.
            """
            # Each widens one k-block: u32 [qb/8, N] -> fp4 [qb, N] -> fp8.
            packed_rows = rhs_qb // PACK4

            def w1_block(b, n_start, n_end):
                # N.B. b is the contraction-block index.
                if chunk_hooks is not None:
                    chunk_hooks[0](1, b, n_start)
                if wait_slab is not None and n_start == 0:
                    wait_slab(w1_copy, b)
                block = pltpu.bitcast(
                    w1_vm[
                        slot,
                        pl.ds(b * packed_rows, packed_rows),
                        pl.ds(n_start, n_end - n_start),
                    ],
                    FP4,
                ).astype(FP8)
                # slab_retired starts the next expert's gate/up DMA into the
                # same VMEM slot. That is only safe after the last read of
                # the current slab.
                if (
                    slab_retired is not None
                    and b == hidden // rhs_qb - 1
                    and n_end == 2 * inter
                ):
                    slab_retired()
                if chunk_hooks is not None:
                    chunk_hooks[1](1, b, n_start)
                return block

            def w2_block(b, n_start, n_end):
                if chunk_hooks is not None:
                    chunk_hooks[0](2, b, n_start)
                if wait_slab is not None and n_start == 0:
                    wait_slab(w2_copy, b)
                block = pltpu.bitcast(
                    w2_vm[
                        slot,
                        pl.ds(b * packed_rows, packed_rows),
                        pl.ds(n_start, n_end - n_start),
                    ],
                    FP4,
                ).astype(FP8)
                if chunk_hooks is not None:
                    chunk_hooks[1](2, b, n_start)
                return block

            return w1_block, w2_block

        def _int8_chunk_readers(slot):
            """(w1_chunk, w2_chunk) integer chunk readers at slot `slot`.

            Each widens one contraction chunk to bf16, which is what the
            matrix unit takes: TPU v7 has no integer input
            type, so the widening is not an optimization but the only way
            an integer weight reaches a matmul at all.
            """

            def w1_chunk(b):
                return w1_vm[
                    slot, pl.ds(b * host.WIDEN_KCHUNK, host.WIDEN_KCHUNK), :
                ].astype(host.BF16)

            def w2_chunk(b):
                return w2_vm[
                    slot, pl.ds(b * host.WIDEN_KCHUNK, host.WIDEN_KCHUNK), :
                ].astype(host.BF16)

            return w1_chunk, w2_chunk

        # ---- ragged tile machinery ----
        # One-tile lookahead, double-buffered on the global tile parity:
        # a tile's stream rides lhs_sems[parity], waited once at its head.
        def gather_dma_coords(logical_base):
            """Aligned HBM base and in-window offset for a slab row."""
            alignment = jnp.int32(host.TOKEN_GATHER_DMA_ALIGNMENT)
            shift = lax.rem(logical_base, alignment)
            dma_base = pl.multiple_of(
                logical_base - shift, host.TOKEN_GATHER_DMA_ALIGNMENT
            )
            return dma_base, shift

        def issue_gather_window(logical_base, slot):
            """Start one fixed token-index window in SMEM slot ``slot``."""
            dma_base, _ = gather_dma_coords(logical_base)

            @pl.when(slot == 0)
            def _():
                pltpu.make_async_copy(
                    token_gather_hbm.at[pl.ds(dma_base, gather_window_rows)],
                    token_gather_sm0,
                    token_gather_sem0,
                ).start(priority=0)

            @pl.when(slot == 1)
            def _():
                pltpu.make_async_copy(
                    token_gather_hbm.at[pl.ds(dma_base, gather_window_rows)],
                    token_gather_sm1,
                    token_gather_sem1,
                ).start(priority=0)

        def wait_gather_window(logical_base, slot):
            """Wait for the fixed token-index window in ``slot``."""
            dma_base, _ = gather_dma_coords(logical_base)

            @pl.when(slot == 0)
            def _():
                pltpu.make_async_copy(
                    token_gather_hbm.at[pl.ds(dma_base, gather_window_rows)],
                    token_gather_sm0,
                    token_gather_sem0,
                ).wait()

            @pl.when(slot == 1)
            def _():
                pltpu.make_async_copy(
                    token_gather_hbm.at[pl.ds(dma_base, gather_window_rows)],
                    token_gather_sm1,
                    token_gather_sem1,
                ).wait()

        def lhs_issue_rows(rows, slot, gather_slot, gather_offset, row_base):
            """Issue rows `rows` (a static range) of one activation tile.

            Unrolled and branch-free, so its scalar chain pipelines instead of
            running a loop, at one SMEM load and the address arithmetic per
            row. Every one of a tile's tile_m rows is fetched, so the tile's
            wait counts tile_m rows whatever its height. A row past the live
            ones reads the window's next entry: the next expert's token, or
            the clipped padding every plan builder fills the table with, so
            it is always a valid row, and nothing reads what it fetches. The
            window covers a whole tile past any in-window offset, so the
            reads stay inside it.
            """
            base = gather_slot * gather_window_rows + gather_offset
            for j in rows:
                token = token_gather_sm[base + j]
                pltpu.make_async_copy(
                    lhs_hbm.at[token], lhs_vm.at[slot, j], lhs_sems.at[slot]
                ).start()
            if has_act_scale and (0 in rows or tile_m in rows):
                # ls rides along on the same sem. The slab is the dense
                # lane-block view of one f32 per row, so a tile's window is
                # the sublanes its rows fall in, not a row range. A pair
                # step's extra rows reach the sublanes after that window.
                assert ls_hbm is not None and ls_vm is not None
                lo, n = (0, ls_window_rows) if 0 in rows else ls_pair_window
                pltpu.make_async_copy(
                    ls_hbm.at[pl.ds(row_base // HIDDEN_LANE_BLOCK + lo, n)],
                    ls_vm.at[slot, pl.ds(lo, n)],
                    lhs_sems.at[slot],
                ).start()

        def lhs_ready_tile(slot, pair=None):
            """Wait the token rows and the scale window of one tile, and on a
            pair step (`pair` true) the extra rows and sublanes too."""

            # Sems count bytes, so the split wait is exact under any landing
            # order. lhs_issue_rows always fetches all tile_m rows.
            def wait(rows, sublanes):
                pltpu.make_async_copy(
                    lhs_vm.at[slot, rows], lhs_vm.at[slot, rows], lhs_sems.at[slot]
                ).wait()
                if has_act_scale:
                    assert ls_vm is not None
                    pltpu.make_async_copy(
                        ls_vm.at[slot, sublanes],
                        ls_vm.at[slot, sublanes],
                        lhs_sems.at[slot],
                    ).wait()

            wait(pl.ds(0, tile_m), pl.ds(0, ls_window_rows))
            if pair is not None:

                @pl.when(pair)
                def _():
                    wait(pl.ds(tile_m, pair_extra), pl.ds(*ls_pair_window))

        def _mirror_base(e):
            """Sublane expert e's tiles start at in the contribution mirror.

            The tile its slab rows start in, plus two sublanes of slack per
            expert. `host.contrib_mirror_rows` sizes the mirror for that
            slack, and two is enough because ceil(rows / tile_m) is at most
            (rows >> shift) + 1 while the next expert's base is at least
            that much further on.
            """
            return jnp.right_shift(expert_base_sm[e], tile_shift) + 2 * e

        def _mirror_at(ref, sub, n):
            """`n` tiles' sublanes of a scale mirror from tile `sub`, as rows."""
            if mirror_rows == 1:
                return ref.at[pl.ds(sub, n)]
            return ref.at[pl.ds(sub * mirror_rows, n * mirror_rows)]

        def _mirror_count(sublanes):
            """A sublane count of a scale mirror in its rows."""
            return sublanes if mirror_rows == 1 else sublanes * mirror_rows

        def _run_tiles(e, d, region_blocks):
            """A run's mirror sublanes: (source, destination, count).

            The destination follows the same rule on the run's ARRIVAL rows,
            and the run order there is the global expert order, so the same
            two sublanes of slack keep two runs off one sublane. Nonempty
            runs only -- the callers predicate on the length.
            """
            start = commit_start_sm[e, d]
            lo = jnp.right_shift(start, tile_block_shift)
            hi = jnp.right_shift(start + region_blocks - 1, tile_block_shift)
            dst = jnp.right_shift(push_dst_sm[e, d], tile_block_shift) + 2 * (
                me * g_local + e
            )
            return _mirror_base(e) + lo, dst, hi - lo + 1

        def wait_commits(parity, live_blocks):
            """Wait one tile's commits on `parity`: data rows, then scales."""
            assert commit_sems is not None and commit_scl_sems is not None
            _rows_wait(commit_sems.at[parity], contrib_hbm, live_blocks * ROWBLK)
            # One tile committed one mirror sublane, whatever its row count.
            _rows_wait(commit_scl_sems.at[parity], cscl_hbm, mirror_rows)

        def wait_shipped(parity, rows, subs):
            """Wait until the wire has read `parity`'s staging slot.

            `rows` and `subs` are what the tile that last held this parity
            shipped out of it -- rows of payload and mirror sublanes -- and
            nothing else signals these two semaphores, so the counts are
            exact. `contrib_hbm` and `cscl_hbm` are here only for their row
            geometry: a semaphore counts bytes, and those two carry the same
            bytes per row as the buffers actually shipped.
            """

            @pl.when(rows > 0)
            def _():
                _rows_wait(send_sems.at[parity], contrib_hbm, rows)

            @pl.when(subs > 0)
            def _():
                _rows_wait(send_scl_sems.at[parity], cscl_hbm, _mirror_count(subs))

        def is_pair(rows):
            """Whether an expert of `rows` routed rows runs as one pair step."""
            if not pair_steps:
                return jnp.bool_(False)
            return jnp.logical_and(rows > tile_m, rows <= pair_rows)

        def n_groups_of(e):
            """Index-window groups expert ``e``'s routed rows span."""
            tiles = -(-expert_rows_sm[e] // tile_m)
            return -(-tiles // gather_tiles)

        def issue_rows_ahead(e, visit_j, wslot):
            """After expert ``e`` (visit ``visit_j``) has its first tile's rows
            in flight: start the window its rows no longer need -- its second
            group's, or, for a single-group expert, the next visit's first.

            Either way it lands in the other scalar slot, which the previous
            expert's last group held and whose rows have all been issued.
            """
            other = jnp.int32(1) - wslot

            @pl.when(expert_rows_sm[e] > gather_payload_rows)
            def _():
                issue_gather_window(expert_base_sm[e] + gather_payload_rows, other)

            @pl.when(jnp.logical_and(n_groups_of(e) == 1, visit_j + 1 < n_visit))
            def _():
                issue_gather_window(expert_base_sm[visit_sm[visit_j + 1]], other)

        def prime_expert(e):
            """Prime the first visited expert ``e``'s first activation tile.

            Its group-zero index window goes in scalar slot 0 and its rows in
            lhs slot 0. Index windows alternate slots across the whole visit
            list, so every later expert's first window and first tile are
            issued under the previous expert's compute instead; this is the
            one arrival with nothing in front of it.
            """
            slab_base = expert_base_sm[e]
            wslot = jnp.int32(0)
            # The prologue issued this window before the entry barrier.
            wait_gather_window(slab_base, wslot)
            _, shift = gather_dma_coords(slab_base)
            lhs_issue_rows(range(tile_m), jnp.int32(0), wslot, shift, slab_base)
            if pair_steps:

                @pl.when(is_pair(expert_rows_sm[e]))
                def _():
                    lhs_issue_rows(
                        range(tile_m, pair_rows), jnp.int32(0), wslot, shift, slab_base
                    )

            # Keep group one (or the next visit's window) in flight while tile
            # zero computes. Later group boundaries refill the just-retired
            # alternate slot in the same way, so at most two fixed windows are
            # ever resident.
            issue_rows_ahead(e, jnp.int32(0), wslot)

        def expert_tiles(e, visit_i, carry):
            """One expert step: a fori_loop over its [tile_m, H] tiles."""
            # carry = (tile_count, <per-parity outstanding counts>, wslot):
            # the global tile counter, what each out_vm parity still owes --
            # committed blocks, or shipped rows and mirror sublanes where the
            # tile ships itself -- and, ALWAYS LAST, the scalar-memory slot
            # this expert's first index window is in.
            # The weight slot indexes a contiguous counter so DISTANCE + 1 of
            # them occupy distinct slots; the DMA base stays the real expert.
            slot = lax.rem(visit_i, jnp.int32(nbuf))
            scale_slot = lax.rem(visit_i, jnp.int32(scale_slots))
            if not prefetches and not starts_next_weights:
                # No runway: nobody started this visit's weights, so it
                # starts them itself and waits on the two lines below.
                # Refilling the one slot cannot race the previous visit's
                # reads of it, because those reads feed accumulators whose
                # results are stored into out_vm inside the tile loop -- so
                # they have all retired by the loop's back edge, which is
                # before this.
                weight_starts(e, slot)
            # Every later visit had its weights started by the one before;
            # the first visit's were started by the prologue.
            weight_waits(e, slot, scale_slot)
            if scales_ahead:
                # The other scale slot was last read by the previous visit.
                @pl.when(visit_i + 1 < n_visit)
                def _():
                    nxt = visit_sm[visit_i + 1]
                    next_scale_slot = jnp.int32(1) - scale_slot
                    w1s_copy(nxt, next_scale_slot).start(priority=WEIGHT_DMA_PRIORITY)
                    w2s_copy(nxt, next_scale_slot).start(priority=WEIGHT_DMA_PRIORITY)

            # Refill the slot for the expert DISTANCE ahead: the previous
            # expert last read it, and DISTANCE < nbuf keeps it off both live
            # readers, so no wait is needed.
            if prefetches:

                @pl.when(visit_i + prefetch_distance < n_visit)
                def _():
                    refill_slot = lax.rem(visit_i + prefetch_distance, jnp.int32(nbuf))
                    ahead = visit_sm[visit_i + prefetch_distance]
                    # Weight refills take their own DMA priority to stay off
                    # the in-order token-gather queue.
                    weight_starts(ahead, refill_slot)

            rows = expert_rows_sm[e]
            slab_base = expert_base_sm[e]
            n_tiles = -(-rows // tile_m)
            # A pair expert's two logical tiles are one compute step.
            pair = is_pair(rows)
            n_steps = jnp.where(pair, 1, n_tiles)
            wslot = carry[-1]
            # Index windows alternate slots across the WHOLE visit list, so
            # the slot after this expert's last group is the one its
            # second-to-last group retired -- free from this expert's last
            # tile on, whatever its group count.
            n_groups = -(-n_tiles // gather_tiles)
            next_wslot = lax.rem(wslot + n_groups, jnp.int32(2))

            def commit_tile(parity, t, tile_block_base, live_blocks):
                """Commit the tile's intersection with each (expert, dest) run."""
                assert commit_sems is not None and commit_scl_sems is not None
                # The runs tile the expert slab contiguously, so the
                # per-dest lengths sum to exactly live_blocks. Rows go per
                # run; the scales go once, below, because a tile's are one
                # sublane wherever its rows went.
                for d in range(ep):
                    run_start = commit_start_sm[e, d]
                    run_len = commit_len_sm[e, d]
                    lo = jnp.maximum(run_start, tile_block_base)
                    hi = jnp.minimum(run_start + run_len, tile_block_base + live_blocks)
                    overlap = jnp.maximum(hi - lo, 0)
                    # An empty intersection leaves lo unclamped, so the
                    # offsets below can point out of range; the copies are
                    # predicated out rather than issued at zero length. The
                    # commit waits count bytes, and a skipped copy
                    # contributes zero bytes either way.
                    lo = jnp.minimum(lo, hi)
                    src_block = lo - tile_block_base
                    dst_block = contrib_off_sm[e, d] + (lo - run_start)

                    @pl.when(overlap > 0)
                    def _(
                        src_block=src_block,
                        dst_block=dst_block,
                        overlap=overlap,
                        parity=parity,
                    ):
                        pltpu.make_async_copy(
                            out_vm.at[
                                parity, pl.ds(src_block * ROWBLK, overlap * ROWBLK)
                            ],
                            contrib_hbm.at[pl.ds(dst_block * ROWBLK, overlap * ROWBLK)],
                            commit_sems.at[parity],
                        ).start()

                # The tile's scales are one sublane wherever its rows
                # went, so they commit once, outside the per-dest loop.
                pltpu.make_async_copy(
                    oscl_vm.at[parity],
                    _mirror_at(cscl_hbm, _mirror_base(e) + t, 1),
                    commit_scl_sems.at[parity],
                ).start()

            def ship_tile(parity, t, tile_block_base, live_blocks):
                """Ship the tile straight out of `out_vm`, no slab in between.

                Returns what this tile put on the wire -- payload rows and
                mirror sublanes -- because that is what the next tile on this
                parity has to wait for before it may overwrite the slot.

                Every offset here is the one the two-hop path would have
                used: a commit wrote the tile's intersection with run (e, d)
                at `contrib_off + (lo - run_start)` and the push read the
                run's true rows back from `contrib_off`, so the tile's own
                share of that run starts `lo - run_start` blocks into it.
                """
                rows_out = jnp.int32(0)
                subs_out = jnp.int32(0)
                # (logical tile, dest, is_me, overlap, mirror sublane) of every
                # scale send, issued after the row sends below.
                scale_sends = []
                for d in range(ep):
                    run_start = commit_start_sm[e, d]
                    run_len = commit_len_sm[e, d]
                    lo = jnp.maximum(run_start, tile_block_base)
                    hi = jnp.minimum(run_start + run_len, tile_block_base + live_blocks)
                    overlap = jnp.maximum(hi - lo, 0)
                    # An empty intersection leaves lo unclamped, so the
                    # offsets below can point out of range; every copy is
                    # predicated out rather than issued at zero length.
                    lo = jnp.minimum(lo, hi)
                    src_row = (lo - tile_block_base) * ROWBLK
                    into_run = (lo - run_start) * ROWBLK
                    dst_row = push_dst_sm[e, d] * ROWBLK + into_run
                    # The run's true rows are its leading rows, so this tile
                    # carries whatever is left of them inside its overlap.
                    true_here = jnp.clip(
                        true_rows_sm[e, d] - into_run, 0, overlap * ROWBLK
                    )
                    is_me = jnp.int32(d) == me

                    @pl.when(_and_nonempty(jnp.logical_not(is_me), true_here))
                    def _(
                        src_row=src_row,
                        dst_row=dst_row,
                        true_here=true_here,
                        parity=parity,
                        d=d,
                    ):
                        pltpu.make_async_remote_copy(
                            src_ref=out_vm.at[parity, pl.ds(src_row, true_here)],
                            dst_ref=recv_hbm.at[pl.ds(dst_row, true_here)],
                            send_sem=send_sems.at[parity],
                            recv_sem=recv_sem,
                            device_id=(jnp.int32(d),),
                            device_id_type=pl.DeviceIdType.MESH,
                        ).start()

                    # The own-destination run needs no fabric, and it moves
                    # the ALIGNED region the two-hop path moved: its trailing
                    # padding rows are never read, but leaving them out would
                    # change bytes the arrival buffer already holds.
                    @pl.when(_and_nonempty(is_me, overlap))
                    def _(
                        src_row=src_row, dst_row=dst_row, overlap=overlap, parity=parity
                    ):
                        pltpu.make_async_copy(
                            out_vm.at[parity, pl.ds(src_row, overlap * ROWBLK)],
                            recv_hbm.at[pl.ds(dst_row, overlap * ROWBLK)],
                            send_sems.at[parity],
                        ).start()

                    rows_out = rows_out + jnp.where(is_me, overlap * ROWBLK, true_here)

                    # The scales go one mirror sublane per LOGICAL tile the
                    # run meets, whatever the step: a pair step stages its two
                    # tiles' scales as two sublanes and sends each where the
                    # two-tile schedule would have.
                    for k in range(stage_tiles):
                        k_base = tile_block_base + k * tile_blocks
                        k_end = jnp.minimum(
                            k_base + tile_blocks, tile_block_base + live_blocks
                        )
                        k_overlap = jnp.maximum(
                            jnp.minimum(run_start + run_len, k_end)
                            - jnp.maximum(run_start, k_base),
                            0,
                        )
                        # One sublane per tile a run spans, at the destination
                        # base that run's own arrival rows give it.
                        dst_sub = (
                            jnp.right_shift(push_dst_sm[e, d], tile_block_shift)
                            + 2 * (me * g_local + e)
                            + t
                            + k
                            - jnp.right_shift(run_start, tile_block_shift)
                        )
                        subs_out = subs_out + jnp.where(k_overlap > 0, 1, 0)
                        scale_sends.append((k, d, is_me, k_overlap, dst_sub))

                def send_scales(k, d, is_me, k_overlap, dst_sub):
                    # Logical tile k's sublane: its mirror_rows rows of oscl_vm.
                    src = oscl_vm.at[parity, pl.ds(k * mirror_rows, mirror_rows)]

                    @pl.when(_and_nonempty(jnp.logical_not(is_me), k_overlap))
                    def _():
                        pltpu.make_async_remote_copy(
                            src_ref=src,
                            dst_ref=_mirror_at(rscl_hbm, dst_sub, 1),
                            send_sem=send_scl_sems.at[parity],
                            recv_sem=recv_scl_sem,
                            device_id=(jnp.int32(d),),
                            device_id_type=pl.DeviceIdType.MESH,
                        ).start()

                    @pl.when(_and_nonempty(is_me, k_overlap))
                    def _():
                        pltpu.make_async_copy(
                            src,
                            _mirror_at(rscl_hbm, dst_sub, 1),
                            send_scl_sems.at[parity],
                        ).start()

                for args in scale_sends:
                    if args[0] == 0:
                        send_scales(*args)
                if stage_tiles > 1:
                    # Only a pair step has rows past its first logical tile,
                    # so the later tiles' sends sit behind one branch instead
                    # of costing every step a predicate per destination.
                    @pl.when(pair)
                    def _():
                        for args in scale_sends:
                            if args[0] > 0:
                                send_scales(*args)

                return rows_out, subs_out

            def tile_body(t, carried):
                """Compute step t, stage it for the wire and ship it.

                A step is logical tile t, or on a pair expert (one step) its
                logical tiles 0 and 1 at once.
                """
                tile_count = carried[0]
                row_base = slab_base + t * tile_m
                live_rows = jnp.minimum(
                    rows - t * tile_m, jnp.where(pair, pair_rows, tile_m)
                )
                live_blocks = live_rows // ROWBLK
                tile_block_base = t * tile_blocks  # expert-local block base
                parity = lax.rem(tile_count, jnp.int32(OUT_PARITIES))

                def guard_out_parity():
                    """out_vm[parity] reuse guard: wait until the tile that
                    last staged this parity (two tiles back) has been read.

                    Called just before this tile's store rather than at its
                    head: nothing writes out_vm[parity] or oscl_vm[parity]
                    earlier, so the wire also gets this tile's matmuls as
                    runway. Predicated on the outstanding count rather than
                    on the tile count, because the drain zeroes them.
                    """
                    if push_from_vmem:
                        wait_shipped(
                            parity,
                            jnp.where(parity == 0, carried[1], carried[2]),
                            jnp.where(parity == 0, carried[3], carried[4]),
                        )
                    else:
                        pending = jnp.where(parity == 0, carried[1], carried[2])

                        @pl.when(pending > 0)
                        def _():
                            wait_commits(parity, pending)

                # Issue tile t+1's rows into the other slot, then wait this
                # tile's. The row issue goes first because the wait is a DMA
                # wait: it pins the issue at the tile head, so the next tile
                # gets this whole tile as runway; placed after it, the
                # scheduler sinks the issue to the next DMA wait inside the
                # FFN, which can leave the next tile only the down matmul.
                other_parity = jnp.int32(1) - parity
                has_same = t + 1 < n_steps
                has_visit = jnp.logical_and(t + 1 == n_steps, visit_i + 1 < n_visit)
                # Clamped: read unconditionally, and visit_i + 1 can be
                # g_local on the last visit.
                nxt = visit_sm[jnp.minimum(visit_i + 1, g_local - 1)]
                nbase = expert_base_sm[nxt]
                next_t = t + 1
                next_group = next_t // gather_tiles
                next_within = lax.rem(next_t, jnp.int32(gather_tiles))
                next_group_slot = lax.rem(wslot + next_group, jnp.int32(2))
                next_group_base = slab_base + next_group * gather_payload_rows

                # The next group's window was issued when the previous
                # group became current. Wait only at the boundary, then
                # reuse the retired slot for the following group -- or,
                # once the last group is current, for the next visit's
                # first. The retired slot is the one this tile's rows came
                # from, and they were all issued during the tile before.
                @pl.when(jnp.logical_and(has_same, next_within == 0))
                def _():
                    wait_gather_window(next_group_base, next_group_slot)
                    following = next_group + 1
                    has_following = following * gather_tiles < n_tiles

                    @pl.when(has_following)
                    def _():
                        issue_gather_window(
                            slab_base + following * gather_payload_rows,
                            jnp.int32(1) - next_group_slot,
                        )

                    @pl.when(
                        jnp.logical_and(
                            jnp.logical_not(has_following), visit_i + 1 < n_visit
                        )
                    )
                    def _():
                        issue_gather_window(nbase, jnp.int32(1) - next_group_slot)

                # The next visit's index window went out when this expert's
                # last group became current, so the next visit's first tile
                # is issued under this tile's compute, rather than at the
                # visit boundary with nothing to hide it behind. The window
                # issue_rows_ahead refills is the other scalar slot, not the
                # one that first tile is issued from.
                @pl.when(has_visit)
                def _():
                    wait_gather_window(nbase, next_wslot)
                    issue_rows_ahead(nxt, visit_i + 1, next_wslot)

                # What the row issue below fetches, as scalars, so that it
                # has no branch: the next tile of this expert, else the
                # next visit's first tile, else (the very last tile) this
                # tile's own rows again, from a window that is certainly
                # written, into a slot only the final drain reads.
                cur_group = t // gather_tiles
                cur_within = lax.rem(t, jnp.int32(gather_tiles))
                cur_slot = lax.rem(wslot + cur_group, jnp.int32(2))
                _, cur_shift = gather_dma_coords(
                    slab_base + cur_group * gather_payload_rows
                )
                _, next_shift = gather_dma_coords(next_group_base)
                _, nshift = gather_dma_coords(nbase)
                iss_slot = jnp.where(
                    has_same,
                    next_group_slot,
                    jnp.where(has_visit, next_wslot, cur_slot),
                )
                iss_offset = jnp.where(
                    has_same,
                    next_shift + next_within * tile_m,
                    jnp.where(has_visit, nshift, cur_shift + cur_within * tile_m),
                )
                iss_base = jnp.where(
                    has_same,
                    slab_base + next_t * tile_m,
                    jnp.where(has_visit, nbase, row_base),
                )
                lhs_issue_rows(
                    range(tile_m), other_parity, iss_slot, iss_offset, iss_base
                )
                if pair_steps:
                    # Only a next visit can be a pair: a pair expert is
                    # one step, so its own next step never exists.
                    @pl.when(jnp.logical_and(has_visit, is_pair(expert_rows_sm[nxt])))
                    def _():
                        lhs_issue_rows(
                            range(tile_m, pair_rows),
                            other_parity,
                            iss_slot,
                            iss_offset,
                            iss_base,
                        )

                lhs_ready_tile(parity, pair if pair_steps else None)

                def compute_tile(height, streamed=True):
                    """Run the FFN on the tile's leading `height` rows.

                    Rows past the tile's live rows are never committed, so a
                    height above them is pure waste; `height` is the smallest
                    rung that still covers them. `streamed` False is a
                    streamed FP8 visit's middle tile, which neither lands nor
                    refills a chunk and so reads its slabs whole.
                    """
                    full = height == stage_rows
                    act_rows = (
                        lhs_vm[parity] if full else lhs_vm[parity, pl.ds(0, height)]
                    ).reshape(height, hidden)
                    act_scales = (
                        _tile_row_scales(cast(jax.Ref, ls_vm)[parity], row_base, height)
                        if has_act_scale
                        else None
                    )
                    w1b_row = (
                        cast(jax.Ref, w1b_vm)[pl.ds(e, 1), :] if has_w1_bias else None
                    )
                    if rhs_packed4:
                        # The block scales apply inside
                        # expert_ffn_blockscale, so the epilogues below must
                        # not apply w2s again.
                        assert w1s_vm is not None and w2s_vm is not None
                        w1s_blocks = w1s_vm[scale_slot]  # [nb1, 2*inter] f32
                        w2s_blocks = w2s_vm[scale_slot]  # [nb2, hidden] f32
                        first_tile, last_tile = t == 0, t == n_steps - 1
                        w1_block, w2_block = _fp4_block_readers(
                            slot,
                            wait_slab=(
                                _slab_waiter(e, slot, first_tile)
                                if streams_weights and not chunked_stream
                                else None
                            ),
                            slab_retired=(
                                _start_next_gate_up(visit_i, slot, last_tile)
                                if starts_next_weights and not chunked_stream
                                else None
                            ),
                            chunk_hooks=(
                                _chunk_hooks(e, visit_i, slot, first_tile, last_tile)
                                if chunked_stream
                                else None
                            ),
                        )
                        acc2, mid_scale = expert_ffn_blockscale(
                            act_rows,
                            act_scales,
                            w1_block,
                            w2_block,
                            w1s_blocks,
                            w2s_blocks,
                            qb=rhs_qb,
                            act_fn=act_fn,
                            w1b=w1b_row,
                        )
                    elif weight_format == host.WeightFormat.INT8:
                        assert w1s_vm is not None
                        w1_chunk, w2_chunk = _int8_chunk_readers(slot)
                        acc2, mid_scale = expert_ffn_int8(
                            act_rows,
                            w1_chunk,
                            w2_chunk,
                            w1s_vm[pl.ds(slot, 1), :],
                            n_chunks1=hidden // host.WIDEN_KCHUNK,
                            n_chunks2=inter // host.WIDEN_KCHUNK,
                            act_fn=act_fn,
                            w1b=w1b_row,
                        )
                    elif weight_format == host.WeightFormat.BF16:
                        acc2, mid_scale = expert_ffn_bf16(
                            act_rows,
                            w1_vm[slot],
                            w2_vm[slot],
                            act_fn=act_fn,
                            w1b=w1b_row,
                        )
                    elif fp8_streams and streamed:
                        assert w1s_vm is not None
                        acc2, mid_scale = expert_ffn_fp8_chunked(
                            act_rows,
                            act_scales,
                            _fp8_chunk_parts(
                                e, visit_i, slot, t == 0, t == n_steps - 1
                            ),
                            w1s_vm[pl.ds(scale_slot, 1), :],
                            n_w1=n_w1_chunks,
                            n_w2=n_w2_chunks,
                            act_fn=act_fn,
                            w1b=w1b_row,
                        )
                    else:
                        assert w1s_vm is not None
                        acc2, mid_scale = expert_ffn_fp8(
                            act_rows,
                            act_scales,
                            w1_vm[slot],
                            w2_vm[slot],
                            w1s_vm[pl.ds(scale_slot if fp8_streams else slot, 1), :],
                            act_fn=act_fn,
                            w1b=w1b_row,
                        )
                    # The destination applies the router weight, not this.
                    # Four-bit weights carry w2s inside the block sums; the
                    # formats whose second matmul took bf16 rows return no row
                    # scale, so the only thing left to apply is the
                    # per-channel weight scale where the format has one. The
                    # epilogue itself is a module-level function, so the
                    # placement of each of these -- and the down bias's
                    # add-once property in particular -- has a host-side
                    # witness rather than only a device-marked one.
                    # The wire quantization needs the whole of acc2 (its row
                    # amax spans every column), so the down matmul has
                    # finished here and nothing is held across the wait.
                    guard_out_parity()
                    wire_rows, wire_scales = wire_row_and_scale(
                        acc2,
                        mid_scale,
                        w2s=(
                            cast(jax.Ref, w2s_vm)[
                                pl.ds(scale_slot if fp8_streams else slot, 1), :
                            ]
                            if (has_scales and not rhs_packed4)
                            else None
                        ),
                        w2b=(
                            cast(jax.Ref, w2b_vm)[pl.ds(e, 1), :]
                            if has_w2_bias
                            else None
                        ),
                        wire_dtype=form.wire_dtype,
                        tile_m=height,
                    )
                    wire_rows_staged = wire_rows.reshape(
                        height, lane_blocks, HIDDEN_LANE_BLOCK
                    )
                    wire_scales_staged = wire_scales.reshape(1, height)

                    def store_parity(static_parity):
                        """Stage the tile's rows and scales in one out_vm
                        slot: the scales one mirror sublane per logical
                        tile the step spans."""
                        if full:
                            out_vm[static_parity] = wire_rows_staged
                        else:
                            out_vm[static_parity, pl.ds(0, height)] = wire_rows_staged
                        for k in range(-(-height // tile_m)):
                            # Logical tile k's sublane, at rows k * mirror_rows,
                            # as rows of mirror_lanes: whole rows, then the
                            # part of the next one its rows cover.
                            lo = k * tile_m
                            whole, part = divmod(min(height - lo, tile_m), mirror_lanes)
                            for r in range(whole + bool(part)):
                                row = k * mirror_rows + r
                                first = lo + r * mirror_lanes
                                n = mirror_lanes if r < whole else part
                                oscl_vm[static_parity, row : row + 1, pl.ds(0, n)] = (
                                    wire_scales_staged[:, first : first + n]
                                )

                    # Store slots must be static, so these branches stay
                    # static.
                    @pl.when(parity == 0)
                    def _():
                        store_parity(0)

                    @pl.when(parity == 1)
                    def _():
                        store_parity(1)

                def compute_rungs(streamed=True):
                    # Exactly one rung runs: live_rows is a whole number of
                    # ROWBLK in [ROWBLK, tile_m], and the rungs partition that.
                    if len(height_rungs) == 1:
                        compute_tile(tile_m, streamed)
                    else:
                        for rung_i, rung in enumerate(height_rungs):
                            below = height_rungs[rung_i - 1] if rung_i else 0

                            @pl.when(
                                jnp.logical_and(live_rows > below, live_rows <= rung)
                            )
                            def _(rung=rung):
                                compute_tile(rung, streamed)

                if fp8_plain_middle:
                    # Only a visit's first tile lands chunks and only its last
                    # refills them; every other tile reads whole slabs, in an
                    # FFN body with no branch between its matmul chunks.
                    hooked = jnp.logical_or(t == 0, t == n_steps - 1)
                    pl.when(hooked)(compute_rungs)
                    pl.when(jnp.logical_not(hooked))(lambda: compute_rungs(False))
                else:
                    compute_rungs()

                if push_from_vmem:
                    rows_out, subs_out = ship_tile(
                        parity, t, tile_block_base, live_blocks
                    )
                    return (
                        tile_count + 1,
                        jnp.where(parity == 0, rows_out, carried[1]),
                        jnp.where(parity == 1, rows_out, carried[2]),
                        jnp.where(parity == 0, subs_out, carried[3]),
                        jnp.where(parity == 1, subs_out, carried[4]),
                        wslot,
                    )

                commit_tile(parity, t, tile_block_base, live_blocks)

                return (
                    tile_count + 1,
                    jnp.where(parity == 0, live_blocks, carried[1]),
                    jnp.where(parity == 1, live_blocks, carried[2]),
                    wslot,
                )

            carry = lax.fori_loop(0, n_steps, tile_body, carry)

            if starts_next_weights:
                # What the tile loop was still reading to its last block: the
                # down slab, and the scale tables, which are read a block at a
                # time beside the weights they scale.

                @pl.when(visit_i + 1 < n_visit)
                def _():
                    nxt = visit_sm[visit_i + 1]
                    # Scales first: they are all the next visit's head waits
                    # for, and the down slab behind them is a megabyte-scale
                    # queue they would otherwise sit out.
                    if has_scales and not scales_ahead:
                        w1s_copy(nxt, slot).start(priority=WEIGHT_DMA_PRIORITY)
                        w2s_copy(nxt, slot).start(priority=WEIGHT_DMA_PRIORITY)
                    if not chunk_copies:
                        w2_copy(nxt, slot).start(priority=WEIGHT_DMA_PRIORITY)

            return carry[:-1] + (next_wslot,)

        def drain_commits(carried):
            """Drain both parities' pending commits, then zero the counts."""
            # The tile reuse guards test pending > 0, so nothing double-waits.
            tile_count, pending0, pending1, wslot = carried

            @pl.when(pending0 > 0)
            def _():
                wait_commits(0, pending0)

            @pl.when(pending1 > 0)
            def _():
                wait_commits(1, pending1)

            return (tile_count, jnp.int32(0), jnp.int32(0), wslot)

        def drain_shipped(carried):
            """Wait out whatever the last tile on each parity put on the wire.

            Every earlier tile was already waited by the reuse guard of the
            tile two later on its parity, so these are the only sends left
            and their counts are the whole of the send semaphores' credit.
            """
            for p in range(host.OUT_PARITIES):
                wait_shipped(p, carried[1 + p], carried[3 + p])

        # Everything above is definitions; the program starts here.
        prologue()
        _all_pairs_barrier(ep)

        @pl.when(n_visit > 0)
        def _():
            prime_expert(visit_sm[0])

        def push_expert(e):
            """Push expert e's remote regions and hop its own-dest region."""
            # Remote pushes go per (expert, dest) at true length; run starts
            # stay aligned, so recv positions are unchanged. Each is predicated
            # on its own length: a zero-length REMOTE DMA must never issue.
            for d in range(ep):
                region_blocks = commit_len_sm[e, d]
                src_block = contrib_off_sm[e, d]
                dst_block = push_dst_sm[e, d]
                is_me = jnp.int32(d) == me

                @pl.when(_and_nonempty(jnp.logical_not(is_me), region_blocks))
                def _():
                    # One expert per push, so the region IS expert e's run.
                    true_rows = true_rows_sm[e, d]

                    def push_run():
                        """The rows themselves, at their true length."""
                        pltpu.make_async_remote_copy(
                            src_ref=contrib_hbm.at[
                                pl.ds(contrib_off_sm[e, d] * ROWBLK, true_rows)
                            ],
                            dst_ref=recv_hbm.at[
                                pl.ds(push_dst_sm[e, d] * ROWBLK, true_rows)
                            ],
                            send_sem=send_sem,
                            recv_sem=recv_sem,
                            device_id=(jnp.int32(d),),
                            device_id_type=pl.DeviceIdType.MESH,
                        ).start()

                    # A nonempty region can hold an empty (e, d) run.
                    pl.when(true_rows > 0)(push_run)
                    # Scale mirror: the source tiles this run's rows
                    # fall in, landing at the base the destination's own
                    # plan gave the run.
                    src_sub, dst_sub, n_sub = _run_tiles(e, d, region_blocks)
                    pltpu.make_async_remote_copy(
                        src_ref=_mirror_at(cscl_hbm, src_sub, n_sub),
                        dst_ref=_mirror_at(rscl_hbm, dst_sub, n_sub),
                        send_sem=send_scl_sem,
                        recv_sem=recv_scl_sem,
                        device_id=(jnp.int32(d),),
                        device_id_type=pl.DeviceIdType.MESH,
                    ).start()

                # Safe to defer: recv is read only after the drain.
                @pl.when(_and_nonempty(is_me, region_blocks))
                def _():
                    pltpu.make_async_copy(
                        contrib_hbm.at[
                            pl.ds(src_block * ROWBLK, region_blocks * ROWBLK)
                        ],
                        recv_hbm.at[pl.ds(dst_block * ROWBLK, region_blocks * ROWBLK)],
                        mehop_sem,
                    ).start()
                    src_sub, dst_sub, n_sub = _run_tiles(e, d, region_blocks)
                    pltpu.make_async_copy(
                        _mirror_at(cscl_hbm, src_sub, n_sub),
                        _mirror_at(rscl_hbm, dst_sub, n_sub),
                        mehop_scl_sem,
                    ).start()

        def visit_step(visit_i, carry):
            """One step of the visit list: compute, then drain and push."""
            e = visit_sm[visit_i]
            carry = expert_tiles(e, visit_i, carry)
            if push_from_vmem:
                # Each tile shipped itself; there is nothing left to flush.
                return carry
            carry = drain_commits(carry)
            push_expert(e)
            return carry

        carry0 = tuple(jnp.int32(0) for _ in range(6 if push_from_vmem else 4))
        carry_end = lax.fori_loop(0, n_visit, visit_step, carry0)

        # The last tile's row issue had no next tile and fetched a dummy tile
        # into the slot after it; consume it so no semaphore is left owing.
        @pl.when(n_visit > 0)
        def _():
            lhs_ready_tile(lax.rem(carry_end[0], jnp.int32(OUT_PARITIES)))

        def drain_transport():
            """Consume the pushes and the commits the per-tile waits left."""
            if push_from_vmem:
                # Sends are per staging parity and the reuse guards already
                # took all but the last two; arrivals are still a total,
                # because a peer signals them whatever parity it sent from.
                drain_shipped(carry_end)
                _rows_wait(recv_sem, recv_hbm, count(host.COUNT_RECV_ROWS))
                _rows_wait(
                    recv_scl_sem, rscl_hbm, _mirror_count(count(host.COUNT_RECV_MIRROR))
                )
                return
            # The per-tile head waits consume every commit but the last one
            # per parity; the drains below consume those.
            _rows_wait(send_sem, contrib_hbm, count(host.COUNT_SEND_ROWS))
            _rows_wait(recv_sem, recv_hbm, count(host.COUNT_RECV_ROWS))
            # The mirror moves whole sublanes, one per tile a run spans,
            # so its counts are their own rows of the count table rather
            # than a division of the row counts.
            _rows_wait(
                send_scl_sem, cscl_hbm, _mirror_count(count(host.COUNT_SEND_MIRROR))
            )
            _rows_wait(
                recv_scl_sem, rscl_hbm, _mirror_count(count(host.COUNT_RECV_MIRROR))
            )
            # Deferred own-destination drain: the total sums my own-dest
            # region lengths, and a skipped pair owes exactly zero rows.
            self_blocks = commit_len_sm[0, me]
            for g in range(1, g_local):
                self_blocks = self_blocks + commit_len_sm[g, me]
            _rows_wait(mehop_sem, recv_hbm, self_blocks * ROWBLK)
            _rows_wait(
                mehop_scl_sem, rscl_hbm, _mirror_count(count(host.COUNT_SELF_MIRROR))
            )

        drain_transport()
        _all_pairs_barrier(ep)

    hbm = pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM)
    # The VMEM buffers come from the same list the VMEM accounting sums, in
    # the order the kernel body unpacks them: lhs_vm, w1_vm, w2_vm, the scale
    # tables where the format has them, the bias tables each build asked for,
    # ls_vm where the activations are quantized, out_vm, oscl_vm.
    scratch = (
        [
            # The two scalar-memory index windows, back to back. Their total
            # is fixed by the tile schedule, regardless of request size.
            pltpu.SMEM((2 * gather_window_rows,), jnp.int32),
        ]
        + [
            pltpu.VMEM(shape, dtype)
            for _, shape, dtype in host.vmem_scratch_arrays(
                g_local,
                capacity,
                hidden,
                inter,
                nbuf=nbuf,
                weight_format=weight_format,
                rhs_qb=rhs_qb,
                has_w1_bias=has_w1_bias,
                has_w2_bias=has_w2_bias,
                scale_slots=scale_slots,
                stage_rows=stage_rows,
            )
        ]
        + [
            pltpu.SemaphoreType.DMA,  # token_gather_sem0
            pltpu.SemaphoreType.DMA,  # token_gather_sem1
            # lhs_sems. Parity-deep, not nbuf-deep: every index into it, and into
            # the lhs_vm and ls_vm buffers it guards, is an out-parity.
            pltpu.SemaphoreType.DMA((OUT_PARITIES,)),
            pltpu.SemaphoreType.DMA((nbuf,)),  # w1_sems
            pltpu.SemaphoreType.DMA((nbuf,)),  # w2_sems
        ]
        + (
            [
                # The scale tables travel with the slabs they scale, so they are
                # slot-deep and need their own sems: a wait is per-buffer.
                pltpu.SemaphoreType.DMA((scale_slots,)),  # w1s_sems
                pltpu.SemaphoreType.DMA((scale_slots,)),  # w2s_sems
            ]
            if has_scales
            else []
        )
        + [
            pltpu.SemaphoreType.DMA,  # cp_sem
        ]
        + (
            [
                pltpu.SemaphoreType.DMA((OUT_PARITIES,)),  # send_sems
                pltpu.SemaphoreType.DMA,  # recv_sem
                pltpu.SemaphoreType.DMA((OUT_PARITIES,)),  # send_scl_sems
                pltpu.SemaphoreType.DMA,  # recv_scl_sem
            ]
            if push_from_vmem
            else [
                pltpu.SemaphoreType.DMA((OUT_PARITIES,)),  # commit_sems
                pltpu.SemaphoreType.DMA,  # send_sem
                pltpu.SemaphoreType.DMA,  # recv_sem
                pltpu.SemaphoreType.DMA((OUT_PARITIES,)),  # commit_scl_sems
                pltpu.SemaphoreType.DMA,  # send_scl_sem
                pltpu.SemaphoreType.DMA,  # recv_scl_sem
                pltpu.SemaphoreType.DMA,  # mehop_sem
                pltpu.SemaphoreType.DMA,  # mehop_scl_sem
            ]
        )
        + (
            [
                pltpu.SemaphoreType.DMA((n_w1_chunks,)),  # w1c_sems
                pltpu.SemaphoreType.DMA((n_w2_chunks,)),  # w2c_sems
            ]
            if chunk_copies
            else []
        )
    )
    # The staging buffer and the two weight slabs are always operands; the
    # activation row scale, the two weight scale tables and the two bias
    # tables are there only where the build has them.
    n_inputs = (
        N_STAGING_INPUTS
        + N_WEIGHT_SLABS
        + int(has_act_scale)
        + N_SCALE_TABLES * int(has_scales)
        + int(has_w1_bias)
        + int(has_w2_bias)
    )

    def make_call(recv_rows):
        """The pallas_call for this build, at this arrival-buffer height."""
        # A caller value, so it refuses rather than asserts: under `python
        # -O` a non-multiple truncates in the two divisions below and the
        # arrival buffer comes out short by up to ROWBLK - 1 rows, while the
        # combine still gathers at positions reaching recv_rows - 1.
        if recv_rows % ROWBLK:
            raise ValueError(
                f"the arrival buffer height {recv_rows} is not a whole "
                f"number of {ROWBLK}-row blocks, which is the unit every "
                "transport into it moves"
            )
        # contrib and cscl are sized for the no-drop worst case.
        contrib_rows = ragged_rows_alloc
        wire = form.wire_dtype
        out_shape = [
            jax.ShapeDtypeStruct((recv_rows, lane_blocks, HIDDEN_LANE_BLOCK), wire),
            jax.ShapeDtypeStruct(
                (
                    host.arrival_mirror_rows(recv_rows, ep * g_local, tile_m)
                    * mirror_rows,
                    mirror_lanes,
                ),
                jnp.float32,
            ),
            jax.ShapeDtypeStruct((contrib_rows, lane_blocks, HIDDEN_LANE_BLOCK), wire),
            jax.ShapeDtypeStruct(
                (
                    host.contrib_mirror_rows(contrib_rows, g_local, tile_m)
                    * mirror_rows,
                    mirror_lanes,
                ),
                jnp.float32,
            ),
        ]
        # Each suffix appears only when its feature is on, so a kernel that
        # fuses silu on eight-bit float weights with no biases keeps the name
        # it had before any of those operands existed, and every fingerprint
        # taken against it still matches.
        format_tag = {
            host.WeightFormat.FP8: "",
            host.WeightFormat.FP4: "_fp4w",
            host.WeightFormat.INT8: "_int8w",
            host.WeightFormat.BF16: "_bf16w",
        }[weight_format]
        bias_tag = ("_w13bias" if has_w1_bias else "") + (
            "_w2bias" if has_w2_bias else ""
        )
        # A scale table read expert-second-minor is named by its layout,
        # {2,0,1}, so the two addressings are told apart in a profile.
        scale_tag = ("_w13s201" if w1s_expert_second_minor else "") + (
            "_w2s201" if w2s_expert_second_minor else ""
        )
        name = (
            f"fused_ep_moe_v2"
            f"{format_tag}"
            f"{'' if act_fn == 'silu' else '_' + act_fn}"
            f"{bias_tag}"
            f"{scale_tag}"
            f"_g{g_local}_c{capacity}_nb{nbuf}"
            # Streamed FP8 weights, in this many chunks per slab.
            f"{f'_st{fp8_stream_chunks}' if fp8_streams else ''}"
        )
        return pl.pallas_call(
            kernel,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=N_PREFETCH,
                in_specs=[hbm] * n_inputs,
                out_specs=[hbm] * len(out_shape),
                scratch_shapes=tuple(scratch),
                grid=(),
            ),
            out_shape=out_shape,
            compiler_params=pltpu.CompilerParams(
                collective_id=COLLECTIVE_ID,
                vmem_limit_bytes=host.vmem_limit(),
                # Bounds checks cost time and change no computed value.
                disable_bounds_checks=True,
            ),
            name=name,
        )

    def fn(
        tables,
        token_gather,
        expert_rows,
        expert_base,
        act_q_gathered,
        act_scales,
        w1,
        w2,
        w1s,
        w2s,
        w1b=None,
        w2b=None,
        *,
        recv_rows,
        visit,
        counts,
        rank,
    ):
        """The served ragged transport form; returns arrivals and scales."""
        # tables = the block-unit transport tuple and the row-unit push
        # tuple, (rows, base) from shard_expert_slabs, act_scales the
        # activation scale slab in the dense lane-block view
        # host.act_scale_slab_rows names, one f32 per slab row.
        # act_scales, w1s and w2s are the operands the weight format decides
        # on: the activation row scale exists where the rows were quantized
        # and the scale tables where the weights carry scales. w1b
        # [G, 2 * inter] and w2b [G, hidden] are the optional expert biases.
        # Whether each is present is a build-time property, so a mismatch is
        # a caller bug rather than a shape error deeper in. These are caller
        # operands, so they refuse rather than assert, for the reason stated
        # at the top of the builder -- and the failure here is not symmetric.
        # Supplying weight scales to a build whose format has none leaves
        # scale_args empty below and the operand is silently DROPPED, so the
        # kernel runs its matmuls with no weight scale applied and returns a
        # plausible, uniformly wrong result; this is the only guard for that
        # direction. (A build that wants scales and gets None fails loudly on
        # None.astype, and a missing bias fails on the pallas_call operand
        # count.) This is also the check that catches "you named bf16 and
        # supplied scales".
        for operand, present, what in (
            (act_scales, has_act_scale, "activation row scale"),
            (w1s, has_scales, "gate/up weight scale table"),
            (w2s, has_scales, "down weight scale table"),
            (w1b, has_w1_bias, "gate/up bias"),
            (w2b, has_w2_bias, "down bias"),
        ):
            if (operand is not None) != present:
                raise ValueError(
                    f"the kernel was built for weight format "
                    f"{weight_format!r} with has_w1_bias={has_w1_bias} "
                    f"has_w2_bias={has_w2_bias}, which "
                    f"{'wants' if present else 'has no operand for'} the "
                    f"{what}, and it is "
                    f"{'present' if operand is not None else 'absent'}"
                )
        act_scale_arg = (
            (
                act_scales.reshape(
                    host.act_scale_slab_rows(ragged_rows_alloc), HIDDEN_LANE_BLOCK
                ),
            )
            if has_act_scale
            else ()
        )
        scale_args = (
            (w1s.astype(jnp.float32), w2s.astype(jnp.float32)) if has_scales else ()
        )
        biases = tuple(b.astype(jnp.float32) for b in (w1b, w2b) if b is not None)
        call = make_call(recv_rows)
        res = call(
            *tables,
            expert_rows.astype(jnp.int32),
            expert_base.astype(jnp.int32),
            visit.astype(jnp.int32),
            counts.astype(jnp.int32),
            rank.astype(jnp.int32),
            token_gather.astype(jnp.int32),
            act_q_gathered.reshape(-1, lane_blocks, HIDDEN_LANE_BLOCK),
            *act_scale_arg,
            w1,
            w2,
            *scale_args,
            *biases,
        )
        recv, rscl, _contrib, _contrib_scl = res
        # The arrival mirror goes out as stored, rows of mirror_lanes. Its
        # reader takes a flat position (sublane * tile_m + offset), which picks
        # the same f32 at either grouping, whereas regrouping it to
        # [sublanes, tile_m] would be a relayout in HBM on every call: the
        # (8, 128) tiles of a 256-lane array hold different elements.
        return recv, rscl

    return fn


def fp8_stream_chunks_setting(weight_format):
    """The `fp8_stream_chunks` a build of this weight format takes from
    MOE_FUSED_EP_V2_FP8_STREAM: its chunk count for FP8 weights, 0 for every
    other format (and when the knob is off)."""
    if host.WeightFormat(weight_format) != host.WeightFormat.FP8:
        return 0
    return envs.MOE_FUSED_EP_V2_FP8_STREAM


# Pallas keys its kernel-to-jaxpr cache on the `kernel` object itself, so
# memoizing the build is what makes pallas hit across builds.
_BUILD_CACHE = {}
# Two threads missing on the same key would each build a kernel, destroying
# the object identity this cache holds, so the miss path is serialized.
_BUILD_CACHE_LOCK = threading.Lock()


def build_fused_ep_moe_kernel(**kwargs):
    """Memoizing front door for _build_fused_ep_moe_kernel.

    The cache is unbounded. host.ragged_stride_bound's docstring states the
    growth law that decides how many entries a deployment ends up holding;
    the size is logged on every insert so a boot that is accumulating
    programs says so, rather than being read off host memory afterwards.
    """
    key = tuple(sorted(kwargs.items()))
    fn = _BUILD_CACHE.get(key)
    if fn is None:
        with _BUILD_CACHE_LOCK:
            fn = _BUILD_CACHE.get(key)
            if fn is None:
                fn = _build_fused_ep_moe_kernel(**kwargs)
                _BUILD_CACHE[key] = fn
                logger.info(
                    "fused EP MoE: built program %d for %s",
                    len(_BUILD_CACHE),
                    ", ".join(f"{k}={v}" for k, v in key),
                )
    return fn


# --------------------------------------------------------------------------- #
# The arrival combine.
#
# `arrivals[pos]` in XLA is a SparseCore gather, and an offloaded gather writes
# its output to HBM at every size -- in this program the 80 KiB scale gather is
# untagged HBM exactly like the 80 MiB row gather. At t_local=2048 that is an
# 80 MiB temp written and read straight back: 160 MiB of round trip on top of
# the 80 MiB the weighted sum has to read anyway, and then a 16 MiB relayout
# copy because [t, lane blocks, 128] and [t, hidden] do not share a tiling.
# Here each arrival row lands in VMEM as one DMA and is reduced where it lands,
# so the combine moves the rows in and the tokens out and nothing else.
#
# The row DMAs are emitted BESIDE the reduction rather than in a loop of their
# own: they are scalar-unit work against a body that runs the vector unit, so
# in one basic block the scheduler packs them into slots the reduction leaves
# empty, and in a block of their own they are 20480 serial descriptor issues.
#
# What the schedule costs is the DESCRIPTOR, not the arithmetic: the body holds
# at ~7.8 bundles per 4 KiB row however much vector work is taken out of it, so
# the two things worth doing to it are shortening the scalar sequence a row
# needs and keeping both DMA queues fed.
# --------------------------------------------------------------------------- #
# Tokens one combine step stages: the staging buffer is this many times topk
# arrival rows, double-buffered against the step in flight.
COMBINE_TOKENS = 64
# Tokens one output relayout covers -- the sublane count of one bf16 output
# tile, since the sum runs in the arrival row's layout and is transposed into
# the output's a group at a time.
COMBINE_GROUP = 16
# Tokens one reduction chunk holds. The chunk is a real loop body, so it is the
# scheduler's whole region and therefore the register budget: a token's
# accumulator is hidden/1024 f32 registers wide and everything in the chunk is
# live at once. Unrolled straight-line over a whole step, the list scheduler
# hoists every arrival load and spills.
COMBINE_CHUNK = 16
COMBINE_PARITIES = 4
# Steps of row lead. A step's rows are waited at its head, so at one step of
# lead the DMA queue drains to empty at every boundary and refills from cold;
# more lead keeps descriptors in flight across it. Must divide the rotation:
# 0 < COMBINE_LEAD < COMBINE_PARITIES.
COMBINE_LEAD = 2
# Up to this many tokens the steps fit one rotation and unroll whole: every
# step owns a buffer and has a static size, so the last step may be short.
# Past it the loop runs whole rotations of equal steps, and a t_local that has
# none takes the layer's XLA epilogue.
COMBINE_UNROLLED_TOKENS = COMBINE_PARITIES * COMBINE_TOKENS
# Rows a short step's output copy must come in multiples of:
# Mosaic only slices a VMEM buffer's tiled sublane dimension a whole tile
# row at a time (a 1-token copy out of a bf16 buffer does not compile). So an
# unrolled t_local runs only at a multiple of this.
COMBINE_ROW_ALIGN = 8
# landed=True (build arg, default off): land the whole arrival buffer in
# VMEM with a few contiguous DMAs and reduce from there (see landed_call),
# where it fits in this share of VMEM.
COMBINE_LAND_CHUNKS = 8
COMBINE_LAND_VMEM_FRACTION = 0.85
# Where the tables exceed SMEM they stay in HBM and each step's entries are
# streamed into a window per parity. A window DMA starts at a multiple of the
# window, and HBM keeps a 32-bit vector in tiles of this many entries.
COMBINE_WINDOW_ALIGNMENT = host.HIDDEN_LANE_BLOCK
# The kernel issues a DMA per arrival row and XLA's gather is bound by bytes,
# so tables stream only from this row size; on v7x windowed over XLA is
# 1.19-1.28 with 2 KiB rows, 0.99-1.04 with 3 KiB and 0.80-0.84 with 4 KiB.
COMBINE_WINDOW_MIN_ROW_BYTES = 4096


def _table_bytes(entries: int) -> int:
    """SMEM bytes of `entries` int32 `pos` plus as many float32 `coef`."""
    return entries * (jnp.dtype(jnp.int32).itemsize + jnp.dtype(jnp.float32).itemsize)


def _routes_bytes(t_local: int) -> int:
    """SMEM bytes of the int32 route flags, one per token. They stay whole in
    SMEM even where `pos` and `coef` stream."""
    return t_local * jnp.dtype(jnp.int32).itemsize


def combine_prefetch_bytes(t_local: int, topk: int) -> int:
    """SMEM bytes the combine kernel's scalar-prefetched tables occupy.

    `pos` is int32[t_local * topk], `coef` is float32[t_local * topk] and
    `routes` is int32[t_local]; all three ride
    PrefetchScalarGridSpec(num_scalar_prefetch=3) into SMEM.
    """
    return _table_bytes(t_local * topk) + _routes_bytes(t_local)


def combine_window_entries(t_local: int, topk: int) -> int:
    """Entries of `pos` (and of `coef`) one combine step reads, or 0 where
    the tables cannot be streamed: an unrolled schedule (the windows ride the
    rotation loop), no aligned step, or a step whose entries are not whole HBM
    tiles."""
    if t_local <= COMBINE_UNROLLED_TOKENS:
        return 0
    entries = combine_step_tokens(t_local) * topk
    return 0 if entries % COMBINE_WINDOW_ALIGNMENT else entries


def combine_tables_fit(t_local: int, topk: int, info=None) -> bool:
    """Whether the combine kernel's scalar-prefetched tables fit SMEM.

    Where they do not, the kernel streams them through SMEM windows
    (combine_streams_tables), and the layer keeps the XLA epilogue otherwise.
    """
    return combine_prefetch_bytes(t_local, topk) <= host.smem_budget(info)


def combine_windows_fit(t_local: int, topk: int, info=None) -> bool:
    """Whether the streamed tables' windows, one per parity, fit SMEM beside
    the route flags."""
    entries = combine_window_entries(t_local, topk)
    need = _table_bytes(COMBINE_PARITIES * entries) + _routes_bytes(t_local)
    return bool(entries) and need <= host.smem_budget(info)


def combine_streams_tables(t_local: int, topk: int, row_bytes: int, info=None) -> bool:
    """Whether tables over SMEM stream through windows: their windows fit and
    the arrival rows are at least COMBINE_WINDOW_MIN_ROW_BYTES."""
    return row_bytes >= COMBINE_WINDOW_MIN_ROW_BYTES and combine_windows_fit(
        t_local, topk, info=info
    )


def combine_misfit_reason(t_local: int, topk: int, row_bytes: int, info=None) -> str:
    """Why an aligned step's tables, over SMEM, are not streamed either, for
    the error and the XLA fallback's log to name the failing check."""
    if info is None:
        info = pltpu.get_tpu_info()
    budget = host.smem_budget(info)
    entries = combine_step_tokens(t_local) * topk
    if t_local <= COMBINE_UNROLLED_TOKENS:
        streams = "an unrolled schedule does not stream them through SMEM windows"
    elif entries % COMBINE_WINDOW_ALIGNMENT:
        streams = (
            f"a step's {entries} entries are not a multiple of "
            f"{COMBINE_WINDOW_ALIGNMENT}, so they cannot stream through "
            f"SMEM windows"
        )
    elif not combine_windows_fit(t_local, topk, info=info):
        windows = _table_bytes(COMBINE_PARITIES * entries) + _routes_bytes(t_local)
        streams = (
            f"the {COMBINE_PARITIES} SMEM windows of a step's {entries} "
            f"entries and the route flags need {windows} bytes, also over budget"
        )
    else:
        streams = (
            f"streaming them through SMEM windows only beats XLA from "
            f"{COMBINE_WINDOW_MIN_ROW_BYTES}-byte rows, got {row_bytes}-byte rows"
        )
    return (
        f"combine pos, coef and route tables for t_local={t_local}, topk={topk} "
        f"need {combine_prefetch_bytes(t_local, topk)} bytes, exceeding the "
        f"{budget}-byte SMEM budget ({info.smem_capacity_bytes} bytes less "
        f"{host.SMEM_HEADROOM_BYTES} of headroom), and {streams}"
    )


def combine_uses_kernel(t_local: int, topk: int, row_bytes: int, info=None) -> bool:
    """Whether combine dispatches to the Pallas kernel instead of XLA.

    Requires a token schedule (`combine_step_tokens(t_local) > 0`) and
    tables that either fit SMEM whole or stream through windows that do,
    the latter only for arrival rows (hidden times the wire's item size) of
    at least COMBINE_WINDOW_MIN_ROW_BYTES. Checks the token count first so
    shapes without a schedule never query the device.
    """
    if not combine_step_tokens(t_local):
        return False
    if info is None:
        info = pltpu.get_tpu_info()
    return combine_tables_fit(t_local, topk, info=info) or combine_streams_tables(
        t_local, topk, row_bytes, info=info
    )


def combine_step_tokens(t_local):
    """Tokens a combine step stages, or 0 where no schedule fits t_local.

    Unrolled, a step is the smallest whole number of groups that covers
    t_local in one rotation, so the rows pipeline over as many steps as there
    are buffers, the last one short; a short step's copies need
    COMBINE_ROW_ALIGN rows, so t_local has to be a multiple of it. The
    rotation loop is unrolled by parity so that every VMEM store has a static
    buffer index, which needs a whole number of rotations; and the group width
    has to divide the step.
    """
    if t_local <= COMBINE_UNROLLED_TOKENS:
        if t_local % COMBINE_ROW_ALIGN:
            return 0
        return min(
            COMBINE_TOKENS,
            align_up(pl.cdiv(t_local, COMBINE_PARITIES), COMBINE_GROUP),
        )
    tb = COMBINE_TOKENS
    while tb >= COMBINE_GROUP:
        steps = t_local // tb
        if (
            not t_local % tb
            and not tb % COMBINE_GROUP
            and steps > COMBINE_LEAD
            and steps >= COMBINE_PARITIES
            and not steps % COMBINE_PARITIES
        ):
            return tb
        tb //= 2
    return 0


def _build_combine_kernel(
    *,
    t_local,
    topk,
    hidden,
    lane_blocks,
    wire_dtype,
    out_dtype,
    landed=False,
):
    """out[i] = routes[i] ? sum_k coef[i, k] * arrivals[pos[i * topk + k]] : 0.

    `pos` is a scalar-prefetch table of arrival rows, already clamped into the
    buffer; `coef` is the arrival row's scale folded with the router weight and
    rides SMEM beside it, so a slot's weight reaches the vector unit as a
    scalar splat. The result is [t_local, hidden] in the layer's own output
    layout.

    Where the two tables exceed the SMEM budget they stay in HBM, and each
    step's entries are streamed into the SMEM window of the step's parity,
    like its rows; same output. That takes combine_streams_tables, the rule
    combine_uses_kernel applies, so a caller that skips the gate gets a
    ValueError where the layer would keep XLA.

    `routes` is the per-token routing mask, also in SMEM, and whole there
    even where `pos` and `coef` stream. A token that routed nowhere has zero
    weights but reads arrival rows nobody wrote, and zero times an unwritten
    NaN is not zero, so its sum is selected away rather than weighted away --
    in the kernel, since after it the select would be an XLA pass that reads
    the sum back from HBM and writes it again.

    An arrival row is [lane blocks, 128] -- one register -- while the output
    is [tokens, hidden], which is that layout transposed: a token's hidden
    axis lies along sublanes in the row and along lanes in the output. The sum
    therefore runs in the ROW's layout and only its bf16 result is relaid out,
    so the sublane shuffle sees one bf16 token per group instead of topk
    packed-f8 rows, and the live accumulator is one token wide.

    ``landed=True`` reduces from a VMEM copy of the whole arrival buffer where
    it fits (`landed_call`); same output.
    """
    tb = combine_step_tokens(t_local)
    if not tb:
        raise ValueError(f"the combine has no schedule for {t_local} tokens")
    win = tb * topk
    info = pltpu.get_tpu_info()
    row_bytes = hidden * jnp.dtype(wire_dtype).itemsize
    windowed = not combine_tables_fit(t_local, topk, info=info)
    if windowed and not combine_streams_tables(t_local, topk, row_bytes, info=info):
        raise ValueError(combine_misfit_reason(t_local, topk, row_bytes, info=info))
    steps = pl.cdiv(t_local, tb)
    unrolled = t_local <= COMBINE_UNROLLED_TOKENS
    # combine_window_entries keeps an unrolled schedule off the windows.
    assert not (windowed and unrolled)
    gt = COMBINE_GROUP
    lanes = HIDDEN_LANE_BLOCK
    # A window is refilled COMBINE_LEAD + 1 steps ahead, into the parity whose
    # coef the previous step read.
    assert COMBINE_LEAD + 1 < COMBINE_PARITIES

    def kernel(routes_sm, pos_ref, coef_ref, arr_hbm, *refs):
        # pallas_call order is scalar prefetch, inputs, output, scratch: the
        # route flags are always prefetched, `pos` and `coef` too unless they
        # stream, when they are inputs.
        out_hbm, rows_vm, tile_vm, out_vm, row_sems, out_sems, *refs = refs
        # Scalar-prefetched, pos_ref and coef_ref are the whole tables in
        # SMEM. Streamed, they stay in HBM and step s's entries are read from
        # the windows of parity s % COMBINE_PARITIES.
        pos_tab, coef_tab = pos_ref, coef_ref
        if windowed:
            win_sems = refs[0]
            pos_tab = refs[1 : 1 + COMBINE_PARITIES]
            coef_tab = refs[1 + COMBINE_PARITIES :]

        def entry(table, base, parity, i, k):
            if windowed:
                return table[parity][i * topk + k]
            return table[(base + i) * topk + k]

        def window_copies(step, parity):
            # Past the last step a window re-fetches the last step's entries,
            # as the row lead re-starts the last step's rows.
            src = pl.ds(
                pl.multiple_of(
                    jnp.minimum(step, steps - 1) * win, COMBINE_WINDOW_ALIGNMENT
                ),
                win,
            )
            return (
                pltpu.make_async_copy(
                    pos_ref.at[src], pos_tab[parity], win_sems.at[parity]
                ),
                pltpu.make_async_copy(
                    coef_ref.at[src], coef_tab[parity], win_sems.at[parity]
                ),
            )

        def start_row(base, parity, i, k):
            # Alternate queues by slot: this kernel is one 4 KiB descriptor per
            # arrival row and an in-order queue retires descriptors at a fixed
            # rate, which for a row this small is slower than the row's own
            # bytes. Both queues signal the one semaphore the step waits on,
            # which counts bytes and not descriptors.
            pltpu.make_async_copy(
                arr_hbm.at[entry(pos_tab, base, parity, i, k)],
                rows_vm.at[parity, k * tb + i],
                row_sems.at[parity],
            ).start(priority=k % 2)

        def reduce_token(base, parity, i):
            """One token's weighted sum, in the arrival rows' own layout."""
            acc = None
            for k in range(topk):
                term = rows_vm[parity, k * tb + i].astype(jnp.float32) * entry(
                    coef_tab, base, parity, i, k
                )
                acc = term if acc is None else acc + term
            # The flag is splatted as an int and compared on the vector unit,
            # so the select's mask is a vector compare, not a broadcast i1.
            acc = cast(jax.Array, acc)
            routed = jnp.full(acc.shape, routes_sm[base + i], jnp.int32) != 0
            tile_vm[i] = jnp.where(routed, acc, 0.0).astype(out_dtype)

        def token_run(lo, hi, reduce_at=None, start_at=None):
            """Tokens [lo, hi) of a step, each reduced at `reduce_at` and/or
            its rows started at `start_at` -- both (base, parity)."""

            def one_token(i):
                if start_at is not None:
                    base, parity = start_at
                    for k in range(topk):
                        start_row(base, parity, i, k)
                if reduce_at is not None:
                    base, parity = reduce_at
                    reduce_token(base, parity, i)

            def one_chunk(chunk, carry):
                for u in range(COMBINE_CHUNK):
                    one_token(lo + chunk * COMBINE_CHUNK + u)
                return carry

            chunks = max(hi - lo, 0) // COMBINE_CHUNK
            if chunks:
                lax.fori_loop(0, chunks, one_chunk, jnp.int32(0))
            for i in range(lo + chunks * COMBINE_CHUNK, hi):
                one_token(i)

        # The output copies are waited on through the descriptor that started
        # them, not a VMEM-to-VMEM stand-in: a short step moves part of a VMEM
        # tile, and a stand-in sized by its own refs need not count what the
        # real copy signals.
        def out_copy(base, parity, n):
            return pltpu.make_async_copy(
                out_vm.at[parity, pl.ds(0, n)],
                out_hbm.at[pl.ds(base, n)],
                out_sems.at[parity],
            )

        def start_step(base, parity, n):
            for i in range(n):
                for k in range(topk):
                    start_row(base, parity, i, k)

        def wait_rows(parity, n):
            rows = rows_vm.at[parity, pl.ds(0, topk * n)]
            pltpu.make_async_copy(rows, rows, row_sems.at[parity]).wait()

        def start_lead(sizes):
            for s, n in enumerate(sizes):
                start_step(s * tb, s, n)

        def one_step(step, parity, n, nxt, n_nxt):
            # The step's n tokens had their rows started COMBINE_LEAD steps
            # ago; the n_nxt tokens of the step at `nxt` are started beside
            # this one's reduction, so their descriptor issue rides in slots
            # the vector work leaves empty.
            base = step * tb
            npar = (parity + COMBINE_LEAD) % COMBINE_PARITIES
            if windowed:
                # The window after next refills the parity the previous step
                # finished reading; the next step's must land before the chunk
                # loop reads its pos to start that step's rows.
                for c in window_copies(
                    step + COMBINE_LEAD + 1,
                    (parity + COMBINE_LEAD + 1) % COMBINE_PARITIES,
                ):
                    c.start()
                for c in window_copies(step + COMBINE_LEAD, npar):
                    c.wait()
            wait_rows(parity, n)

            @pl.when(step >= COMBINE_PARITIES)
            def _():
                out_copy((step - COMBINE_PARITIES) * tb, parity, tb).wait()

            both = min(n, n_nxt)
            token_run(0, both, (base, parity), (nxt, npar))
            token_run(both, n, reduce_at=(base, parity))
            token_run(both, n_nxt, start_at=(nxt, npar))
            # A short step's last group relays out rows past n too; they are
            # never stored.
            for g in range(pl.cdiv(n, gt)):
                group = pl.ds(g * gt, gt)
                out_vm[parity, group] = tile_vm[group].reshape(gt, hidden)
            out_copy(base, parity, n).start()

        if unrolled:
            # Every step has its own buffer and starts its rows COMBINE_LEAD
            # steps ahead; only the last may be short.
            sizes = [min(tb, t_local - s * tb) for s in range(steps)]
            start_lead(sizes[:COMBINE_LEAD])
            for s in range(steps):
                ahead = s + COMBINE_LEAD
                n_ahead = sizes[ahead] if ahead < steps else 0
                one_step(s, s, sizes[s], ahead * tb, n_ahead)
            for s in range(steps):
                out_copy(s * tb, s, sizes[s]).wait()
            return

        def step_pair(pair, carry):
            for parity in range(COMBINE_PARITIES):
                step = pair * COMBINE_PARITIES + parity
                # The last steps re-start the final step's rows rather than
                # branching -- the copy is never read and is drained below.
                nxt = jnp.minimum(step + COMBINE_LEAD, steps - 1) * tb
                one_step(step, parity, tb, nxt, tb)
            return carry

        if windowed:
            for p in range(COMBINE_LEAD + 1):
                for c in window_copies(p, p):
                    c.start()
            for p in range(COMBINE_LEAD):
                for c in window_copies(p, p):
                    c.wait()
        start_lead([tb] * COMBINE_LEAD)
        lax.fori_loop(0, steps // COMBINE_PARITIES, step_pair, jnp.int32(0))
        # The last COMBINE_LEAD steps re-start the final step's rows into the
        # buffers the loop no longer reads; drain them, and the stores.
        for p in range(COMBINE_LEAD):
            wait_rows(p, tb)
        # steps is whole rotations, so the last COMBINE_PARITIES steps hold
        # buffers 0.. in order.
        for p in range(COMBINE_PARITIES):
            out_copy((steps - COMBINE_PARITIES + p) * tb, p, tb).wait()
        if windowed:
            # The last step started the window after the end, which nothing
            # read; steps is a multiple of the rotation, so it is in this one.
            for c in window_copies(steps + COMBINE_LEAD, COMBINE_LEAD):
                c.wait()

    hbm = pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM)
    scratch = [
        pltpu.VMEM((COMBINE_PARITIES, topk * tb, lane_blocks, lanes), wire_dtype),
        pltpu.VMEM((tb, lane_blocks, lanes), out_dtype),
        pltpu.VMEM((COMBINE_PARITIES, tb, hidden), out_dtype),
        pltpu.SemaphoreType.DMA((COMBINE_PARITIES,)),
        pltpu.SemaphoreType.DMA((COMBINE_PARITIES,)),
    ]
    if windowed:
        scratch += [
            pltpu.SemaphoreType.DMA((COMBINE_PARITIES,)),
            *[pltpu.SMEM((win,), jnp.int32)] * COMBINE_PARITIES,
            *[pltpu.SMEM((win,), jnp.float32)] * COMBINE_PARITIES,
        ]
    call = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            # routes, then pos and coef unless they stream as inputs.
            num_scalar_prefetch=1 if windowed else 3,
            in_specs=[hbm] * (1 + 2 * windowed),
            out_specs=hbm,
            scratch_shapes=tuple(scratch),
            grid=(),
        ),
        out_shape=jax.ShapeDtypeStruct((t_local, hidden), out_dtype),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=host.vmem_limit(info), disable_bounds_checks=True
        ),
        name=f"moe_v2_combine{'_windowed' if windowed else ''}"
        f"_t{t_local}_k{topk}_b{tb}",
    )
    landed_calls = {}

    def landed_call(recv_rows):
        """The landed variant (``landed=True``), or None if it
        does not fit.

        The whole arrival buffer lands in VMEM in COMBINE_LAND_CHUNKS contiguous
        DMAs, so the per-row descriptors of the default path disappear; each
        token then reads its rows by index out of VMEM. The per-token sum and
        the mask are the default path's expressions in the same slot order,
        over the same steps, so the output is bit-identical.
        """
        if recv_rows in landed_calls:
            return landed_calls[recv_rows]
        row_bytes = (
            host.align_up(lane_blocks, 32) * lanes * jnp.dtype(wire_dtype).itemsize
        )
        need = recv_rows * row_bytes + (COMBINE_PARITIES + 1) * tb * hidden * 4
        budget = int(host.vmem_limit(info) * COMBINE_LAND_VMEM_FRACTION)
        if need > budget:
            logger.info_once(
                "MoE combine landed=True does not fit for t_local=%d "
                "recv_rows=%d (need %d B > budget %d B); using the per-row "
                "DMA combine for this shape.",
                t_local,
                recv_rows,
                need,
                budget,
            )
            landed_calls[recv_rows] = None
            return None
        nch = COMBINE_LAND_CHUNKS
        bounds = [recv_rows * c // nch for c in range(nch + 1)]

        def kernel(routes_sm, pos_sm, coef_sm, arr_hbm, *refs):
            # The same order as the default path's prefetched build.
            out_hbm, land_vm, tile_vm, out_vm, land_sems, out_sems = refs
            for c in range(nch):
                lo, hi = bounds[c], bounds[c + 1]
                pltpu.make_async_copy(
                    arr_hbm.at[pl.ds(lo, hi - lo)],
                    land_vm.at[pl.ds(lo, hi - lo)],
                    land_sems.at[c],
                ).start(priority=c % 2)
            for c in range(nch):
                lo, hi = bounds[c], bounds[c + 1]
                pltpu.make_async_copy(
                    arr_hbm.at[pl.ds(lo, hi - lo)],
                    land_vm.at[pl.ds(lo, hi - lo)],
                    land_sems.at[c],
                ).wait()

            def reduce_token(base, i):
                acc = None
                for k in range(topk):
                    term = (
                        land_vm[pos_sm[(base + i) * topk + k]].astype(jnp.float32)
                        * coef_sm[(base + i) * topk + k]
                    )
                    acc = term if acc is None else acc + term
                acc = cast(jax.Array, acc)
                routed = jnp.full(acc.shape, routes_sm[base + i], jnp.int32) != 0
                tile_vm[i] = jnp.where(routed, acc, 0.0).astype(out_dtype)

            def out_copy(base, parity, n):
                return pltpu.make_async_copy(
                    out_vm.at[parity, pl.ds(0, n)],
                    out_hbm.at[pl.ds(base, n)],
                    out_sems.at[parity],
                )

            def one_step(step, parity, n):
                base = step * tb

                @pl.when(step >= COMBINE_PARITIES)
                def _():
                    out_copy((step - COMBINE_PARITIES) * tb, parity, tb).wait()

                def one_chunk(chunk, carry):
                    for u in range(COMBINE_CHUNK):
                        reduce_token(base, chunk * COMBINE_CHUNK + u)
                    return carry

                chunks = n // COMBINE_CHUNK
                if chunks:
                    lax.fori_loop(0, chunks, one_chunk, jnp.int32(0))
                for i in range(chunks * COMBINE_CHUNK, n):
                    reduce_token(base, i)
                for g in range(pl.cdiv(n, gt)):
                    group = pl.ds(g * gt, gt)
                    out_vm[parity, group] = tile_vm[group].reshape(gt, hidden)
                out_copy(base, parity, n).start()

            if unrolled:
                sizes = [min(tb, t_local - s * tb) for s in range(steps)]
                for s in range(steps):
                    one_step(s, s, sizes[s])
                for s in range(steps):
                    out_copy(s * tb, s, sizes[s]).wait()
                return

            def step_group(sg, carry):
                for parity in range(COMBINE_PARITIES):
                    one_step(sg * COMBINE_PARITIES + parity, parity, tb)
                return carry

            lax.fori_loop(0, steps // COMBINE_PARITIES, step_group, jnp.int32(0))
            for p in range(COMBINE_PARITIES):
                out_copy((steps - COMBINE_PARITIES + p) * tb, p, tb).wait()

        land_scratch = [
            pltpu.VMEM((recv_rows, lane_blocks, lanes), wire_dtype),
            pltpu.VMEM((tb, lane_blocks, lanes), out_dtype),
            pltpu.VMEM((COMBINE_PARITIES, tb, hidden), out_dtype),
            pltpu.SemaphoreType.DMA((nch,)),
            pltpu.SemaphoreType.DMA((COMBINE_PARITIES,)),
        ]
        c = pl.pallas_call(
            kernel,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=3,
                in_specs=[hbm],
                out_specs=hbm,
                scratch_shapes=tuple(land_scratch),
                grid=(),
            ),
            out_shape=jax.ShapeDtypeStruct((t_local, hidden), out_dtype),
            compiler_params=pltpu.CompilerParams(
                vmem_limit_bytes=host.vmem_limit(info), disable_bounds_checks=True
            ),
            name=f"moe_v2_combine_landed_t{t_local}_k{topk}_b{tb}",
        )
        landed_calls[recv_rows] = c
        return c

    def fn(arrivals, pos, coef, routes):
        # The tables flatten TOKEN-major, so a token's topk entries are one
        # contiguous SMEM run and its scalar reads share a single address
        # computation. That is also the order the plan builds them in, so no
        # flatten is a transpose.
        operands = [arrivals]
        for name, table in (("pos", pos), ("coef", coef)):
            if table.shape != (t_local, topk):
                raise ValueError(
                    f"the combine takes a token-major [{t_local}, {topk}] "
                    f"{name} table, got {table.shape}"
                )
        if routes.size != t_local:
            raise ValueError(
                f"the combine takes one route flag per token ({t_local}), "
                f"got {routes.shape}"
            )
        tables = [
            routes.astype(jnp.int32).reshape(-1),
            pos.astype(jnp.int32).reshape(-1),
            coef.astype(jnp.float32).reshape(-1),
        ]
        use = call
        if landed and windowed:
            logger.info_once(
                "MoE combine landed=True reads scalar-prefetched tables, "
                "which do not fit for t_local=%d topk=%d (need %d B > "
                "budget %d B); using the windowed per-row DMA combine for "
                "this shape.",
                t_local,
                topk,
                combine_prefetch_bytes(t_local, topk),
                host.smem_budget(info),
            )
        elif landed:
            use = landed_call(arrivals.shape[0]) or call
        return use(*tables, *operands)

    return fn


_COMBINE_CACHE = {}
_COMBINE_CACHE_LOCK = threading.Lock()


def build_combine_kernel(**kwargs):
    """Memoizing front door; see build_fused_ep_moe_kernel for why."""
    key = tuple(sorted((k, str(v)) for k, v in kwargs.items()))
    fn = _COMBINE_CACHE.get(key)
    if fn is None:
        with _COMBINE_CACHE_LOCK:
            fn = _COMBINE_CACHE.get(key)
            if fn is None:
                fn = _build_combine_kernel(**kwargs)
                _COMBINE_CACHE[key] = fn
    return fn


# The activation-scale slab, built by lookup rather than by scatter.
#
# The slab holds one f32 per slab row: the row scale of the token the row
# computes. The XLA form scatters every routed pair's scale onto its slab row,
# and every shard does that for ALL T * topk pairs, though only the ~1/ep that
# land on it are kept; on a chip whose compiler leaves the scatter on the
# TensorCore, that is the single largest piece of glue around the kernel.
# Once the token-gather table exists, the slab is a lookup through it:
# row r gets scale[token_gather[r]]. A shard's live rows are one contiguous
# range, [0, sum of its experts' rows), so the lookup walks only those -- about
# T * topk / ep rows rather than T * topk pairs -- on the scalar core, with the
# per-token scales resident in SMEM. XLA's own gather costs more than the
# scatter it would replace there, which is why this is a kernel.
SCALE_SLAB_WINDOW = 512
# SMEM the per-token scale table may take: half of the 1 MiB SMEM of every
# current chip, which leaves the rest to the two windows and Mosaic's scalar
# working set. Above it the layer keeps the scatter.
SCALE_SLAB_MAX_TABLE_BYTES = 512 * 1024


def scale_slab_fits(n_tokens, info=None):
    """Whether the lookup form's per-token table fits its SMEM budget.

    The budget is SCALE_SLAB_MAX_TABLE_BYTES, or half of this chip's SMEM
    where that is less, so a chip with a smaller SMEM keeps the scatter
    rather than failing to allocate the table.
    """
    if info is None:
        info = pltpu.get_tpu_info()
    budget = min(SCALE_SLAB_MAX_TABLE_BYTES, info.smem_capacity_bytes // 2)
    return n_tokens * 4 <= budget


def _build_act_scale_slab(*, n_tokens, table_rows, out_rows):
    """The lookup that fills the scale slab; see SCALE_SLAB_WINDOW above.

    Operands: the live row count [1] (scalar prefetch), the token-gather table
    [table_rows] i32, the per-token scale bits [n_tokens] i32 and a zero slab
    [out_rows] i32 that the result aliases, so rows past the live range keep
    the zero the scatter form leaves there. Rows inside the live range that no
    pair landed on (the ROWBLK padding of each run) read token 0's scale where
    the scatter leaves 0; the kernel never commits those rows.
    """
    W = SCALE_SLAB_WINDOW
    if table_rows % W or out_rows % W:
        raise ValueError(
            f"the token-gather table ({table_rows} rows) and the slab "
            f"({out_rows} rows) must be whole {W}-row windows"
        )

    def kernel(
        live_ref, tg_hbm, scale_hbm, zero_hbm, out_hbm, scale_sm, tok_sm, val_sm, sem
    ):
        del zero_hbm  # aliased by out_hbm
        cp = pltpu.make_async_copy(scale_hbm, scale_sm, sem)
        cp.start()
        cp.wait()
        live = live_ref[0]

        def window(i, carry):
            start = pl.multiple_of(i * W, W)
            fetch = pltpu.make_async_copy(tg_hbm.at[pl.ds(start, W)], tok_sm, sem)
            fetch.start()
            fetch.wait()
            n = jnp.minimum(jnp.int32(W), live - start)

            def lookup(j, c):
                val_sm[j] = scale_sm[tok_sm[j]]
                return c

            def clear(j, c):
                val_sm[j] = jnp.int32(0)
                return c

            lax.fori_loop(0, n, lookup, jnp.int32(0))
            lax.fori_loop(n, W, clear, jnp.int32(0))
            store = pltpu.make_async_copy(val_sm, out_hbm.at[pl.ds(start, W)], sem)
            store.start()
            store.wait()
            return carry

        lax.fori_loop(0, pl.cdiv(live, W), window, jnp.int32(0))

    hbm = pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM)
    call = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[hbm, hbm, hbm],
            out_specs=hbm,
            scratch_shapes=(
                pltpu.SMEM((n_tokens,), jnp.int32),
                pltpu.SMEM((W,), jnp.int32),
                pltpu.SMEM((W,), jnp.int32),
                pltpu.SemaphoreType.DMA,
            ),
            grid=(),
        ),
        out_shape=jax.ShapeDtypeStruct((out_rows,), jnp.int32),
        # Operand 3 counts the scalar prefetch: (live, table, scales, zeros).
        input_output_aliases={3: 0},
        compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
        name=f"fused_ep_moe_v2_scale_slab_t{n_tokens}",
    )

    def fn(live_rows, token_gather, scale_bits):
        # Bounds checks are off in this kernel, so the operands are checked
        # here: both are read as int32 words, the windows assume the table's
        # length and the SMEM copy the scales'. A cast would hide a caller
        # passing f32 scales rather than their bits.
        for name, arr, rows in (
            ("token_gather", token_gather, table_rows),
            ("scale_bits", scale_bits, n_tokens),
        ):
            if arr.dtype != jnp.int32 or tuple(arr.shape) != (rows,):
                raise ValueError(
                    f"{name} must be int32[{rows}], got {arr.dtype}{list(arr.shape)}"
                )
        return call(
            live_rows.astype(jnp.int32).reshape(1),
            token_gather,
            scale_bits,
            jnp.zeros((out_rows,), jnp.int32),
        )

    return fn


_SCALE_SLAB_CACHE = {}
_SCALE_SLAB_CACHE_LOCK = threading.Lock()


def build_act_scale_slab(**kwargs):
    """Memoizing front door; see build_fused_ep_moe_kernel for why."""
    key = tuple(sorted((k, str(v)) for k, v in kwargs.items()))
    fn = _SCALE_SLAB_CACHE.get(key)
    if fn is None:
        with _SCALE_SLAB_CACHE_LOCK:
            fn = _SCALE_SLAB_CACHE.get(key)
            if fn is None:
                fn = _build_act_scale_slab(**kwargs)
                _SCALE_SLAB_CACHE[key] = fn
    return fn


# --------------------------------------------------------------------------- #
# Both slab tables by one run copy. Where every shard sends its routed pairs
# already sorted by expert (host.sender_sorted_pairs), each (local expert,
# source) run of the slab is a contiguous stretch of that source's gathered
# pairs, so the token-gather table and the activation-scale slab are the same
# copy of runs out of two gathered streams -- token numbers and scale bits --
# instead of a sort over every routed pair and a lookup per row.
# --------------------------------------------------------------------------- #

# Routed pairs per expert, T * topk / e_total, at or above which the layer
# builds the tables by run copy. The copy visits every (local expert, source)
# run of a shard -- g_local * ep = e_total of them -- one at a time, each in at
# least one 128-lane chunk, so its cost follows e_total. The sort + lookup it
# replaces sorts all T * topk pairs on every shard, so theirs follows T * topk.
# Cutoff calibrated on a single 32-shard, top-10-of-512 MoE shape; other
# shapes have not been evaluated. Because the lookup and the copy's sender
# sort work on a shard's own pairs, ep shifts the crossover point slightly too.
SLAB_RUN_COPY_MIN_PAIRS_PER_EXPERT = 160


def slab_run_copy_pays(n_tokens, topk, *, e_total):
    """Whether a step routes enough pairs per expert for the run copy to pay."""
    return n_tokens * topk >= SLAB_RUN_COPY_MIN_PAIRS_PER_EXPERT * e_total


def _build_slab_run_copy(*, n_streams, src_rows, out_rows, n_runs):
    """Copy `n_runs` runs of int32 out of `n_streams` flat streams at once.

    Operands: per run its source offset, destination offset and length
    (scalar prefetch, [n_runs] each), then the streams as [n_streams,
    src_rows, 128] lane rows. The result is [n_streams, out_rows, 128], zero
    wherever no run lands -- the run padding and everything past the last
    run, exactly what the scatter forms leave. Runs must not overlap at the
    destination; the layer's are disjoint by construction.

    Everything stays in VMEM. A run is copied 128 elements at a time: the
    chunk's elements sit in at most two source lane rows, which one select
    merges into a single row holding them rotated by the source lane; one
    lane rotation then moves them to the destination lane, and a masked
    store writes the one or two destination rows the chunk covers.
    """
    lanes = HIDDEN_LANE_BLOCK
    shift = host.pow2_shift(lanes, "the lane count")
    if src_rows % host.U32_SUBLANE_TILE or out_rows % host.U32_SUBLANE_TILE:
        raise ValueError(
            f"the source ({src_rows}) and destination ({out_rows}) row counts "
            f"must be whole {host.U32_SUBLANE_TILE}-row tiles"
        )

    def kernel(src_off_sm, dst_off_sm, count_sm, src_ref, out_ref):
        sub = host.U32_SUBLANE_TILE
        zero = jnp.zeros((sub, lanes), jnp.int32)

        def clear(i, carry):
            row = pl.multiple_of(i * sub, sub)
            for s in range(n_streams):
                out_ref[s, pl.ds(row, sub), :] = zero
            return carry

        lax.fori_loop(0, out_rows // sub, clear, jnp.int32(0))
        lane = lax.broadcasted_iota(jnp.int32, (1, lanes), 1)

        def copy_run(r, carry):
            length = count_sm[r]
            src0 = src_off_sm[r]
            dst0 = dst_off_sm[r]

            def copy_chunk(c, carry):
                done = c * lanes
                n = jnp.minimum(length - done, lanes)
                src = src0 + done
                dst = dst0 + done
                src_row = jnp.right_shift(src, shift)
                src_lane = src & (lanes - 1)
                dst_row = jnp.right_shift(dst, shift)
                dst_lane = dst & (lanes - 1)
                # The chunk's tail wraps into the next source row only where
                # src_lane > 0, and then only lanes below src_lane are read
                # from it; clamping keeps the last row's read in bounds.
                next_row = jnp.minimum(src_row + 1, src_rows - 1)
                from_next = lane < src_lane
                rotate = (dst_lane - src_lane) & (lanes - 1)
                spill = dst_lane + n - lanes
                in_first = (lane >= dst_lane) & (lane < dst_lane + n)
                in_second = lane < spill
                for s in range(n_streams):
                    merged = jnp.where(
                        from_next,
                        src_ref[s, pl.ds(next_row, 1), :],
                        src_ref[s, pl.ds(src_row, 1), :],
                    )
                    moved = pltpu.roll(merged, rotate, 1)
                    out_ref[s, pl.ds(dst_row, 1), :] = jnp.where(
                        in_first, moved, out_ref[s, pl.ds(dst_row, 1), :]
                    )

                    @pl.when(spill > 0)
                    def _(s=s, moved=moved):
                        out_ref[s, pl.ds(dst_row + 1, 1), :] = jnp.where(
                            in_second, moved, out_ref[s, pl.ds(dst_row + 1, 1), :]
                        )

                return carry

            lax.fori_loop(
                0, jnp.right_shift(length + lanes - 1, shift), copy_chunk, carry
            )
            return carry

        lax.fori_loop(0, n_runs, copy_run, jnp.int32(0))

    vmem = pl.BlockSpec(memory_space=pltpu.MemorySpace.VMEM)
    call = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            in_specs=[vmem],
            out_specs=vmem,
            grid=(),
        ),
        out_shape=jax.ShapeDtypeStruct((n_streams, out_rows, lanes), jnp.int32),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=host.vmem_limit(), disable_bounds_checks=True
        ),
        name=f"fused_ep_moe_v2_slab_runs_r{n_runs}_s{src_rows}_o{out_rows}",
    )

    def fn(src_off, dst_off, count, streams):
        # Bounds checks are off in this kernel, so the operands are checked
        # here rather than cast: the run tables are read as n_runs int32 words
        # and the streams as int32 lane rows, and a cast would hide a caller
        # passing f32 scales rather than their bits.
        for name, arr, shape in (
            ("src_off", src_off, (n_runs,)),
            ("dst_off", dst_off, (n_runs,)),
            ("count", count, (n_runs,)),
            ("streams", streams, (n_streams, src_rows, lanes)),
        ):
            if arr.dtype != jnp.int32 or tuple(arr.shape) != shape:
                raise ValueError(
                    f"{name} must be int32{list(shape)}, "
                    f"got {arr.dtype}{list(arr.shape)}"
                )
        return call(src_off, dst_off, count, streams)

    return fn


_SLAB_RUN_COPY_CACHE = {}
_SLAB_RUN_COPY_CACHE_LOCK = threading.Lock()


def build_slab_run_copy(**kwargs):
    """Memoizing front door; see build_fused_ep_moe_kernel for why."""
    key = tuple(sorted((k, str(v)) for k, v in kwargs.items()))
    fn = _SLAB_RUN_COPY_CACHE.get(key)
    if fn is None:
        with _SLAB_RUN_COPY_CACHE_LOCK:
            fn = _SLAB_RUN_COPY_CACHE.get(key)
            if fn is None:
                fn = _build_slab_run_copy(**kwargs)
                _SLAB_RUN_COPY_CACHE[key] = fn
    return fn
