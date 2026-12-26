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
from vllm_torchtpu.kernels.fused_moe.v2 import host
from vllm_torchtpu.kernels.fused_moe.v2.host import (
    FP4,
    FP8,
    FP8_MAX,
    HIDDEN_LANE_BLOCK,
    OUT_PARITIES,
    PACK4,
    QB4,
    ROWBLK,
)

# The clamped GPT-OSS activation is the grouped-matmul kernel's own tested
# implementation, called here rather than copied.
from vllm_torchtpu.kernels.megablox import scale_pairs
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
# Column pieces the next expert's gate/up slab is refilled in on a visit's
# last tile (`_start_next_gate_up`). Each piece's start orders the slot's reads
# around it, so a start per output chunk cost the tile body ~3% (deviceless
# LLO at 8192 tokens); four cost nothing measurable.
W1_REFILL_PIECES = 4
# How many tile heights the FFN body is emitted at, where it is emitted at
# more than one. A tile runs the smallest rung that covers its live rows, so
# an expert's short tail tile stops computing a full tile_m of rows nothing
# will commit. Every rung is another copy of the body in the program text --
# which is why this is a handful of heights and not one per ROWBLK -- and the
# top rung is always tile_m, so a full tile is unchanged. Overridable per
# process by MOE_FUSED_EP_V2_HEIGHT_RUNGS_OVERRIDE, read at BUILD time.
HEIGHT_RUNGS = 4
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


def tile_height_rungs(tile_m, rows_alloc, g_local, ep, rungs=None):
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

    """
    rungs = rungs or envs.MOE_FUSED_EP_V2_HEIGHT_RUNGS_OVERRIDE or HEIGHT_RUNGS
    step = tile_m // rungs
    if (
        rungs < 2
        or step % ROWBLK
        or step * rungs != tile_m
        or rows_alloc > ep * g_local * tile_m
    ):
        return (tile_m,)
    return tuple(range(step, tile_m + 1, step))


def _row_scale(amax):
    """The row scale and its inverse, with the rows that have no usable one.

    A row whose maximum is zero has nothing to scale by, and a row whose
    maximum is not finite has nothing USEFUL to scale by: the reciprocal of
    an infinite maximum is zero, so every finite value in that row would
    multiply to zero and only the infinity would survive, as a NaN. That
    leaves a plausible-looking mostly-zero row where the row's real content
    was, and sends an infinite scale over the wire for the combine at the
    destination shard to multiply back in. Both cases are answered the same
    way, by the caller zeroing the row whole against `usable`: an obviously
    empty row rather than a quietly wrong one.
    """
    scale = amax.astype(jnp.float32) / FP8_MAX
    usable = jnp.isfinite(scale) & (scale > 0)
    scale = jnp.where(usable, scale, 0.0)
    sinv = jnp.where(usable, 1.0 / jnp.where(usable, scale, 1.0), 0.0)
    return scale, sinv, usable


def rowquant_fp8(x):
    """Per-row dynamic fp8 quant, reducing and applying in bf16."""
    amax = jnp.max(jnp.abs(x), axis=-1, keepdims=True)
    scale, sinv, usable = _row_scale(amax)
    return _quant_apply(x, sinv.astype(x.dtype), usable), scale


def _absmax_rows(x):
    return jnp.max(jnp.abs(x), axis=-1, keepdims=True)


def _quant_apply(x, sinv_native, usable):
    """Quantize a row, or zero it whole where its scale is unusable."""
    return jnp.where(usable, x * sinv_native, jnp.zeros_like(x)).astype(FP8)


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

    An unquantized wire carries the row as it is, against a scale of exactly
    one, which a build on such a wire does not move or read (the kernel's
    `moves_mirror`).
    """
    down_bf16 = wire_down(acc2, mid_scale, w2s=w2s, w2b=w2b).astype(jnp.bfloat16)
    if wire_dtype is FP8:
        return rowquant_fp8(down_bf16)
    rows = tile_m if tile_m is not None else down_bf16.shape[0]
    return down_bf16, jnp.ones((rows, 1), jnp.float32)


def wire_down(acc2, mid_scale, *, w2s=None, w2b=None):
    """The tile's f32 result rows before the wire's element type: the row
    scale, the per-channel weight scale and the down bias of
    `wire_row_and_scale`, in its order."""
    down = acc2 if mid_scale is None else acc2 * mid_scale
    if w2s is not None:
        down = down * w2s
    if w2b is not None:
        down = down + w2b
    return down


def _store_wire_words(out_vm, slot, down, out_words):
    """Stage f32 result rows ``down`` [height, out_words * 2 * 128] as bf16
    wire rows in slot ``slot`` of the word-row staging (`host.out_word_rows`):
    word row w of every row is lane blocks 2w (low half) and 2w + 1 (high
    half), rounded as `astype` rounds, one strided store per pair."""
    height = down.shape[0]
    parities, tile_m = out_vm.shape[:2]
    rows = out_vm.reshape(parities, tile_m * out_words, HIDDEN_LANE_BLOCK)
    lane = HIDDEN_LANE_BLOCK
    for w in range(out_words):
        pair = pltpu.pack_elementwise(
            [
                down[:, 2 * w * lane : (2 * w + 1) * lane],
                down[:, (2 * w + 1) * lane : (2 * w + 2) * lane],
            ],
            packed_dtype=jnp.bfloat16,
        )
        rows[slot, pl.ds(w, height, stride=out_words), :] = pair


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
    mid_scale, mid_sinv, usable = _row_scale(amax)
    sinv_bf16 = mid_sinv.astype(jnp.bfloat16)
    mid_q = jnp.concatenate(
        [_quant_apply(chunk, sinv_bf16, usable) for chunk in mid_chunks], axis=-1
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


def requant_colscale_chunk(rhs_block, scales, n_blocks, n_start, n_end):
    """Columns [n_start, n_end) of a block-scaled four-bit weight as one e4m3
    slab with one scale per column: (w8 [n_blocks * qb, n], col_scale [1, n]),
    w8 * col_scale ~= w * block_scale.

    The grouped-matmul kernel's fp8 x fp8 prefill path
    (`gmm_v2.requantize_fp8_colscale`, bf16 work dtype) re-expresses its
    weights the same way, so a full-depth fp8 matmul scaled once replaces the
    per-block f32 scale-and-accumulate. rhs_block(b, n_start, n_end) returns
    k-block b widened to bf16; scales is the [n_blocks, N] f32 scale ref (or
    array).
    """
    block_scale = scales[:, n_start:n_end]
    col_scale = jnp.max(block_scale, axis=0, keepdims=True) * (
        float(jnp.finfo(FP4).max) / FP8_MAX
    )
    ratio = (block_scale / jnp.where(col_scale == 0, 1.0, col_scale)).astype(
        jnp.bfloat16
    )
    w8 = jnp.concatenate(
        [
            (rhs_block(b, n_start, n_end) * ratio[b : b + 1]).astype(FP8)
            for b in range(n_blocks)
        ],
        axis=0,
    )
    return w8, col_scale


class PackedScaleCols:
    """A [blocks, N / 2] int32 ref of bf16-pair scale words (`scale_pairs`:
    column c < N / 2 is the low half of word c, column c >= N / 2 the high
    half of word c - N / 2) read as the [blocks, N] f32 scales it holds, a
    column range at a time; a range never spans both halves."""

    def __init__(self, words):
        self.words = words
        self.shape = (words.shape[0], 2 * words.shape[-1])

    def __getitem__(self, idx):
        rows, cols = idx
        half = self.words.shape[-1]
        start, stop = cols.start, cols.stop
        if stop <= half:
            return scale_pairs.unpack_half(self.words[rows, start:stop], False)
        if start < half:
            raise ValueError(f"columns [{start}, {stop}) span both scale halves")
        return scale_pairs.unpack_half(
            self.words[rows, start - half : stop - half], True
        )


def expert_ffn_colscale(
    act_q,
    act_scale,
    w1_block,
    w2_block,
    w1s_ref,
    w2s_ref,
    *,
    act_fn="silu",
    w1b=None,
):
    """expert_ffn_blockscale with each output chunk's weight requantized to
    e4m3 per column (`requant_colscale_chunk`): one MXU contraction per
    chunk, the block scales folded into the weight instead of applied to
    every block's partial product. w1s_ref [nb1, 2 * inter] and w2s_ref
    [nb2, hidden] are scale refs (or `PackedScaleCols` of them), read a
    chunk at a time; w1_block and w2_block widen to bf16."""
    n_blocks1, n_blocks2 = w1s_ref.shape[0], w2s_ref.shape[0]
    inter = w1s_ref.shape[-1] // 2
    hidden = w2s_ref.shape[-1]

    def contract(lhs, rhs_block, scales, n_blocks, n_out):
        chunks = []
        for n_start in range(0, n_out, FP4_OUTPUT_CHUNK):
            n_end = min(n_start + FP4_OUTPUT_CHUNK, n_out)
            w8, col_scale = requant_colscale_chunk(
                rhs_block, scales, n_blocks, n_start, n_end
            )
            acc = lax.dot_general(lhs, w8, DN, preferred_element_type=jnp.float32)
            chunks.append(acc * col_scale)
        return jnp.concatenate(chunks, axis=-1)

    acc1 = contract(act_q, w1_block, w1s_ref, n_blocks1, 2 * inter)
    mid_q, mid_scale = _intermediate_rows(
        acc1, act_scale, inter, w1s=None, act_fn=act_fn, w1b=w1b
    )
    acc2 = contract(mid_q, w2_block, w2s_ref, n_blocks2, hidden)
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


def _signal_all(sem, ep):
    """Signal ``sem`` on every shard, this one included."""
    for i in range(ep):
        pl.semaphore_signal(
            sem,
            inc=1,
            device_id=(jnp.int32(i),),
            device_id_type=pl.DeviceIdType.MESH,
        )


def _all_pairs_barrier(ep):
    """Barrier over every shard: transport peers are not only neighbours.

    Two phases on purpose: a build without the tail barrier lets a peer that
    finishes call N early signal the barrier semaphore for call N + 1; the
    second phase keeps that signal from satisfying a slower shard's
    first-phase wait of call N.
    """
    barrier_sem = pltpu.get_barrier_semaphore()
    _signal_all(barrier_sem, ep)
    pl.semaphore_wait(barrier_sem, ep)

    @functools.partial(pl.run_scoped, second=pltpu.SemaphoreType.REGULAR)
    def _(second):
        _signal_all(second, ep)
        pl.semaphore_wait(second, ep)


def _ref_words(ref, what, dtype=jnp.uint32):
    """``ref`` viewed as 32-bit words (``dtype``), for ``what``.

    The ref-level view is a PRIVATE jax method -- Pallas exports
    pltpu.bitcast for values but has no public equivalent for a ref. It
    carries no deprecation entry, so if it moves it fails as a bare
    AttributeError from inside a kernel body. Say what happened instead.
    """
    if not hasattr(ref, "bitcast"):
        raise NotImplementedError(
            f"{what} views a memory ref as 32-bit words through the private "
            f"{type(ref).__name__}.bitcast, which the installed jax "
            f"{jax.__version__} no longer carries; this kernel was built "
            f"against jax {_REF_BITCAST_JAX_VERSION}. There is no public "
            "Pallas equivalent for a ref-level bitcast, so this needs a port "
            "rather than a rename."
        )
    return ref.bitcast(dtype)


def _rows_from_words(lhs_vm, slot, height, words, stride, dtype):
    """Token rows [height, words * 4 * 128] of eight-bit ``dtype`` from slot
    ``slot`` of the word staging (`host.lhs_word_rows`): word row q of every
    token in one strided load, byte b of it lane block 4 * q + b."""
    cols = []
    for q in range(words):
        w = lhs_vm[slot, pl.ds(q, height, stride=stride), :]
        for b in range(host.BYTES_PER_WORD):
            cols.append((jnp.right_shift(w, 8 * b) if b else w).astype(jnp.uint8))
    return lax.bitcast_convert_type(jnp.concatenate(cols, axis=1), dtype)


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
    wire_dtype=None,
    fp4_colscale=False,
    height_rungs=None,
    commit_slab=False,
    packed_scales=False,
    tail_barrier=True,
    presum_rows=False,
    stacked=False,
    scale_row_axis=False,
    relay_tokens=0,
    one_buffer=False,
    visit_ahead=False,
):
    """Build the pallas_call and the function that invokes it. ``wire_dtype``:
    `host.weight_form`'s wire override (None: the format's own wire).
    ``fp4_colscale``: four-bit weights contract through
    `expert_ffn_colscale` rather than `expert_ffn_blockscale`.
    ``height_rungs``: the tile-height rung count (`tile_height_rungs`; None:
    the default). ``commit_slab``: ship every tile through the HBM
    contribution slab even where the build would push from `out_vm`.
    ``packed_scales`` (with ``fp4_colscale``): the block scales come as the
    grouped matmul's bf16-pair words [E, blocks, 1, N / 2] int32
    (`scale_pairs`), staged as they are and widened a chunk at a time where
    they are read, so no f32 copy of the tables is made per call.

    ``tail_barrier=False`` drops the all-pairs barrier after the transport
    drain. Every write a peer makes into this shard during the call is
    counted by an exact wait in the drain (arrival rows, mirror sublanes,
    own-destination hops) and this shard's own sends are drained, so the
    barrier waits for nothing the call still owes. A peer that leaves first
    writes here again only from the next call, whose entry barrier holds it
    until this shard has entered that call too, or from a kernel that opens
    with its own barrier or sits behind an XLA collective; only a caller
    that knows no barrier-less remote-DMA kernel follows may drop it.

    ``presum_rows`` (a slab build on a bf16 word-row wire) adds each tile's
    partner rows (`host.shard_absorb_list`) into their absorbers' staged
    rows before the commit: each partner row is read back from the
    contribution slab, where its expert's earlier visit committed it.

    ``stacked``: the weights and their scale tables come as ``[L, ...]``
    stacks of every layer's (the MK backbone layout,
    layers/adapter/mkb_layout.py) and the invoking function takes this
    layer's row (``layer``, int32[1]), one more scalar prefetch after the
    others: the kernel reads ``ref.at[layer]`` in place, as
    `kernels.stacked` does, so no slice copies a stack.

    ``scale_row_axis`` (with ``fp4_colscale``, f32 scales): the block scales
    keep the grouped matmul's singleton row axis, [E, blocks, 1, N], as the
    bf16-pair words do; the scale copy reads row 0 of it, so the caller
    hands the installed tables over without relaying them out per call.

    ``relay_tokens`` (the step's token count; with ``presum_rows``) pre-sums
    across the chip as well (`host.presum_absorbed`): the rows this shard
    relays go to the sibling core's slab, one row per token past the slab
    (`host.relay_row_base`), from the slab once their tile has committed;
    the sibling waits for them at the head of the visit that adds them,
    per sibling visit (`host.shard_absorb_list`'s counts).

    ``one_buffer``: the activation scale slab and the pre-sum lists come as
    views of `host.shard_slab_scatter_flat`'s one buffer, each read at its
    section (`host.slab_sections`) rather than sliced out of it in front of
    the kernel.

    ``visit_ahead`` (a streamed four-bit build) fetches the next expert's
    scale tables under the current visit (the down table into a second slot,
    `host.down_scale_slots`) and, with mid-tile pushes, pushes a visit's last
    tile from the next visit's first down-slab wait instead of draining it
    at the visit end."""
    if act_fn not in ACT_FNS:
        raise NotImplementedError(
            f"the fused EP MoE kernel fuses {ACT_FNS}; got {act_fn!r}"
        )
    # The kernel fetches lhs rows by index from the ungathered token buffer
    # [tokens, lane blocks, 128], using the token-gather table, and ships
    # results over an all-to-all carrying unweighted rows; it returns
    # (arrival rows, arrival scales f32). The element type of the staging and
    # of the wire is the weight format's, not a literal here.
    form = host.weight_form(weight_format, wire_dtype)
    rhs_packed4 = weight_format == host.WeightFormat.FP4
    if fp4_colscale and not rhs_packed4:
        raise ValueError(f"fp4_colscale takes four-bit weights, not {weight_format!r}")
    if packed_scales and not fp4_colscale:
        raise ValueError("packed_scales needs fp4_colscale")
    if scale_row_axis and (packed_scales or not fp4_colscale):
        raise ValueError("scale_row_axis takes f32 scales with fp4_colscale")
    # The scale tables' singleton row axis, read at row 0 by the scale copy.
    scale_rows = packed_scales or scale_row_axis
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
    # Eight-bit rows are staged as 32-bit word rows (`host.lhs_word_rows`).
    word_rows = host.lhs_word_rows(hidden, form.act_dtype)
    # A bf16 wire is staged and moved as 32-bit word rows (`host.out_word_rows`).
    out_words = host.out_word_rows(hidden, form.wire_dtype)
    if presum_rows and out_words is None:
        raise ValueError(
            "presum_rows adds partner rows as bf16 word rows "
            f"(`host.out_word_rows`), which hidden {hidden} on a "
            f"{jnp.dtype(form.wire_dtype).name} wire does not take"
        )
    has_scales = form.has_scales
    has_act_scale = form.quantized_activations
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
        wire_dtype=wire_dtype,
        packed_scales=packed_scales,
        presum_rows=presum_rows,
        visit_ahead=visit_ahead,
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

    # Whether each expert's weights are waited by the block that first reads
    # it rather than waiting at the beginning of each expert's visit.
    # fp4, fp8 expert FFN are running different code paths. This flag can
    # be activated only for fp4 expert FFN now. But the idea should be
    # applicable to fp8 expert FFN as well.
    streams_weights = rhs_packed4
    # Whether issue async copy the NEXT expert's weights as soon as we finish
    # reading the current expert's weights, instead of at the beginning of the
    # next expert's visit.
    #
    # The overlap is free in VMEM, because the next start writes the slot its
    # reader has just finished with: for example gate/up is dead from the
    # last gate/up block of an expert's last tile, which is overlapped with
    # a whole down matmul plus an epilogue.
    starts_next_weights = streams_weights and not prefetches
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
    rung_count = height_rungs
    height_rungs = tile_height_rungs(
        tile_m, ragged_rows_alloc, g_local, ep, rungs=rung_count
    )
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
    #
    # `commit_slab` keeps the slab where the wire is the longer of the two:
    # pushing from `out_vm` then stalls every tile on the send that last
    # held its staging slot.
    push_from_vmem = ragged_rows_alloc <= ep * g_local * tile_m and not commit_slab
    if presum_rows and push_from_vmem:
        raise ValueError(
            "presum_rows reads partner rows back from the contribution slab: "
            "it takes commit_slab"
        )
    relays = relay_tokens > 0
    if relays and not (presum_rows and streams_weights and ep % 2 == 0):
        raise ValueError(
            "relay_tokens pre-sums across a chip's two cores on top of "
            "presum_rows, sends a tile's relays once the next tile's down-slab "
            "wait has landed its commits (a streamed four-bit build) and pairs "
            f"shards 2c and 2c + 1; got presum_rows={presum_rows}, "
            f"weight_format={weight_format!r}, ep={ep}"
        )
    # A slab build pushes tile t - 1 from the slab at tile t's down-slab wait
    # (`tile_body`), a barrier the streamed body already has, rather than at
    # tile t + 1's head: by then the commit has long landed, and the wire
    # gets the rows most of a tile sooner. Only a streamed body has that wait.
    pushes_mid_tile = not push_from_vmem and streams_weights
    presum_chunk = host.PRESUM_ROWS_PER_CHUNK
    presum_lmax = host.presum_list_rows(ragged_rows_alloc) if presum_rows else 0
    relay_lmax = host.relay_list_rows(relay_tokens)
    relay_base = host.relay_row_base(ragged_rows_alloc)
    # Where each table starts in the operand that carries it: 0, or its
    # section of the one slab-scatter buffer.
    scale_row0 = words_at = relay_at = 0
    if one_buffer:
        scale_at, words_at = host.slab_sections(
            ragged_rows_alloc, form.quantized_activations
        )
        scale_row0 = 0 if scale_at is None else scale_at // HIDDEN_LANE_BLOCK
        relay_at = words_at + 2 * presum_lmax
    # An unquantized wire's scale mirror only carries ones (wire_row_and_scale),
    # so such a build moves no mirror and its combine applies no row scale.
    moves_mirror = jnp.dtype(form.wire_dtype) != jnp.dtype(host.BF16)
    # With mid-tile pushes a visit's last tile is pushed like any other, at
    # the next tile's down-slab wait -- the next VISIT's first tile -- instead
    # of a visit-end drain of its commits in front of the next visit: by
    # then the commit has landed. The carry names the held tile's expert and
    # slab block, and a pre-sum tile reads its partner rows (which may be in
    # that tile) only from the same wait on. Mirror builds keep the drain.
    defers_visit_drain = visit_ahead and pushes_mid_tile and not moves_mirror
    # A deferred last tile relays during the next tile: with no lead both
    # cores could wait at one tile head for what the other sends inside it.
    assert not (relays and defers_visit_drain) or host.RELAY_LEAD_TILES >= 1
    ls_window_rows = host.act_scale_window_rows(tile_m)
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
        # absorb_n_sm[0]: how many entries the pre-sum list holds; with relays
        # [1] the relay list's length, then per sibling visit its end tile
        # ([2:2 + G]) and the rows it relays here ([2 + G:]).
        absorb_n_sm = next(it) if presum_rows else None
        # layer_sm[0]: the stacks' row this layer reads (`stacked`).
        layer_sm = next(it) if stacked else None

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
        if word_rows is not None:
            # [tokens, lane blocks / 4, 128] words: the same bytes.
            lhs_hbm = _ref_words(lhs_hbm, "the token-row word staging")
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
        absorb_words_hbm = next(it) if presum_rows else None
        absorb_ratio_hbm = next(it) if presum_rows else None
        if stacked:
            # This layer's row of each stack, before any view of it (the
            # order the grouped matmul's stacked weights take, gmm_v2).
            row = layer_sm[0]
            w1_hbm, w2_hbm = w1_hbm.at[row], w2_hbm.at[row]
            if has_scales:
                w1s_hbm, w2s_hbm = w1s_hbm.at[row], w2s_hbm.at[row]
        if one_buffer and ls_hbm is not None:
            # The slab-scatter buffer is i32 and the scale slab f32 bits: an
            # f32 view XLA would materialize as a copy. (The ratios stage as
            # i32 words, `ratio_of`.)
            ls_hbm = _ref_words(ls_hbm, "the scale slab's f32 view", jnp.float32)
        relay_words_hbm = next(it) if relays else None
        relay_tok_hbm = next(it) if relays else None
        if rhs_packed4:
            # Packed-u32 weight stream: the four-bit [G, K, N] refs viewed as
            # [G, K//8, N] uint32, so the DMA moves half the bytes.
            w1_hbm = _ref_words(w1_hbm, "the four-bit weight stream")
            w2_hbm = _ref_words(w2_hbm, "the four-bit weight stream")
        recv_hbm = next(it)
        rscl_hbm = next(it)
        # A `push_from_vmem` build writes neither of these: they stay operands
        # for their row geometry, which the send waits count bytes against.
        contrib_hbm = next(it)
        if out_words is not None:
            # The word-row view of the wire rows `out_vm` stages: same bytes.
            recv_hbm = _ref_words(recv_hbm, "the wire-row word staging")
            contrib_hbm = _ref_words(contrib_hbm, "the wire-row word staging")
        cscl_hbm = next(it)
        # Two independent refs (rather than a leading slot dimension) let the
        # scalar core branch once per activation tile and then use static SMEM
        # indexing for all of that tile's token rows.
        token_gather_sm0, token_gather_sm1 = (next(it) for _ in range(2))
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
        oscl_vm = next(it)  # [parities, tile blocks, ROWBLK] f32
        pbuf_vm = next(it) if presum_rows else None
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
            mehop_scl_sem = None
        else:
            commit_sems, send_sem, recv_sem = (next(it) for _ in range(3))
            (commit_scl_sems, send_scl_sem, recv_scl_sem) = (next(it) for _ in range(3))
            # Never cp_sem: its start+wait users must not consume these.
            mehop_scl_sem = next(it)
        if presum_rows:
            absorb_words_sm, absorb_ratio_sm, cursor_sm, list_sem, part_sem = (
                next(it) for _ in range(5)
            )
            n_absorb = absorb_n_sm[0]
            # The list entry the next tile's run starts at.
            cursor_sm[0] = jnp.int32(0)
        if relays:
            relay_words_sm, relay_tok_sm, relay_list_sem, relay_send_sem, relay_sems = (
                next(it) for _ in range(5)
            )
            n_relay = absorb_n_sm[1]
            # The next relay to send, and the next sibling visit to wait for.
            cursor_sm[1] = jnp.int32(0)
            cursor_sm[2] = jnp.int32(0)
        entry_sem = next(it)  # the entry barrier's second phase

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

        def w1s_copy(expert, slot):
            assert w1s_hbm is not None
            src = w1s_hbm.at[expert, :, 0] if scale_rows else w1s_hbm.at[expert]
            return _slot_copy(src, w1s_vm, w1s_sems, slot)

        def w2s_copy(expert, slot):
            assert w2s_hbm is not None
            src = w2s_hbm.at[expert, :, 0] if scale_rows else w2s_hbm.at[expert]
            return _slot_copy(src, w2s_vm, w2s_sems, slot)

        def _refill_gate_up_scales(visit_i, slot, last_tile):
            """Start the NEXT expert's gate/up scale table on a visit's last
            tile at its down slab's wait, past the last read of this
            expert's, so it lands under the down matmul instead of queueing
            behind the down slab for the next visit's head. (At a barrier
            the body already has: a DMA start among the gate/up chunks
            orders the slot's reads around it, +10% of the tile in the
            deviceless LLO.)"""
            if not has_scales:
                return

            @pl.when(jnp.logical_and(last_tile, visit_i + 1 < n_visit))
            def _():
                w1s_copy(visit_sm[visit_i + 1], slot).start(
                    priority=WEIGHT_DMA_PRIORITY
                )

        def weight_starts(expert, slot):
            """Start every buffer slot `slot` holds for `expert`.

            In the order the body consumes them, which is also the order a
            single DMA queue will retire them -- WEIGHT_DMA_PRIORITY selects
            a queue, it does not reorder within one. The scale tables go
            first: they are half a megabyte and the first contraction block
            needs them, so they are all a streamed visit's head waits for.
            """
            if has_scales:
                w1s_copy(expert, slot).start(priority=WEIGHT_DMA_PRIORITY)
                w2s_copy(expert, slot).start(priority=WEIGHT_DMA_PRIORITY)
            w1_copy(expert, slot).start(priority=WEIGHT_DMA_PRIORITY)
            w2_copy(expert, slot).start(priority=WEIGHT_DMA_PRIORITY)

        def weight_waits(expert, slot, down_scale_slot):
            """Wait for what the expert's first block needs.

            A streamed slab is not waited for here: the gate/up slab's wait
            sits at its first tile's head and the down slab's in the block
            that first reads it, where the wire has had longest to deliver,
            so this head waits for the scale tables alone. Every other format
            takes the slab in one matmul and keeps the whole-slab head wait.
            """
            if not streams_weights:
                w1_copy(expert, slot).wait()
                w2_copy(expert, slot).wait()
            if has_scales:
                w1s_copy(expert, slot).wait()
                w2s_copy(expert, down_scale_slot).wait()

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
                # Every later visit has its weights started by the one before;
                # the first's go out here, ahead of the entry barrier and the
                # first tile's priming, rather than at that visit's head.

                @pl.when(n_visit > 0)
                def _():
                    weight_starts(visit_sm[0], 0)

        prologue()
        # The entry barrier (`_all_pairs_barrier`'s two phases) is spread out
        # rather than waited here: it only has to hold this shard's first
        # write until every peer has entered the call, and nothing is written
        # before the first tile's compute ends. Phase one is signalled now and
        # waited once the first tile is primed (`entry_phase_two`), phase two
        # waited after the first tile's compute (`entry_done`): each a round
        # trip after its signal, under work that was serial behind them.
        barrier_sem = pltpu.get_barrier_semaphore()
        _signal_all(barrier_sem, ep)

        def entry_phase_two():
            pl.semaphore_wait(barrier_sem, ep)
            _signal_all(entry_sem, ep)

        def entry_done():
            pl.semaphore_wait(entry_sem, ep)

        def _start_next_gate_up(visit_i, slot, last_tile):
            """`(n_start, n_end) -> ()`: start the NEXT expert's gate/up
            columns [n_start, n_end), called from the reader of the block
            that retires this expert's copy of them.

            The reader is where the start belongs: it is the only place that
            knows which columns have just been read for the last time. A
            later tile of this expert would still be reading the slab, so
            only the last tile starts the next one. The slab goes out in
            W1_REFILL_PIECES column pieces, each as soon as its last output
            chunk is contracted, so most of it streams in under the rest of
            this tile instead of starting behind its last chunk; that is what
            lets the next visit wait for it at its first tile's head. The
            pieces signal the slab's semaphore, which counts bytes: that one
            whole-slab wait is exact.
            """

            n_cols, lane = 2 * inter, HIDDEN_LANE_BLOCK
            cuts = {
                n_cols * p // W1_REFILL_PIECES // lane * lane
                for p in range(W1_REFILL_PIECES)
            }
            edges = sorted(cuts | {n_cols})
            pending = list(zip(edges[:-1], edges[1:]))
            retired = set()

            def start(n_start, n_end):
                # Trace-time bookkeeping: the chunk loop is unrolled, so a
                # piece goes out right behind the read of its last chunk,
                # whatever order the chunks are contracted in.
                retired.update(range(n_start, n_end))
                for lo, hi in [p for p in pending if retired.issuperset(range(*p))]:
                    pending.remove((lo, hi))
                    issue(lo, hi)

            def issue(lo, hi):
                @pl.when(jnp.logical_and(last_tile, visit_i + 1 < n_visit))
                def _():
                    cols = pl.ds(lo, hi - lo)
                    pltpu.make_async_copy(
                        w1_hbm.at[visit_sm[visit_i + 1], :, cols],
                        w1_vm.at[slot, :, cols],
                        w1_sems.at[slot],
                    ).start(priority=WEIGHT_DMA_PRIORITY)

            return start

        def _slab_waiter(expert, slot, first_tile, at_down=None):
            """`(copy, block) -> ()`: land the slab that block `block` opens,
            on the expert's first tile.

            A streamed visit owes each slab exactly one wait: the down slab's
            at block 0 of its matmul group, where the wire has had the longest
            to deliver it and no accumulation is in flight; the gate/up slab's
            at the tile head (`compute_tile`). Only the first tile owes
            anything: a later tile of the same expert reads a slab that is
            already whole, which is why the wait is predicated rather than
            issued per tile. A predicated wait is still a scheduling barrier
            on every tile, which is why where it sits matters. `at_down`
            runs right behind the down slab's wait, on every tile, so it
            shares that barrier rather than adding one.
            """

            def wait(copy, block):
                if block:
                    return

                @pl.when(first_tile)
                def _():
                    copy(expert, slot).wait()

                if at_down is not None and copy is w2_copy:
                    at_down()

            return wait

        def _fp4_block_readers(slot, wait_slab=None, slab_retired=None, widen_to=FP8):
            """(w1_block, w2_block) fp4 block readers at weight slot `slot`.

            The one genuinely fp4 place in the kernel: everything around it
            is four-bit generic, and these two lines are where the packed
            words are read as fp4 (e2m1) rather than as some other four-bit
            element type.

            `wait_slab` is where the streamed down slab is landed (the
            gate/up slab is waited at the tile head, `compute_tile`) and
            `slab_retired(n_start, n_end)` fires at the last read of each
            gate/up output chunk's columns: the reader is the one place that
            knows which block is about to be contracted.
            """
            # Each widens one k-block: u32 [qb/8, N] -> fp4 [qb, N] -> fp8.
            packed_rows = rhs_qb // PACK4

            def w1_block(b, n_start, n_end):
                # N.B. b is the contraction-block index.
                block = pltpu.bitcast(
                    w1_vm[
                        slot,
                        pl.ds(b * packed_rows, packed_rows),
                        pl.ds(n_start, n_end - n_start),
                    ],
                    FP4,
                ).astype(widen_to)
                # slab_retired starts the next expert's copy of these columns
                # into the same VMEM slot. That is only safe after their last
                # read, which the last contraction block is.
                if slab_retired is not None and b == hidden // rhs_qb - 1:
                    slab_retired(n_start, n_end)
                return block

            def w2_block(b, n_start, n_end):
                if wait_slab is not None and n_start == 0:
                    wait_slab(w2_copy, b)
                return pltpu.bitcast(
                    w2_vm[
                        slot,
                        pl.ds(b * packed_rows, packed_rows),
                        pl.ds(n_start, n_end - n_start),
                    ],
                    FP4,
                ).astype(widen_to)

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

        def lhs_row(slot, row):
            """Where staged token row `row` of slot `slot` lands."""
            if word_rows is None:
                return lhs_vm.at[slot, row]
            words, stride = word_rows
            return lhs_vm.at[slot, pl.ds(pl.multiple_of(row * stride, stride), words)]

        def lhs_issue_tile(
            row_base, live_blocks, slot, gather_slot, gather_offset, active=True
        ):
            """Issue one tile's activations using a resident index window,
            when ``active``.

            Straight-line, predicated starts rather than a loop: a loop is a
            block of its own, so the row starts would run alone; unrolled,
            `compute_tile` emits the next tile's inside the tile body, where
            they issue under the matmul stream."""
            # Every index first: the window reads are in bounds for any
            # live count (`host.token_gather_window_rows`), and read ahead of
            # the starts they do not wait behind them.
            tokens = [
                jnp.where(
                    gather_slot == 0,
                    token_gather_sm0[gather_offset + row],
                    token_gather_sm1[gather_offset + row],
                )
                for row in range(tile_m)
            ]
            for i in range(tile_blocks):

                @pl.when(jnp.logical_and(active, i < live_blocks))
                def _(i=i):
                    for r in range(ROWBLK):
                        pltpu.make_async_copy(
                            lhs_hbm.at[tokens[i * ROWBLK + r]],
                            lhs_row(slot, i * ROWBLK + r),
                            lhs_sems.at[slot],
                        ).start()

            if has_act_scale:
                # ls rides along on the same sem. The slab is the dense
                # lane-block view of one f32 per row, so a tile's window is
                # the sublanes its rows fall in, not a row range.
                assert ls_hbm is not None and ls_vm is not None

                @pl.when(active)
                def _():
                    pltpu.make_async_copy(
                        ls_hbm.at[
                            pl.ds(
                                scale_row0 + row_base // HIDDEN_LANE_BLOCK,
                                ls_window_rows,
                            )
                        ],
                        ls_vm.at[slot],
                        lhs_sems.at[slot],
                    ).start()

        def lhs_ready_tile(live_rows, slot):
            """Wait the token rows and the scale window of one tile."""
            # Sems count bytes, so the split wait is exact under any landing
            # order.
            if word_rows is None:
                rows = lhs_vm.at[slot, pl.ds(0, live_rows)]
            else:
                # live_rows token rows' worth of words: a whole number of
                # sublane tiles, as live_rows is of ROWBLK (`lhs_word_rows`).
                n = pl.multiple_of(live_rows * word_rows[0], host.U32_SUBLANE_TILE)
                rows = lhs_vm.at[slot, pl.ds(0, n)]
            pltpu.make_async_copy(rows, rows, lhs_sems.at[slot]).wait()
            if has_act_scale:
                assert ls_vm is not None
                pltpu.make_async_copy(
                    ls_vm.at[slot], ls_vm.at[slot], lhs_sems.at[slot]
                ).wait()

        def _mirror_base(e):
            """Sublane expert e's tiles start at in the contribution mirror.

            The tile its slab rows start in, plus two sublanes of slack per
            expert. `host.contrib_mirror_rows` sizes the mirror for that
            slack, and two is enough because ceil(rows / tile_m) is at most
            (rows >> shift) + 1 while the next expert's base is at least
            that much further on.
            """
            return jnp.right_shift(expert_base_sm[e], tile_shift) + 2 * e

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
            if moves_mirror:
                _rows_wait(commit_scl_sems.at[parity], cscl_hbm, 1)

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

            @pl.when(jnp.logical_and(moves_mirror, subs > 0))
            def _():
                _rows_wait(send_scl_sems.at[parity], cscl_hbm, subs)

        def prime_expert(e, lhs_slot, wslot):
            """Prime the first visited expert ``e``'s first activation tile.

            ``wslot`` is the scalar-memory slot its group-zero index window
            lives in. Every later visit's first tile and windows go out under
            the visit before it (`tile_body`).
            """
            rows = expert_rows_sm[e]
            slab_base = expert_base_sm[e]

            issue_gather_window(slab_base, wslot)
            wait_gather_window(slab_base, wslot)
            _, shift = gather_dma_coords(slab_base)
            lhs_issue_tile(
                slab_base, jnp.minimum(rows, tile_m) // ROWBLK, lhs_slot, wslot, shift
            )

            # Keep group one in flight while tile zero computes. Later group
            # boundaries refill the just-retired alternate slot in the same
            # way, so at most two fixed windows are ever resident.
            @pl.when(rows > gather_payload_rows)
            def _():
                issue_gather_window(
                    slab_base + gather_payload_rows, jnp.int32(1) - wslot
                )

        def unrolled_loop(count, body, carry, unroll=4):
            """`lax.fori_loop(0, count, body, carry)` over a traced count, its
            body emitted `unroll` times a step so one entry's loads overlap
            the previous one's arithmetic; the remainder runs singly."""

            def step(i, c):
                for u in range(unroll):
                    c = body(i * unroll + u, c)
                return c

            main = count // unroll
            carry = lax.fori_loop(0, main, step, carry)
            return lax.fori_loop(main * unroll, count, body, carry)

        def ratio_of(entry):
            """A pre-sum ratio, f32, from its list entry."""
            return lax.bitcast_convert_type(entry, jnp.float32) if one_buffer else entry

        def section(ref, at, rows):
            """``rows`` entries of ``ref`` from ``at``; the whole ref where the
            table is its own operand."""
            return ref.at[pl.ds(at, rows)] if one_buffer else ref

        def absorb_list_copies():
            """The pre-sum list's two HBM -> SMEM copies, whole length."""
            return [
                pltpu.make_async_copy(section(src, at, presum_lmax), dst, list_sem)
                for src, at, dst in (
                    (absorb_words_hbm, words_at, absorb_words_sm),
                    (absorb_ratio_hbm, words_at + presum_lmax, absorb_ratio_sm),
                )
            ]

        def relay_list_copies():
            """The relay list's two HBM -> SMEM copies, whole length."""
            return [
                pltpu.make_async_copy(section(src, at, relay_lmax), dst, relay_list_sem)
                for src, at, dst in (
                    (relay_words_hbm, relay_at, relay_words_sm),
                    (relay_tok_hbm, relay_at + relay_lmax, relay_tok_sm),
                )
            ]

        def send_relays(row_lo, row_hi, visit_i):
            """Send the relays of slab rows [row_lo, row_hi), committed and
            landed, to the sibling core: each on the semaphore of the visit
            it is sent from, which the sibling's head waits count."""

            def in_range(j):
                row = relay_words_sm[jnp.minimum(j, relay_lmax - 1)] & 0xFFFF
                return jnp.logical_and(
                    j < n_relay, jnp.logical_and(row >= row_lo, row < row_hi)
                )

            def one(j):
                src = lax.shift_right_logical(relay_words_sm[j], 16)
                pltpu.make_async_remote_copy(
                    src_ref=contrib_hbm.at[pl.ds(src, 1)],
                    dst_ref=contrib_hbm.at[pl.ds(relay_base + relay_tok_sm[j], 1)],
                    send_sem=relay_send_sem,
                    recv_sem=relay_sems.at[visit_i],
                    device_id=(jnp.bitwise_xor(me, 1),),
                    device_id_type=pl.DeviceIdType.MESH,
                ).start()
                return j + 1

            cursor_sm[1] = lax.while_loop(in_range, one, cursor_sm[1])

        def wait_relays(upto):
            """Wait out every sibling visit that ends by tile `upto`: its
            relays are what the visits from here on add."""

            def due(u):
                end = absorb_n_sm[2 + jnp.minimum(u, g_local - 1)]
                return jnp.logical_and(u < g_local, end <= upto)

            def one(u):
                rows = absorb_n_sm[2 + g_local + u]

                @pl.when(rows > 0)
                def _():
                    _rows_wait(relay_sems.at[u], contrib_hbm, rows)

                return u + 1

            cursor_sm[2] = lax.while_loop(due, one, cursor_sm[2])

        def issue_partners(start, count):
            """Stage list entries [start, start + count) 's partner rows."""

            def one(j, carry):
                # The high half of the word, unsigned: a row past 2**15 sets
                # its sign bit.
                row = lax.shift_right_logical(absorb_words_sm[start + j], 16)
                pltpu.make_async_copy(
                    contrib_hbm.at[pl.ds(row, 1)], pbuf_vm.at[pl.ds(j, 1)], part_sem
                ).start()
                return carry

            unrolled_loop(count, one, jnp.int32(0))

        def add_partners(parity, row_base, start, count):
            """Add the staged partner rows of entries [start, start + count),
            each times its weight ratio, into its absorber's bf16 word row in
            the tile starting at slab row `row_base`. A word's low and high
            halves widen exactly to f32; an absorber's entries are adjacent,
            so its row is read at its first and summed in f32, and the store
            its last entry makes holds the sum rounded back once (as
            `_store_wire_words` rounds) -- per chunk, where a group
            straddles one."""
            hi_mask = jnp.uint32(0xFFFF0000)

            def halves(x):
                return (
                    lax.bitcast_convert_type(jnp.left_shift(x, 16), jnp.float32),
                    lax.bitcast_convert_type(x & hi_mask, jnp.float32),
                )

            def absorber_row(j):
                return absorb_words_sm[start + j] & 0xFFFF

            def one(j, acc):
                row = absorber_row(j)
                prev = absorber_row(jnp.maximum(j - 1, 0))
                first = jnp.logical_or(j == 0, prev != row)
                ratio = ratio_of(absorb_ratio_sm[start + j])
                own_lo, own_hi = halves(out_vm[parity, row - row_base])
                part_lo, part_hi = halves(pbuf_vm[j])
                acc_lo = jnp.where(first, own_lo, acc[0]) + ratio * part_lo
                acc_hi = jnp.where(first, own_hi, acc[1]) + ratio * part_hi
                # Stored at every entry, so no branch; the group's last store
                # is the one that stays.
                out_vm[parity, row - row_base] = pltpu.pack_elementwise(
                    [acc_lo, acc_hi], packed_dtype=jnp.bfloat16
                )
                return acc_lo, acc_hi

            words = out_vm.shape[2:]
            zero = jnp.zeros(words, jnp.float32)
            unrolled_loop(count, one, (zero, zero))

        def tiles_of(e):
            """How many tile_m-row tiles expert e's slab rows take."""
            return -(-expert_rows_sm[e] // tile_m)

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
            if not prefetches and not starts_next_weights:
                # No runway: nobody started this visit's weights, so it
                # starts them itself and waits on the two lines below.
                # Refilling the one slot cannot race the previous visit's
                # reads of it, because those reads feed accumulators whose
                # results are stored into out_vm inside the tile loop -- so
                # they have all retired by the loop's back edge, which is
                # before this.
                weight_starts(e, slot)
            # The down scales' own slot (`host.down_scale_slots`): a
            # visit-ahead streamed build alternates two by visit and starts
            # the next expert's here; the others stage them with the slab.
            two_down_scale_slots = (
                has_scales
                and host.down_scale_slots(nbuf, weight_format, visit_ahead) != nbuf
            )
            # The visit end no longer starts the next down scales where a
            # second slot starts them here (`starts_next_weights`).
            assert two_down_scale_slots == (
                has_scales and starts_next_weights and visit_ahead
            )
            down_scale_slot = (
                lax.rem(visit_i, jnp.int32(2)) if two_down_scale_slots else slot
            )
            weight_waits(e, slot, down_scale_slot)
            if two_down_scale_slots:

                @pl.when(visit_i + 1 < n_visit)
                def _():
                    w2s_copy(visit_sm[visit_i + 1], 1 - down_scale_slot).start(
                        priority=WEIGHT_DMA_PRIORITY
                    )

            if presum_rows:
                # The first visit holds no absorber (an absorber is visited
                # after its partners), so the list has had a visit to land.
                @pl.when(jnp.logical_and(visit_i == 1, n_absorb > 0))
                def _():
                    for copy in absorb_list_copies():
                        copy.wait()

            if relays:
                # This visit adds relays only from sibling visits that end
                # `host.RELAY_LEAD_TILES` ahead of its first tile, which the
                # wait table's tile counts include (`host.presum_absorbed`).
                wait_relays(carry[0])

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
            n_tiles = tiles_of(e)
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
                    # This shard's own run needs no slab: it is committed
                    # straight to its arrival rows, which a copy from the
                    # slab would otherwise move a second time.
                    is_me = jnp.int32(d) == me
                    dst_block = jnp.where(
                        is_me, push_dst_sm[e, d], contrib_off_sm[e, d]
                    ) + (lo - run_start)
                    for dst_hbm, here in (
                        (contrib_hbm, jnp.logical_not(is_me)),
                        (recv_hbm, is_me),
                    ):

                        @pl.when(_and_nonempty(here, overlap))
                        def _(
                            src_block=src_block,
                            dst_block=dst_block,
                            overlap=overlap,
                            parity=parity,
                            dst_hbm=dst_hbm,
                        ):
                            pltpu.make_async_copy(
                                out_vm.at[
                                    parity, pl.ds(src_block * ROWBLK, overlap * ROWBLK)
                                ],
                                dst_hbm.at[pl.ds(dst_block * ROWBLK, overlap * ROWBLK)],
                                commit_sems.at[parity],
                            ).start()

                # The tile's scales are one sublane wherever its rows
                # went, so they commit once, outside the per-dest loop.
                if moves_mirror:
                    pltpu.make_async_copy(
                        oscl_vm.at[parity],
                        cscl_hbm.at[pl.ds(_mirror_base(e) + t, 1)],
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
                    # One sublane per tile a run spans, at the destination
                    # base that run's own arrival rows give it.
                    dst_sub = (
                        jnp.right_shift(push_dst_sm[e, d], tile_block_shift)
                        + 2 * (me * g_local + e)
                        + t
                        - jnp.right_shift(run_start, tile_block_shift)
                    )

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

                    if moves_mirror:

                        @pl.when(_and_nonempty(jnp.logical_not(is_me), overlap))
                        def _(dst_sub=dst_sub, parity=parity, d=d):
                            pltpu.make_async_remote_copy(
                                src_ref=oscl_vm.at[parity],
                                dst_ref=rscl_hbm.at[pl.ds(dst_sub, 1)],
                                send_sem=send_scl_sems.at[parity],
                                recv_sem=recv_scl_sem,
                                device_id=(jnp.int32(d),),
                                device_id_type=pl.DeviceIdType.MESH,
                            ).start()

                        @pl.when(_and_nonempty(is_me, overlap))
                        def _(dst_sub=dst_sub, parity=parity):
                            pltpu.make_async_copy(
                                oscl_vm.at[parity],
                                rscl_hbm.at[pl.ds(dst_sub, 1)],
                                send_scl_sems.at[parity],
                            ).start()

                    rows_out = rows_out + jnp.where(is_me, overlap * ROWBLK, true_here)
                    subs_out = subs_out + jnp.where(overlap > 0, 1, 0)
                return rows_out, subs_out

            def tile_body(t, carried):
                """Compute tile t, stage it for the wire and ship it."""
                tile_count = carried[0]
                row_base = slab_base + t * tile_m
                live_rows = jnp.minimum(rows - t * tile_m, tile_m)
                live_blocks = live_rows // ROWBLK
                tile_block_base = t * tile_blocks  # expert-local block base
                parity = lax.rem(tile_count, jnp.int32(OUT_PARITIES))

                # out_vm[parity] reuse guard. Predicated on the outstanding
                # count rather than on the tile count, because the drain
                # zeroes them.
                if push_from_vmem:
                    wait_shipped(
                        parity,
                        jnp.where(parity == 0, carried[1], carried[2]),
                        jnp.where(parity == 0, carried[3], carried[4]),
                    )
                elif not pushes_mid_tile:
                    # (With mid-tile pushes tile t - 1 has already waited and
                    # pushed what this parity held: `push_prev`.)
                    pending = jnp.where(parity == 0, carried[1], carried[2])

                    @pl.when(pending > 0)
                    def _():
                        wait_commits(parity, pending)
                        # What this parity held is tile t - 2 of this
                        # visit (a visit's end zeroes the counts), now in
                        # the slab: ship its rows now rather than at the
                        # visit's end, so a long visit feeds the wire as it
                        # goes instead of leaving it idle until its last
                        # tile.
                        base = (t - 2) * tile_blocks
                        push_rows(e, base, base + pending)

                # Wait this tile's stream, then issue tile t+1's into the other
                # slot before compute, so the fetch runs under the MXU window.
                lhs_ready_tile(live_rows, parity)
                other_parity = jnp.int32(1) - parity

                def push_prev():
                    """Push the previous tile, which the other parity holds,
                    from the slab once its commits have landed: tile t - 1 of
                    this visit, or (`defers_visit_drain`) the last tile of
                    the visit before; nothing where the counts are zero (a
                    drained visit end, the call's first tile)."""
                    prev = jnp.where(parity == 0, carried[2], carried[1])

                    @pl.when(prev > 0)
                    def _():
                        wait_commits(other_parity, prev)
                        if defers_visit_drain:
                            held_e, base = carried[3], carried[4]
                        else:
                            held_e, base = e, (t - 1) * tile_blocks
                        push_rows(held_e, base, base + prev)

                has_next = t + 1 < n_tiles
                next_t = t + 1
                next_group = next_t // gather_tiles
                next_within = lax.rem(next_t, jnp.int32(gather_tiles))
                next_group_slot = lax.rem(wslot + next_group, jnp.int32(2))
                next_group_base = slab_base + next_group * gather_payload_rows
                # The next visit's first tile is this visit's last tile's
                # "next tile": its rows go out under this tile's matmuls,
                # exactly as a tile of the same visit's do.
                has_next_visit = visit_i + 1 < n_visit
                to_next_visit = jnp.logical_and(t + 1 == n_tiles, has_next_visit)
                nxt = visit_sm[jnp.minimum(visit_i + 1, n_visit - 1)]
                nxt_base, nxt_rows = expert_base_sm[nxt], expert_rows_sm[nxt]

                @pl.when(has_next)
                def _():
                    # The next group's window was issued when the previous
                    # group became current. Wait only at the boundary, then
                    # reuse the retired slot for the following group before
                    # issuing this activation tile.
                    @pl.when(next_within == 0)
                    def _():
                        wait_gather_window(next_group_base, next_group_slot)
                        following = next_group + 1

                        @pl.when(following * gather_tiles < n_tiles)
                        def _():
                            issue_gather_window(
                                slab_base + following * gather_payload_rows,
                                jnp.int32(1) - next_group_slot,
                            )

                        # This visit's last group has begun: the slot it
                        # leaves takes the next visit's first window, which
                        # then has a whole tile to land.
                        @pl.when(
                            jnp.logical_and(
                                following * gather_tiles >= n_tiles, has_next_visit
                            )
                        )
                        def _():
                            issue_gather_window(
                                nxt_base, jnp.int32(1) - next_group_slot
                            )

                # The slot this visit's last group retired takes, ahead of the
                # next visit's first tile, either that visit's second window
                # or, when it has only one group (so no boundary of its own
                # to issue the one after it at), the visit after's first.
                nxt2 = visit_sm[jnp.minimum(visit_i + 2, n_visit - 1)]
                nxt_one_group = nxt_rows <= gather_payload_rows

                @pl.when(jnp.logical_and(to_next_visit, jnp.logical_not(nxt_one_group)))
                def _():
                    issue_gather_window(
                        nxt_base + gather_payload_rows, jnp.int32(1) - next_wslot
                    )

                @pl.when(to_next_visit & nxt_one_group & (visit_i + 2 < n_visit))
                def _():
                    issue_gather_window(expert_base_sm[nxt2], jnp.int32(1) - next_wslot)

                def wait_next_visit_window():
                    """At the tile body's head, beside its other barrier: the
                    next visit's first window, which `issue_next_rows` reads."""

                    @pl.when(to_next_visit)
                    def _():
                        wait_gather_window(nxt_base, next_wslot)

                def issue_next_rows():
                    """The next tile's token rows -- this visit's tile t+1 or
                    the next visit's first -- into the other slot, under this
                    tile's matmuls (`compute_tile` calls it)."""
                    _, next_shift = gather_dma_coords(next_group_base)
                    _, nxt_shift = gather_dma_coords(nxt_base)
                    lhs_issue_tile(
                        jnp.where(has_next, slab_base + next_t * tile_m, nxt_base),
                        jnp.where(
                            has_next,
                            jnp.minimum(rows - next_t * tile_m, tile_m),
                            jnp.minimum(nxt_rows, tile_m),
                        )
                        // ROWBLK,
                        other_parity,
                        jnp.where(has_next, next_group_slot, next_wslot),
                        jnp.where(
                            has_next, next_shift + next_within * tile_m, nxt_shift
                        ),
                        jnp.logical_or(has_next, to_next_visit),
                    )

                if presum_rows:
                    # This tile's entries: those whose absorber row is in it.
                    # The list is in tile order, so they start at the cursor
                    # (and the next visit's, whose slab may sit below this
                    # one, fail the range); the first visit has none, and its
                    # list may not have landed.
                    absorb_lo = cursor_sm[0]
                    listed = jnp.where(visit_i > 0, n_absorb, 0)
                    row_end = row_base + live_rows

                    def in_tile(j):
                        # Read even at j == listed (the `and` evaluates
                        # both): clamped into the list.
                        row = absorb_words_sm[jnp.minimum(j, presum_lmax - 1)] & 0xFFFF
                        return jnp.logical_and(row >= row_base, row < row_end)

                    absorb_hi = lax.while_loop(
                        lambda j: jnp.logical_and(j < listed, in_tile(j)),
                        lambda j: j + 1,
                        absorb_lo,
                    )
                    cursor_sm[0] = absorb_hi
                    first_chunk = jnp.minimum(absorb_hi - absorb_lo, presum_chunk)

                    # A partner's expert ran in an earlier visit, so its row
                    # is in the slab once that visit's commits have landed:
                    # drained at the visit's end (`drain_commits`), or, where
                    # a visit's last tile is pushed by the next tile
                    # (`defers_visit_drain`), waited at this tile's down-slab
                    # wait, which is where the reads then issue (`at_down`).
                    def first_partners():
                        @pl.when(first_chunk > 0)
                        def _():
                            issue_partners(absorb_lo, first_chunk)

                    if not defers_visit_drain:
                        first_partners()

                def compute_tile(height):
                    """Run the FFN on the tile's leading `height` rows.

                    Rows past the tile's live rows are never committed, so a
                    height above them is pure waste; `height` is the smallest
                    rung that still covers them.
                    """
                    full = height == tile_m
                    first_tile, last_tile = t == 0, t == n_tiles - 1

                    def at_down():
                        """Behind the down slab's wait, on every tile."""
                        if pushes_mid_tile:
                            push_prev()
                        if presum_rows and defers_visit_drain:
                            # Every earlier tile's commit has landed now.
                            first_partners()
                        if starts_next_weights and visit_ahead:
                            _refill_gate_up_scales(visit_i, slot, last_tile)

                    if rhs_packed4 and streams_weights:
                        # The gate/up slab's one wait, ahead of the row
                        # relayout: a wait is a scheduling barrier, and
                        # behind it the relayout fills the vector unit beside
                        # the first chunks' requantization instead of running
                        # alone in front of them.
                        _slab_waiter(e, slot, first_tile)(w1_copy, 0)
                    wait_next_visit_window()
                    if word_rows is None:
                        act_rows = (
                            lhs_vm[parity] if full else lhs_vm[parity, pl.ds(0, height)]
                        ).reshape(height, hidden)
                    else:
                        act_rows = _rows_from_words(
                            lhs_vm, parity, height, *word_rows, form.act_dtype
                        )
                    act_scales = (
                        _tile_row_scales(cast(jax.Ref, ls_vm)[parity], row_base, height)
                        if has_act_scale
                        else None
                    )
                    # Behind this tile's reads of its own slot.
                    issue_next_rows()
                    w1b_row = (
                        cast(jax.Ref, w1b_vm)[pl.ds(e, 1), :] if has_w1_bias else None
                    )
                    if rhs_packed4:
                        # The block scales apply inside
                        # expert_ffn_blockscale, so the epilogues below must
                        # not apply w2s again.
                        assert w1s_vm is not None and w2s_vm is not None
                        w1_block, w2_block = _fp4_block_readers(
                            slot,
                            wait_slab=(
                                _slab_waiter(
                                    e,
                                    slot,
                                    first_tile,
                                    at_down=at_down,
                                )
                                if streams_weights
                                else None
                            ),
                            slab_retired=(
                                _start_next_gate_up(visit_i, slot, last_tile)
                                if starts_next_weights
                                else None
                            ),
                            widen_to=jnp.bfloat16 if fp4_colscale else FP8,
                        )
                        if fp4_colscale:
                            w1s_slot = w1s_vm.at[slot]
                            w2s_slot = w2s_vm.at[down_scale_slot]
                            if packed_scales:  # [nb, N / 2] int32 pairs
                                w1s_slot = PackedScaleCols(w1s_slot)
                                w2s_slot = PackedScaleCols(w2s_slot)
                            acc2, mid_scale = expert_ffn_colscale(
                                act_rows,
                                act_scales,
                                w1_block,
                                w2_block,
                                w1s_slot,  # [nb1, 2*inter] f32
                                w2s_slot,  # [nb2, hidden] f32
                                act_fn=act_fn,
                                w1b=w1b_row,
                            )
                        else:
                            acc2, mid_scale = expert_ffn_blockscale(
                                act_rows,
                                act_scales,
                                w1_block,
                                w2_block,
                                w1s_vm[slot],  # [nb1, 2*inter] f32
                                w2s_vm[down_scale_slot],  # [nb2, hidden] f32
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
                    else:
                        assert w1s_vm is not None
                        acc2, mid_scale = expert_ffn_fp8(
                            act_rows,
                            act_scales,
                            w1_vm[slot],
                            w2_vm[slot],
                            w1s_vm[pl.ds(slot, 1), :],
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
                    w2s_row = (
                        cast(jax.Ref, w2s_vm)[pl.ds(slot, 1), :]
                        if (has_scales and not rhs_packed4)
                        else None
                    )
                    w2b_row = (
                        cast(jax.Ref, w2b_vm)[pl.ds(e, 1), :] if has_w2_bias else None
                    )
                    if out_words is None:
                        wire_rows, wire_scales = wire_row_and_scale(
                            acc2,
                            mid_scale,
                            w2s=w2s_row,
                            w2b=w2b_row,
                            wire_dtype=form.wire_dtype,
                            tile_m=height,
                        )
                        wire_rows_staged = wire_rows.reshape(
                            height, lane_blocks, HIDDEN_LANE_BLOCK
                        )
                    else:
                        # A bf16 wire's scale is one (`wire_row_and_scale`).
                        _store_wire_words(
                            out_vm,
                            parity,
                            wire_down(acc2, mid_scale, w2s=w2s_row, w2b=w2b_row),
                            out_words,
                        )
                        wire_scales = jnp.ones((height, 1), jnp.float32)
                    wire_scales_staged = wire_scales.reshape(1, height)

                    def store_parity(static_parity):
                        """Stage the tile's rows (unless already staged as
                        words) and scales in one out_vm slot."""
                        if full:
                            if out_words is None:
                                out_vm[static_parity] = wire_rows_staged
                            oscl_vm[static_parity] = wire_scales_staged
                        else:
                            if out_words is None:
                                out_vm[static_parity, pl.ds(0, height)] = (
                                    wire_rows_staged
                                )
                            oscl_vm[static_parity, :, pl.ds(0, height)] = (
                                wire_scales_staged
                            )

                    # These stores take a static slot, so these branches
                    # stay static (the word path's strided stores above
                    # take the traced one).
                    @pl.when(parity == 0)
                    def _():
                        store_parity(0)

                    @pl.when(parity == 1)
                    def _():
                        store_parity(1)

                # Exactly one rung runs: live_rows is a whole number of
                # ROWBLK in [ROWBLK, tile_m], and the rungs partition that.
                if len(height_rungs) == 1:
                    compute_tile(tile_m)
                else:
                    for rung_i, rung in enumerate(height_rungs):
                        below = height_rungs[rung_i - 1] if rung_i else 0

                        @pl.when(jnp.logical_and(live_rows > below, live_rows <= rung))
                        def _(rung=rung):
                            compute_tile(rung)

                # Every write -- commit, ship or push -- follows the call's
                # first compute: that is where the entry barrier closes.
                @pl.when(tile_count == 0)
                def _():
                    entry_done()
                    if relays:

                        @pl.when(n_relay > 0)
                        def _():
                            for copy in relay_list_copies():
                                copy.wait()

                if relays and defers_visit_drain:
                    # The previous tile's commits landed at this tile's
                    # down-slab wait (`push_prev`): tile t - 1, or the last
                    # tile of the visit before.
                    prev = jnp.where(parity == 0, carried[2], carried[1])

                    @pl.when(prev > 0)
                    def _():
                        lo = expert_base_sm[carried[3]] + carried[4] * ROWBLK
                        send_relays(
                            lo, lo + prev * ROWBLK, visit_i - jnp.where(t == 0, 1, 0)
                        )
                elif relays:
                    # Tile t - 1's commits landed at this tile's down-slab
                    # wait (`push_prev`).
                    @pl.when(t > 0)
                    def _():
                        send_relays(row_base - tile_m, row_base, visit_i)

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

                if presum_rows:

                    @pl.when(first_chunk > 0)
                    def _():
                        _rows_wait(part_sem, pbuf_vm, first_chunk)
                        add_partners(parity, row_base, absorb_lo, first_chunk)

                        def chunk(c, carry):
                            start = absorb_lo + c * presum_chunk
                            count = jnp.minimum(absorb_hi - start, presum_chunk)
                            issue_partners(start, count)
                            _rows_wait(part_sem, pbuf_vm, count)
                            add_partners(parity, row_base, start, count)
                            return carry

                        lax.fori_loop(
                            1,
                            -(-(absorb_hi - absorb_lo) // presum_chunk),
                            chunk,
                            jnp.int32(0),
                        )

                commit_tile(parity, t, tile_block_base, live_blocks)

                # Mid-tile pushes leave nothing pending on the other parity:
                # its tile went out at this tile's down wait.
                held = (0, 0) if pushes_mid_tile else carried[1:3]
                return (
                    tile_count + 1,
                    jnp.where(parity == 0, live_blocks, held[0]),
                    jnp.where(parity == 1, live_blocks, held[1]),
                    *((e, tile_block_base) if defers_visit_drain else ()),
                    wslot,
                )

            carry = lax.fori_loop(0, n_tiles, tile_body, carry)

            if starts_next_weights:
                # What the tile loop was still reading to its last block: the
                # down slab, and the scale tables, which are read a block at a
                # time beside the weights they scale.

                @pl.when(visit_i + 1 < n_visit)
                def _():
                    nxt = visit_sm[visit_i + 1]
                    # Scales first: they are all the next visit's head waits
                    # for, and the down slab behind them is a megabyte-scale
                    # queue they would otherwise sit out. Visit ahead, they
                    # went out earlier: the gate/up table at the last tile's
                    # down wait, the down table at this visit's head into its
                    # own slot.
                    if has_scales and not visit_ahead:
                        w1s_copy(nxt, slot).start(priority=WEIGHT_DMA_PRIORITY)
                        w2s_copy(nxt, slot).start(priority=WEIGHT_DMA_PRIORITY)
                    w2_copy(nxt, slot).start(priority=WEIGHT_DMA_PRIORITY)

            # The next visited expert's first tile and windows went out under
            # this expert's last tile (`issue_next_rows`). Empty experts are
            # absent from the visit list.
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

        @pl.when(n_visit > 0)
        def _():
            prime_expert(visit_sm[0], jnp.int32(0), jnp.int32(0))

        # The pre-sum list is first read on the second visit: it queues
        # behind the first tile's index window rather than ahead of it.
        if presum_rows:

            @pl.when(n_absorb > 0)
            def _():
                for copy in absorb_list_copies():
                    copy.start()

        if relays:

            @pl.when(n_relay > 0)
            def _():
                for copy in relay_list_copies():
                    copy.start()

        # A one-group first visit has no boundary to issue the second visit's
        # window at (`tile_body`): the slot its second group would have used
        # takes it. (One local expert has no second visit, and visit_sm[1]
        # would be a static out-of-bounds read.)
        if g_local > 1:

            @pl.when(
                jnp.logical_and(
                    n_visit > 1, expert_rows_sm[visit_sm[0]] <= gather_payload_rows
                )
            )
            def _():
                issue_gather_window(expert_base_sm[visit_sm[1]], jnp.int32(1))

        entry_phase_two()

        def push_rows(e, lo, hi=None):
            """Push the rows of expert e's remote runs that fall in its slab
            blocks [lo, hi) (hi None: to the slab's end), each run's at most
            up to its true length."""
            for d in range(ep):
                run_start = commit_start_sm[e, d]
                run_end = run_start + commit_len_sm[e, d]
                if hi is not None:
                    run_end = jnp.minimum(run_end, hi)
                first = jnp.maximum(run_start, lo) - run_start
                end = jnp.minimum((run_end - run_start) * ROWBLK, true_rows_sm[e, d])
                row0 = first * ROWBLK
                rows = end - row0

                # A zero-length REMOTE DMA must never issue.
                @pl.when(_and_nonempty(jnp.int32(d) != me, rows))
                def _(d=d, row0=row0, rows=rows):
                    pltpu.make_async_remote_copy(
                        src_ref=contrib_hbm.at[
                            pl.ds(contrib_off_sm[e, d] * ROWBLK + row0, rows)
                        ],
                        dst_ref=recv_hbm.at[
                            pl.ds(push_dst_sm[e, d] * ROWBLK + row0, rows)
                        ],
                        send_sem=send_sem,
                        recv_sem=recv_sem,
                        device_id=(jnp.int32(d),),
                        device_id_type=pl.DeviceIdType.MESH,
                    ).start()

        def push_expert(e, lo):
            """Push expert e's remote rows from slab block `lo` on, and its
            scale mirror."""
            # A run may go out in per-tile pieces (`tile_body`), each clipped
            # to the run's true length and landing at its own offset in the
            # run's arrival rows, so recv positions are unchanged.
            push_rows(e, lo)
            for d in range(ep):
                region_blocks = commit_len_sm[e, d]
                is_me = jnp.int32(d) == me

                # Scale mirror: the source tiles this run's rows fall in,
                # landing at the base the destination's own plan gave the run.
                if moves_mirror:

                    @pl.when(_and_nonempty(jnp.logical_not(is_me), region_blocks))
                    def _():
                        src_sub, dst_sub, n_sub = _run_tiles(e, d, region_blocks)
                        pltpu.make_async_remote_copy(
                            src_ref=cscl_hbm.at[pl.ds(src_sub, n_sub)],
                            dst_ref=rscl_hbm.at[pl.ds(dst_sub, n_sub)],
                            send_sem=send_scl_sem,
                            recv_sem=recv_scl_sem,
                            device_id=(jnp.int32(d),),
                            device_id_type=pl.DeviceIdType.MESH,
                        ).start()

                # The own-destination rows were committed straight to their
                # arrival rows (`commit_tile`); only the scale mirror hops.
                # Safe to defer: recv is read only after the drain.
                if moves_mirror:

                    @pl.when(_and_nonempty(is_me, region_blocks))
                    def _():
                        src_sub, dst_sub, n_sub = _run_tiles(e, d, region_blocks)
                        pltpu.make_async_copy(
                            cscl_hbm.at[pl.ds(src_sub, n_sub)],
                            rscl_hbm.at[pl.ds(dst_sub, n_sub)],
                            mehop_scl_sem,
                        ).start()

        def visit_step(visit_i, carry):
            """One step of the visit list: compute, then drain and push."""
            e = visit_sm[visit_i]
            carry = expert_tiles(e, visit_i, carry)
            if push_from_vmem or defers_visit_drain:
                # Each tile shipped itself, or the next visit's first tile
                # pushes this one's last: nothing to flush here.
                return carry
            carry = drain_commits(carry)
            # The tile loop shipped every tile but the last one (two, without
            # the mid-tile push) out of the slab (`tile_body`).
            behind = 1 if pushes_mid_tile else 2
            push_expert(e, jnp.maximum(tiles_of(e) - behind, 0) * tile_blocks)
            if relays:
                # The last tile's, ahead of the next visit, so every relay a
                # sibling visit waits for has gone out by the tile it ends at.
                last = expert_base_sm[e] + (tiles_of(e) - 1) * tile_m
                send_relays(last, expert_base_sm[e] + expert_rows_sm[e], visit_i)
            return carry

        carry0 = tuple(
            jnp.int32(0)
            for _ in range(6 if push_from_vmem or defers_visit_drain else 4)
        )
        carry_end = lax.fori_loop(0, n_visit, visit_step, carry0)
        if defers_visit_drain:
            # The call's last tile, which no later tile pushes.
            tiles_done, held0, held1, held_e, held_base, _ = carry_end
            held = held0 + held1  # the other parity's was pushed (zero)

            @pl.when(held > 0)
            def _():
                wait_commits(lax.rem(tiles_done - 1, jnp.int32(OUT_PARITIES)), held)
                push_rows(held_e, held_base, held_base + held)
                if relays:
                    lo = expert_base_sm[held_e] + held_base * ROWBLK
                    send_relays(lo, lo + held * ROWBLK, n_visit - 1)

        @pl.when(n_visit == 0)
        def _():
            entry_done()

        def drain_transport():
            """Consume the pushes and the commits the per-tile waits left."""
            if push_from_vmem:
                # Sends are per staging parity and the reuse guards already
                # took all but the last two; arrivals are still a total,
                # because a peer signals them whatever parity it sent from.
                drain_shipped(carry_end)
                _rows_wait(recv_sem, recv_hbm, count(host.COUNT_RECV_ROWS))
                if moves_mirror:
                    _rows_wait(recv_scl_sem, rscl_hbm, count(host.COUNT_RECV_MIRROR))
                return
            # The tile loop's commit waits (at a tile's head, or at the next
            # tile's down wait with mid-tile pushes) and each visit's
            # drain_commits consume every commit; the drains below consume
            # the sends and the arrivals.
            _rows_wait(send_sem, contrib_hbm, count(host.COUNT_SEND_ROWS))
            _rows_wait(recv_sem, recv_hbm, count(host.COUNT_RECV_ROWS))
            # The mirror moves whole sublanes, one per tile a run spans,
            # so its counts are their own rows of the count table rather
            # than a division of the row counts.
            if moves_mirror:
                _rows_wait(send_scl_sem, cscl_hbm, count(host.COUNT_SEND_MIRROR))
                _rows_wait(recv_scl_sem, rscl_hbm, count(host.COUNT_RECV_MIRROR))
            # The own-destination rows rode the commit sems (`commit_tile`);
            # only the mirror's hop is still owed.
            if moves_mirror:
                _rows_wait(mehop_scl_sem, rscl_hbm, count(host.COUNT_SELF_MIRROR))
            if relays:

                @pl.when(n_relay > 0)
                def _():
                    _rows_wait(relay_send_sem, contrib_hbm, n_relay)

                wait_relays(jnp.int32(2**30))

        drain_transport()
        if tail_barrier:
            _all_pairs_barrier(ep)

    hbm = pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM)
    # The VMEM buffers come from the same list the VMEM accounting sums, in
    # the order the kernel body unpacks them: lhs_vm, w1_vm, w2_vm, the scale
    # tables where the format has them, the bias tables each build asked for,
    # ls_vm where the activations are quantized, out_vm, oscl_vm.
    scratch = (
        [
            # Two independent scalar-memory windows keep dynamic slot selection
            # out of the per-token loop. Their total is fixed at 5 KiB for the
            # 128-row, four-tile schedule, regardless of request size.
            pltpu.SMEM((gather_window_rows,), jnp.int32),
            pltpu.SMEM((gather_window_rows,), jnp.int32),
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
                wire_dtype=wire_dtype,
                has_w1_bias=has_w1_bias,
                has_w2_bias=has_w2_bias,
                packed_scales=packed_scales,
                presum_rows=presum_rows,
                visit_ahead=visit_ahead,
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
                pltpu.SemaphoreType.DMA((nbuf,)),  # w1s_sems
                pltpu.SemaphoreType.DMA(
                    (host.down_scale_slots(nbuf, weight_format, visit_ahead),)
                ),  # w2s_sems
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
                pltpu.SemaphoreType.DMA,  # mehop_scl_sem
            ]
        )
        + (
            [
                pltpu.SMEM((presum_lmax,), jnp.int32),  # absorb_words_sm
                # absorb_ratio_sm: f32 bits as they come in the one buffer
                pltpu.SMEM((presum_lmax,), jnp.int32 if one_buffer else jnp.float32),
                pltpu.SMEM((3,), jnp.int32),  # cursor_sm
                pltpu.SemaphoreType.DMA,  # list_sem
                pltpu.SemaphoreType.DMA,  # part_sem
            ]
            if presum_rows
            else []
        )
        + (
            [
                pltpu.SMEM((relay_lmax,), jnp.int32),  # relay_words_sm
                pltpu.SMEM((relay_lmax,), jnp.int32),  # relay_tok_sm
                pltpu.SemaphoreType.DMA,  # relay_list_sem
                pltpu.SemaphoreType.DMA,  # relay_send_sem
                pltpu.SemaphoreType.DMA((g_local,)),  # relay_sems
            ]
            if relays
            else []
        )
        + [pltpu.SemaphoreType.REGULAR]  # entry_sem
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
        + 2 * int(presum_rows)
        + 2 * int(relays)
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
        # contrib and cscl are sized for the no-drop worst case; contrib also
        # takes the sibling's relays past it.
        contrib_rows = ragged_rows_alloc
        wire = form.wire_dtype
        out_shape = [
            jax.ShapeDtypeStruct((recv_rows, lane_blocks, HIDDEN_LANE_BLOCK), wire),
            jax.ShapeDtypeStruct(
                (host.arrival_mirror_rows(recv_rows, ep * g_local, tile_m), tile_m),
                jnp.float32,
            ),
            jax.ShapeDtypeStruct(
                (contrib_rows + relay_tokens, lane_blocks, HIDDEN_LANE_BLOCK), wire
            ),
            jax.ShapeDtypeStruct(
                (host.contrib_mirror_rows(contrib_rows, g_local, tile_m), tile_m),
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
        bf16_wire = jnp.dtype(form.wire_dtype) != jnp.dtype(
            host.weight_form(weight_format).wire_dtype
        )
        bias_tag = ("_w13bias" if has_w1_bias else "") + (
            "_w2bias" if has_w2_bias else ""
        )
        name = (
            f"fused_ep_moe_v2"
            f"{format_tag}"
            f"{'' if act_fn == 'silu' else '_' + act_fn}"
            f"{bias_tag}"
            f"{'_bf16wire' if bf16_wire else ''}"
            f"{'_colscale' if fp4_colscale else ''}"
            f"{'_pairs' if packed_scales else ''}"
            f"{'_rowaxis' if scale_row_axis else ''}"
            f"{'_slab' if commit_slab else ''}"
            f"{f'_r{rung_count}' if rung_count else ''}"
            f"{'' if tail_barrier else '_notail'}"
            f"{'_presum' if presum_rows else ''}"
            f"{'_stacked' if stacked else ''}"
            f"{'_chips' if relays else ''}"
            f"{'_ahead' if visit_ahead else ''}"
            f"_g{g_local}_c{capacity}_nb{nbuf}"
        )
        return pl.pallas_call(
            kernel,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=N_PREFETCH + int(presum_rows) + int(stacked),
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
        absorb=None,
        layer=None,
    ):
        """The served ragged transport form; returns arrivals and scales.

        absorb = (counts, words, ratios[, relay words, relay tokens]) is
        `host.shard_absorb_list`'s counts and `host.absorb_list_entries`'
        lists, exactly where the build pre-sums; layer (int32[1]) the stacks'
        row, exactly where the build is `stacked`. A ``one_buffer`` build
        takes `host.shard_slab_scatter_flat`'s i32 buffer for act_scales and
        every list."""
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
        if not has_act_scale:
            act_scale_arg = ()
        elif one_buffer:  # the one buffer's [rows, lanes] view, read at its section
            act_scale_arg = (act_scales.reshape(-1, HIDDEN_LANE_BLOCK),)
        else:
            act_scale_arg = (
                act_scales.reshape(
                    host.act_scale_slab_rows(ragged_rows_alloc), HIDDEN_LANE_BLOCK
                ),
            )
        if not has_scales:
            scale_args = ()
        elif packed_scales:  # bf16-pair words, widened where they are read
            scale_args = (w1s, w2s)
        else:
            scale_args = (w1s.astype(jnp.float32), w2s.astype(jnp.float32))
        biases = tuple(b.astype(jnp.float32) for b in (w1b, w2b) if b is not None)
        if (absorb is not None) != presum_rows:
            raise ValueError(
                f"the kernel was built with presum_rows={presum_rows} and the "
                f"pre-sum list is {'present' if absorb is not None else 'absent'}"
            )
        absorb_n, absorb_lists = (
            ((absorb[0].astype(jnp.int32),), tuple(absorb[1:]))
            if presum_rows
            else ((), ())
        )
        if (layer is not None) != stacked:
            raise ValueError(
                f"the kernel was built with stacked={stacked} and the layer row "
                f"is {'present' if layer is not None else 'absent'}"
            )
        layer_row = (layer.reshape(1).astype(jnp.int32),) if stacked else ()
        call = make_call(recv_rows)
        res = call(
            *tables,
            expert_rows.astype(jnp.int32),
            expert_base.astype(jnp.int32),
            visit.astype(jnp.int32),
            counts.astype(jnp.int32),
            rank.astype(jnp.int32),
            *absorb_n,
            *layer_row,
            token_gather.astype(jnp.int32),
            act_q_gathered.reshape(-1, lane_blocks, HIDDEN_LANE_BLOCK),
            *act_scale_arg,
            w1,
            w2,
            *scale_args,
            *biases,
            *absorb_lists,
        )
        recv, rscl, _contrib, _contrib_scl = res
        return recv, rscl

    return fn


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
# A row DMA is scalar-unit work (address arithmetic and issue, ~4 bundles a
# descriptor) and the reduction is vector work, yet in one block the
# scheduler issues the whole descriptor chain first and the reduction's own
# scalar inputs (its coefficients) wait behind it. The output relayout at the
# end of a step needs no scalar work at all, so part of the next rows are
# started there instead (COMBINE_TAIL_SLOTS).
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
# Below this many local tokens XLA does not offload the gather at all (b64 and
# b32 emit no OFFLOAD_GATHER), so there is no round trip to remove and a second
# Mosaic call's fixed cost would be the whole effect.
COMBINE_MIN_TOKENS = 256
COMBINE_PARITIES = 4
# Steps of row lead. A step's rows are waited at its head, so at one step of
# lead the DMA queue drains to empty at every boundary and refills from cold;
# more lead keeps descriptors in flight across it.
# 0 < COMBINE_LEAD < COMBINE_PARITIES.
COMBINE_LEAD = 3
# Slots of each token whose row is started beside the step's output relayout;
# the rest are started beside the reduction. Any value is correct for any
# topk (it is capped at topk). Both knobs were tuned together on one shape --
# one v7x core, bf16 rows of 6144, topk 4, t_local=1024 (us):
#   lead 2: 0 / 1 / 2 / 3 slots  27.1 / 26.1 / 26.6 / 27.9
#   lead 3: 0 / 1 / 2 / 3 slots  26.4 / 25.1 / 24.4 / 24.1; side by side,
#           3 slots is 0.35 us faster than 2 but 876 bundles larger.
COMBINE_TAIL_SLOTS = 2


def combine_step_tokens(t_local):
    """Tokens a combine step stages, or 0 where this path does not apply.

    The steady-state loop is unrolled over whole rotations of COMBINE_PARITIES
    steps (static buffer indices) and the last COMBINE_LEAD steps run apart,
    which needs steps % COMBINE_PARITIES == 0 and steps > COMBINE_LEAD; the
    group width has to divide the step; and the fixed cost is only worth
    paying above COMBINE_MIN_TOKENS.
    """
    if t_local < COMBINE_MIN_TOKENS:
        return 0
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


def _build_combine_kernel(*, t_local, topk, hidden, lane_blocks, wire_dtype, out_dtype):
    """out[i] = sum_k coef[i, k] * arrivals[pos[i * topk + k]], over the slots
    whose coef is nonzero (a slot that routed nowhere reads an unwritten row).

    `pos` is a scalar-prefetch table of arrival rows, already clamped into the
    buffer; `coef` is the arrival row's scale folded with the router weight and
    rides SMEM beside it, so a slot's weight reaches the vector unit as a
    scalar splat. The result is [t_local, hidden] in the layer's own output
    layout.

    An arrival row is [lane blocks, 128] -- one register -- while the output
    is [tokens, hidden], which is that layout transposed: a token's hidden
    axis lies along sublanes in the row and along lanes in the output. The sum
    therefore runs in the ROW's layout and only its bf16 result is relaid out,
    so the sublane shuffle sees one bf16 token per group instead of topk
    packed-f8 rows, and the live accumulator is one token wide.
    """
    tb = combine_step_tokens(t_local)
    steps = t_local // tb
    gt = COMBINE_GROUP
    groups = tb // gt
    lanes = HIDDEN_LANE_BLOCK

    def kernel(
        pos_sm, coef_sm, arr_hbm, out_hbm, rows_vm, tile_vm, out_vm, row_sems, out_sems
    ):
        def start_row(base, parity, i, k):
            # Alternate queues by slot: this kernel is one 4 KiB descriptor per
            # arrival row and an in-order queue retires descriptors at a fixed
            # rate, which for a row this small is slower than the row's own
            # bytes. Both queues signal the one semaphore the step waits on,
            # which counts bytes and not descriptors.
            pltpu.make_async_copy(
                arr_hbm.at[pos_sm[(base + i) * topk + k]],
                rows_vm.at[parity, k * tb + i],
                row_sems.at[parity],
            ).start(priority=k % 2)

        def reduce_token(base, parity, i):
            """One token's weighted sum, in the arrival rows' own layout."""
            acc = None
            for k in range(topk):
                coef = coef_sm[(base + i) * topk + k]
                # A zero coefficient is a slot that routed nowhere, whose
                # arrival row nobody wrote: zero it rather than multiply.
                term = jnp.where(
                    coef != 0,
                    rows_vm[parity, k * tb + i].astype(jnp.float32) * coef,
                    0.0,
                )
                acc = term if acc is None else acc + term
            tile_vm[i] = cast(jax.Array, acc).astype(out_dtype)

        def one_step(step, parity, starts):
            # The step's rows were started COMBINE_LEAD steps ago; with
            # `starts`, the rows COMBINE_LEAD steps ahead are started during
            # this one (the last COMBINE_LEAD steps have none to start).
            nxt = (step + COMBINE_LEAD) * tb
            base = step * tb
            npar = (parity + COMBINE_LEAD) % COMBINE_PARITIES
            pltpu.make_async_copy(
                rows_vm.at[parity], rows_vm.at[parity], row_sems.at[parity]
            ).wait()

            @pl.when(step >= COMBINE_PARITIES)
            def _():
                pltpu.make_async_copy(
                    out_vm.at[parity], out_vm.at[parity], out_sems.at[parity]
                ).wait()

            tail_slots = min(COMBINE_TAIL_SLOTS, topk) if starts else 0
            chunk_slots = range(tail_slots, topk) if starts else ()

            def one_chunk(chunk, carry):
                for u in range(COMBINE_CHUNK):
                    i = chunk * COMBINE_CHUNK + u
                    for k in chunk_slots:
                        start_row(nxt, npar, i, k)
                    reduce_token(base, parity, i)
                return carry

            lax.fori_loop(0, tb // COMBINE_CHUNK, one_chunk, jnp.int32(0))
            for g in range(groups):
                for i in range(g * gt, (g + 1) * gt):
                    for k in range(tail_slots):
                        start_row(nxt, npar, i, k)
                out_vm[parity, pl.ds(g * gt, gt)] = tile_vm[pl.ds(g * gt, gt)].reshape(
                    gt, hidden
                )
            pltpu.make_async_copy(
                out_vm.at[parity], out_hbm.at[pl.ds(step * tb, tb)], out_sems.at[parity]
            ).start()

        def first(p, carry):
            for i in range(tb):
                for k in range(topk):
                    start_row(p * tb, p, i, k)
            return carry

        def rotation(r, carry):
            for parity in range(COMBINE_PARITIES):
                one_step(r * COMBINE_PARITIES + parity, parity, True)
            return carry

        def last(step, carry):
            one_step(step, step % COMBINE_PARITIES, False)
            return carry

        # Every step body is traced once: whole rotations that start rows, the
        # final rotation's steps that still do, then the last COMBINE_LEAD
        # (steps % COMBINE_PARITIES == 0) with nothing to start, whose parity
        # is a loop index rather than a constant -- they only reduce.
        rotations = steps // COMBINE_PARITIES
        lax.fori_loop(0, COMBINE_LEAD, first, jnp.int32(0))
        lax.fori_loop(0, rotations - 1, rotation, jnp.int32(0))
        for parity in range(COMBINE_PARITIES - COMBINE_LEAD):
            one_step((rotations - 1) * COMBINE_PARITIES + parity, parity, True)
        lax.fori_loop(steps - COMBINE_LEAD, steps, last, jnp.int32(0))
        for p in range(COMBINE_PARITIES):
            pltpu.make_async_copy(out_vm.at[p], out_vm.at[p], out_sems.at[p]).wait()

    hbm = pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM)
    call = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[hbm],
            out_specs=hbm,
            scratch_shapes=(
                pltpu.VMEM(
                    (COMBINE_PARITIES, topk * tb, lane_blocks, lanes), wire_dtype
                ),
                pltpu.VMEM((tb, lane_blocks, lanes), out_dtype),
                pltpu.VMEM((COMBINE_PARITIES, tb, hidden), out_dtype),
                pltpu.SemaphoreType.DMA((COMBINE_PARITIES,)),
                pltpu.SemaphoreType.DMA((COMBINE_PARITIES,)),
            ),
            grid=(),
        ),
        out_shape=jax.ShapeDtypeStruct((t_local, hidden), out_dtype),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=host.vmem_limit(), disable_bounds_checks=True
        ),
        name=f"moe_v2_combine_t{t_local}_k{topk}_b{tb}",
    )

    def fn(arrivals, coef, pos):
        # Both tables flatten TOKEN-major, so a token's topk entries are one
        # contiguous SMEM run and its 2 * topk scalar reads share a single
        # address computation. That is also the order the plan builds them in,
        # so neither flatten is a transpose.
        if pos.shape != (t_local, topk) or coef.shape != (t_local, topk):
            raise ValueError(
                f"the combine takes token-major "
                f"[{t_local}, {topk}] tables, got pos "
                f"{pos.shape} and coef {coef.shape}"
            )
        return call(pos.astype(jnp.int32).reshape(-1), coef.reshape(-1), arrivals)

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
