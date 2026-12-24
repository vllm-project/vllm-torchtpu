# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""The new routed expert stream, over the repacked weight layout (``KernelConfig.routed_expert_stream``).

A drop-in for ``decode_megakernel._run_routed_expert_stream``: same inputs (everything ``moe()`` already computed: the gathered latent,
the per-token expert selections and probabilities), same output (the probability-weighted sum of the expert outputs in the first
``K`` columns of ``expert_output``, zero in the padding). It replaces only the expert loop; routing, shared expert, reductions and
layouts stay Kimi's. The weights are the repacked arrays of :mod:`routed_expert_layout` (read its docstring for the layout).

Structure of one call (one layer, one core, ``M`` rows):

* **Tables.** The (token, slot) selections become expert-major tables: for every local expert the ascending list of tokens that
  picked it (any number, up to ``M``), plus the per-(expert, token) weight ``probability / probability_total``. Built with lane-parallel
  vector ops, then copied to SMEM for the scalar loops.
* **Activations.** Each token's latent row is quantized once to FP8 with one scale per row (amax / 448), and the gated activation is
  quantized again per row before the down matmul. This is the one place the arithmetic differs from Kimi's loop (which feeds the MXU
  bf16): ``KernelConfig.routed_expert_fp8_activations`` off falls back to Kimi's loop and the native layout.
* **Ring.** The experts that have tokens, in ascending expert id, are streamed through ``SLOTS`` VMEM slots (``_stream``'s ``slots``
  where the decoder sizes its ring per shape, ``decode_megakernel.STREAM_RING_SLOTS``), one DMA per expert and family, each slot
  holding the two entries of one expert. All slots but one are always in flight, which keeps the DMA engines saturated (about 93% of
  HBM peak in the DMA-only benchmark).
* **Visit.** Per expert and pass of ``TILE`` = 8 token rows: expand the scale rows to f32 multipliers, run gate/up and the
  gated activation per entry, quantize the activation again per row, run down, weight by the routing probability and accumulate into
  the token's output row. The MXFP4 block scales (block 32) are applied to block-major partial products by :func:`_block_dot`.

The batch size picks one of four variants at trace time (the structure above is the general one; the small-batch variants drop parts of it):

* ``M = 1`` (:func:`_stream_single`): no tables at all. ``moe()``'s route hook has already started the loads of the first routes during top-k
  (``EARLY_START_ROWS`` is the contract between the two), so the stream visits the selection row's experts in order and the first visit rarely
  waits.
* ``2 <= M <= 8`` (:func:`_stream_dense`): every touched expert runs against all rows in one pass and the routing weight (zero for a token that did
  not pick it) masks the accumulate, so there are no per-expert token lists or row copies; the touched experts come from a vector mask, one at a
  time, and the first loads start before the weights are even computed.
* ``M <= PRECOPY_MAX`` (:func:`_stream`, ``compact``): copies each routed row once per expert into compact buffers and
  accumulates in an f32 buffer that is written to ``expert_output`` at the end; about 2 MB more VMEM, faster. Both row paths
  look up a pass's row scales in one lane-major row (lane t: token t).
* larger ``M`` (:func:`_stream`, gathered): reads the rows straight from the per-token buffer inside every pass and accumulates in place into
  ``expert_output``; from ``SEQUENTIAL_MIN`` = 257 (above MAX_ROWS: off) it also runs the two entries one after the other to halve the live values.

Not used from Kimi's loop: its accumulators, compact sources and processed-route buffers (their shapes shrink to a stub while this stream is
on, see ``decode_megakernel._loop_shape``), and ``copy_expert``'s scale copies (the scales ride in the weight DMAs).
"""

from __future__ import annotations

import contextlib
import math
from types import SimpleNamespace

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.kimi_k3.config import active as _config
from vllm_torchtpu.megakernel.kimi_k3.kernels import expert_replicas
from vllm_torchtpu.megakernel.kimi_k3.kernels.routed_expert_layout import (
    DN_BLOCKS,
    DN_ROWS,
    DN_SCALE_ROWS,
    EXPERTS,
    GU_BLOCKS,
    GU_ROWS,
    GU_SCALE_ROWS,
    NSL,
    WS,
    K,
)

BF16, F32, FP8, I32 = jnp.bfloat16, jnp.float32, jnp.float8_e4m3fn, jnp.int32

SLOTS = _config().routed_expert_slots  # experts in the ring (the decoder's default; STREAM_RING_SLOTS shapes pass ``slots``)
# False (the aggregate engine): the rings hold Kimi's native arrays, ``(packed, scales)`` per family (see :func:`_native_rings`).
REPACKED = _config().routed_expert_repacked
_PHASE_SCOPES = _config().phase_scopes

TILE = 8  # token rows of one pass
PAIR = 2 * TILE  # token rows of a paired pass (``sixteen_rows``)
TRIPLE = 3 * TILE  # token rows of a hot expert's last pass when its count of ``TILE``-row passes is odd (``_stream``'s ``triple_passes``)
QUAD = 4 * TILE  # token rows of a hot expert's leading passes (``_stream``'s ``quad_passes``)
KS = K // 128  # 128-lane tiles of the latent
LATENT_Q_ROWS = -(-KS // 32) * 32  # rows of a token's quantized latent in the stream: KS padded to whole (32, 128) FP8 tiles
BLOCK = 32  # MXFP4 scale block
PRECOPY_MAX = 64  # largest M of the precopy variant (above: gather, which fits the VMEM of M = 128)
DOT_BLOCK = 2048  # contraction chunk of one dot sequence
GATE_UP_DOT_TILE = 128  # contraction width of one masked gate/up dot (see :func:`_block_dot`)
DIRECT_TOKENS = True  # the gathered path reads a row's token from the per-expert token table itself (no expert-major row table, see ``_visit_list``)
SEQUENTIAL_MIN = 257  # the two entries of an expert run one after the other from this M (measured slower at M=256: +0.4 us/visit; off up to MAX_ROWS)
DENSE_MAX = TILE  # largest M of the dense feed (one pass covers every row)
TOKEN_LANES = 128  # the token axis of the expert tables is one 128-lane tile; above it the tables are built in halves of this many tokens
MAX_ROWS = 2 * TOKEN_LANES  # largest M of the gathered path
STAGE_NEXT_ROWS = True  # gathered path: the next visit's first pass operands are staged while this visit's last results drain (see ``_stream``)
EARLY_START_ROWS = 1  # the M whose first expert loads the caller starts early (see :func:`_stream_single`)
COMPACT_ORDER_ROW = 6  # the compact tables' rows 6 and 7 (spare) hold final_groups' order (see :func:`_group_order`)
COMPACT_SENDS_ROW = 2  # with planned_sends, the compact tables' spare row 2 holds each visit's send bound (see :func:`_group_sends`)
ROW_PACK_ROWS = (1, 2)  # live rows of a gathered single-pass visit run by :func:`_block_dot_rows` (4 rows: VALU bound, slower than TILE)
ROW_PACK_MAX_M = 128  # largest M of ROW_PACK_ROWS; above it WIDE_ROW_PACK_ROWS, or TWO_ROW_PACK_ROWS with two_row_passes
WIDE_ROW_PACK_ROWS = (1,)  # at 192 and 256 rows every pass form is hot: with the TRIPLE pass, a 2-row body too makes the visit loop too large
TWO_ROW_PACK_ROWS = (2,)  # ``_stream``'s ``two_row_passes``: one body for the 1- and 2-row visits, which fits the visit loop beside TRIPLE
ROW_STAGE_SLOTS = 2  # alternating store regions of :func:`_block_dot_rows`'s packed partials, so a dot's stores do not wait on the last one's loads
LEAD_LOADS = 1  # early setup: ring loads started from the count row, before the expert tables are built; the others after the visit order
# (the direct path: after the latent's stage-3 forward, their experts from the count row too)
# loop trips of :func:`_visit_list_reduced` (a divisor of 16): unrolled whole, the scheduler interleaves all sixteen blocks and the
# decoder's B64x4 program needs ~110 KiB more spill slots (Mosaic AOT, 128 pages); two trips, none
REDUCED_VISIT_TRIPS = 2
NARROW_ROWS = 2  # largest visit of the narrow pass (``KernelConfig.routed_expert_narrow_shapes``, :func:`_narrow_block_dot`)
NARROW_TILE = 256  # contraction width of one narrow dot
NARROW_GROUPS = NARROW_TILE // 32  # blocks of a narrow dot: one per sublane of a row's partial


def _phase(name):
    """Named XProf scope (``KernelConfig.phase_scopes``), inert otherwise."""
    return jax.named_scope(name) if _PHASE_SCOPES else contextlib.nullcontext()


def _ring_copies(c):
    """An expert's ring loads: the two repacked families, or Kimi's four native ones (weights and E8M0 scales)."""
    return [c.gate_up, c.down] if REPACKED else [c.gate_up, c.gate_up_scales, c.down, c.down_scales]


def _native_rings(gate_up_ring, gate_up_scale_ring, down_ring, down_scale_ring):
    """The rings the stream reads: the repacked weight rings, or ``(packed, scales)`` pairs of Kimi's native ones."""
    if REPACKED:
        return gate_up_ring, down_ring
    return (gate_up_ring, gate_up_scale_ring), (down_ring, down_scale_ring)


def _np_pad(m: int) -> int:
    """Rows of the compact buffers: all routed rows of one batch (2 m on average) plus 8 standard deviations of the tail."""
    return int(math.ceil((2 * m + 8 * math.sqrt(2 * m)) / 128) * 128)



def _quantize(x):
    """Per-row FP8 quantization: (values, scales) with ``x ~= values * scales``."""
    amax = jnp.max(jnp.abs(x), axis=-1, keepdims=True)
    scale = amax / 448.0
    scale = jnp.where(scale == 0, 1.0, scale)
    return (x / scale).clip(-448.0, 448.0).astype(FP8), scale


def _token_tiles(q):
    """``[n, K]`` FP8 rows as ``[n, LATENT_Q_ROWS, 128]``, zero padded: a reshape of whole FP8 tiles moves no sublanes."""
    n = q.shape[0]
    if LATENT_Q_ROWS > KS:
        q = jnp.concatenate([q, jnp.zeros((n, (LATENT_Q_ROWS - KS) * 128), FP8)], axis=1)
    return q.reshape(n, LATENT_Q_ROWS, 128)


def _gated_activation(gate, value):
    """Kimi's expert activation (``decode_megakernel._gated_activation``)."""
    return (4 * jnp.tanh(gate / 4) * jax.nn.sigmoid(gate) * 25 * jnp.tanh(value / 25)).astype(BF16)


def _byte_to_f32_bits(word, j):
    """The f32 bit pattern of E8M0 scale byte ``j`` of each u32 word (an E8M0 exponent is the f32 exponent field)."""
    masked = word & jnp.uint32(255 << (8 * j))
    return (masked << (23 - 8 * j)) if j < 3 else (masked >> 1)


def _masked_blocks(a, off, width, adt):
    """Block-major masked activation rows ``[blocks * rows, width]``: block ``b`` keeps its 32 lanes inside one 128-lane tile and every
    other tile is zero, so a plain dot against the packed weights yields each block's partial product on its own rows.

    Built on 32-bit words of four 1-byte rows (:func:`pltpu.bitcast`), the same bits: a block's rows are a copy of the word rows, and
    one u32 select zeroes the other lanes (a select on the packed 1-byte rows unpacks and repacks them)."""
    assert jnp.dtype(adt).itemsize == 1 and a.shape[0] % 4 == 0, (adt, a.shape)
    words = pltpu.bitcast(a[:, off : off + width].astype(adt), jnp.uint32)  # word row s: rows 4s .. 4s + 3
    word_rows = words.shape[0]
    ntile, per, nblocks = width // 128, 128 // BLOCK, width // BLOCK
    tiles = [words[:, 128 * t : 128 * (t + 1)] for t in range(ntile)]
    zero = jnp.zeros((word_rows, 128), jnp.uint32)
    out = jnp.concatenate(
        [jnp.concatenate([tiles[block // per] if tt == block // per else zero for tt in range(ntile)], axis=1) for block in range(nblocks)],
        axis=0,
    )
    block = lax.broadcasted_iota(I32, out.shape, 0) // word_rows
    lane = lax.broadcasted_iota(I32, out.shape, 1) % 128 // BLOCK
    return pltpu.bitcast(jnp.where(lane == block % per, out, jnp.uint32(0)), adt)


def _block_dot(act, packed, scales, k, n, *, dot_tile, adt, first_block=0):
    """``act [R, k] @ dequant(packed [k / 8, n] MXFP4)`` with block-32 scales, f32 result ``[R, n]``.

    ``scales`` is a VMEM ref of f32 multipliers (row ``first_block + b``: natural block ``b``, expanded from the repacked layout's scale
    rows). The contraction runs in ``DOT_BLOCK`` chunks of ``dot_tile``-wide masked dots; each block's partial product is scaled by its
    row, loaded with a sublane-stride-0 broadcast, and accumulated in f32.
    """
    assert min(DOT_BLOCK, k) > dot_tile, (k, dot_tile)
    rows = act.shape[0]
    acc = jnp.zeros((rows, n), F32)
    parts = packed if isinstance(packed, tuple) else (packed,)  # column parts of one operand (native gate | up columns)
    start = 0
    while start < k:
        size = min(DOT_BLOCK, k - start)
        values = jnp.concatenate(
            [pltpu.bitcast(part[start // 8 : (start + size) // 8, :], jnp.float4_e2m1fn) for part in parts], axis=1
        ).astype(FP8)
        a = act[:, start : start + size].astype(adt)
        for off in range(0, size, dot_tile):
            width = min(dot_tile, size - off)
            part = lax.dot_general(
                _masked_blocks(a, off, width, adt), values[off : off + width], (((1,), (0,)), ((), ())),
                preferred_element_type=F32,
            ).reshape(width // BLOCK, rows, -1)
            for bi in range(width // BLOCK):
                row = first_block + start // BLOCK + off // BLOCK + bi
                acc = acc + part[bi] * scales[pl.ds(row, rows, stride=0), :]
        start += size
    return acc


def _narrow_masked(a, off, width):
    """Row-major masked activation rows ``[rows * GROUPS, width]``: row ``GROUPS * r + b`` keeps row ``r``'s 32 lanes of block ``b``
    and is zero elsewhere (rows of blocks past ``width`` are zero), so one dot puts each block of each row on its own sublane."""
    rows = a.shape[0]
    lane = lax.broadcasted_iota(I32, (NARROW_GROUPS, width), 1) // BLOCK
    block = lax.broadcasted_iota(I32, (NARROW_GROUPS, width), 0)
    out = [
        jnp.where(lane == block, jnp.broadcast_to(a[r : r + 1, off : off + width].astype(F32), (NARROW_GROUPS, width)), 0.0)
        for r in range(rows)
    ]
    return jnp.concatenate(out, axis=0).astype(_ADT)


def _narrow_block_dot(act, packed, scales, k, n, *, first_block=0, scale_words=None):
    """:func:`_block_dot` for a visit of at most ``NARROW_ROWS`` rows (``KernelConfig.routed_expert_narrow_shapes``).

    Each ``NARROW_TILE``-wide dot gives every row its ``NARROW_GROUPS`` blocks on the sublanes of one f32 tile (row-major masked rows),
    so one multiply by an aligned load of the blocks' scale rows and one add serve all of them: the accumulator holds per row
    ``NARROW_GROUPS`` running sums (sublane ``g``: the blocks ``g`` mod ``NARROW_GROUPS`` in order), combined at the end by a fixed tree.
    The products and scales are :func:`_block_dot`'s; the f32 block sum is reassociated (not bit-exact with it), and the pops and
    epilogue fall by the four row groups of a ``TILE``-row pass that a one- or two-row visit leaves empty.

    ``scale_words`` (a gate/up entry's ``GU_SCALE_ROWS`` repacked scale rows, ``scales`` unused): each dot's multipliers straight from
    the bytes (its blocks are eight rows of one byte plane), so the visit need not expand the entry's scales first.
    """
    rows = act.shape[0]
    acc = jnp.zeros((rows * NARROW_GROUPS, n), F32)
    parts = packed if isinstance(packed, tuple) else (packed,)
    start = 0
    while start < k:
        size = min(DOT_BLOCK, k - start)
        values = jnp.concatenate(
            [pltpu.bitcast(part[start // 8 : (start + size) // 8, :], jnp.float4_e2m1fn) for part in parts], axis=1
        ).astype(FP8)
        a = act[:, start : start + size]
        for off in range(0, size, NARROW_TILE):
            width = min(NARROW_TILE, size - off)
            blocks = width // BLOCK
            part = lax.dot_general(
                _narrow_masked(a, off, width), values[off : off + width], (((1,), (0,)), ((), ())), preferred_element_type=F32,
            )
            row = first_block + (start + off) // BLOCK
            if scale_words is None:
                scale = scales[pl.ds(row, blocks), :]
            else:
                assert blocks == NARROW_GROUPS and row % NARROW_GROUPS == 0, (row, blocks)
                word = scale_words[pl.ds(row % GU_SCALE_ROWS, blocks), :]
                scale = lax.bitcast_convert_type(_byte_to_f32_bits(word, row // GU_SCALE_ROWS), F32)
            if blocks < NARROW_GROUPS:  # the empty groups' partials are zero: scale them by zero, not by rows past the blocks
                scale = jnp.concatenate([scale, jnp.zeros((NARROW_GROUPS - blocks, n), F32)], axis=0)
            acc = acc + part * jnp.concatenate([scale] * rows, axis=0)
        start += size
    acc = acc.reshape(rows, NARROW_GROUPS, n)
    width = NARROW_GROUPS
    while width > 1:  # fixed pairwise tree over the groups: g + g + width / 2
        width //= 2
        acc = acc[:, :width] + acc[:, width : 2 * width]
    return acc[:, 0]


def _block_dot_rows(act, packed, scale_tile, k, n, *, adt, stage, first_block=0, row_tiles=False):
    """:func:`_block_dot` of ``r = act.shape[0]`` (``ROW_PACK_ROWS``) rows: the same block products, scaled by the same multipliers and
    summed in the same block order, without the padding rows' work.

    ``scale_tile(row, c)``: the f32 multipliers ``[8, 128]`` of rows ``row .. row + 7`` (``row % 8 == 0``) and column tile ``c``, row
    ``first_block + b`` for block ``b`` as in :func:`_block_dot`. One dot takes the blocks whose multipliers share an aligned 8-row tile
    against ``8 // r`` column tiles, its LHS rows each one row masked to one block, so the blocks' partials land in the sublanes of the
    MXU result tiles. Scaled and stored with a sublane stride, block ``b``'s partials of every (column tile, row) slot land in one
    whole stage tile (``8 // r`` column tiles x ``r`` rows), so one load and one add accumulate it.

    * ``r = 1``: result tile ``c`` holds the eight blocks in sublanes (scaled by the plain multiplier tile), stored with stride 8.
    * ``r`` in 2, 4 (pairs of rows ``2 p``, ``2 p + 1``): result tile ``(p, h, c)`` holds blocks ``4 h .. 4 h + 3`` of both rows of the
      pair, sublane ``2 t + e`` block ``4 h + t`` of row ``2 p + e``, scaled by the multiplier tile with its rows gathered to match.
      Stored with stride 4: a stride-8 store spans eight tiles and issues as two stores, a stride-4 one as one.

    ``stage``: ``ROW_STAGE_SLOTS`` f32 refs ``[64, 128]``, the dots' store regions in turn.

    ``row_tiles``: the result as ``[r, n / 128, 128]``, row ``j``'s column tile ``c`` in sublane ``c`` (``_stream``'s ``pass_out`` layout),
    taken straight from the accumulators, whose sublanes already hold column tiles; otherwise ``[r, n]``.
    """
    r = act.shape[0]
    assert r in (1, 2, 4), r
    group, ntiles, nblocks = 8 // r, n // 128, k // BLOCK
    pairs = r // 2

    def slot_of(cl, j):  # the stage sublane of (column tile cl of the chunk, row j)
        return cl * pairs + j // 2 + 4 * (j % 2) if pairs else cl

    tiles, b = [], 0  # (first block, blocks, aligned multiplier row, sublane of the first block)
    while b < nblocks:
        slot = (first_block + b) % 8
        nb = min(8 - slot, nblocks - b)
        tiles.append((b, nb, first_block + b - slot, slot))
        b += nb
    chunks = [(c0, min(group, ntiles - c0)) for c0 in range(0, ntiles, group)]
    a = act.astype(F32)
    accs = [jnp.zeros((8, 128), F32) for _ in chunks]
    lhs = {}

    def lhs_of(ti):  # [8 r, w]: each row one row of ``act`` masked to one block (zero if outside the dot's blocks)
        if ti not in lhs:
            b0, nb, _, slot = tiles[ti]
            w = nb * BLOCK
            row = lax.broadcasted_iota(I32, (8 * r, 1), 0)
            lane = lax.broadcasted_iota(I32, (8 * r, w), 1) // BLOCK

            def rows_of(j):
                return jnp.broadcast_to(a[j : j + 1, BLOCK * b0 : BLOCK * b0 + w], (8, w))

            if pairs:  # row 16 p + 8 h + 2 t + e: row 2 p + e, block 4 h + t
                both = [jnp.where(row[:8] % 2 == 0, rows_of(2 * p), rows_of(2 * p + 1)) for p in range(pairs)]
                x = jnp.concatenate([pair for pair in both for _ in range(2)], axis=0)
                block = row % 16 // 8 * 4 + row % 8 // 2
            else:  # row s: block s
                x, block = rows_of(0), row
            lhs[ti] = jnp.where(lane == block - slot, x, 0.0).astype(adt)
        return lhs[ti]

    # the outer loop runs over the fewer of the two, so the live accumulators or masked operands stay few; each accumulator still
    # takes its blocks in order
    if len(chunks) > len(tiles):
        steps = [(ti, ci) for ci in range(len(chunks)) for ti in range(len(tiles))]
    else:
        steps = [(ti, ci) for ti in range(len(tiles)) for ci in range(len(chunks))]
    sub = lax.broadcasted_iota(I32, (8, 128), 0)
    for step, (ti, ci) in enumerate(steps):
        (b0, nb, row, slot), (c0, nc) = tiles[ti], chunks[ci]
        values = pltpu.bitcast(packed[BLOCK * b0 // 8 : BLOCK * (b0 + nb) // 8, pl.ds(128 * c0, 128 * nc)], jnp.float4_e2m1fn)
        part = lax.dot_general(lhs_of(ti), values.astype(FP8), (((1,), (0,)), ((), ())), preferred_element_type=F32)
        region = stage[step % ROW_STAGE_SLOTS]
        for cl in range(nc):
            cols = slice(128 * cl, 128 * cl + 128)
            tile_scales = scale_tile(row, c0 + cl)
            if not pairs:  # sublane s of column tile cl to row 8 s + cl
                region[pl.ds(cl, 8, stride=8), :] = part[:, cols] * tile_scales
                continue
            for h in range(2):
                if 4 * h + 4 <= slot or 4 * h >= slot + nb:  # no block of the dot in this half
                    continue
                scales = jnp.take_along_axis(tile_scales, 4 * h + sub // 2, axis=0, mode="promise_in_bounds")
                for p in range(pairs):  # sublane 2 t + e to row 32 h + 8 t + slot_of(cl, 2 p + e)
                    region[pl.ds(32 * h + slot_of(cl, 2 * p), 8, stride=4), :] = part[16 * p + 8 * h : 16 * p + 8 * h + 8, cols] * scales
        for bi in range(nb):  # stage sublanes past the chunk's slots add stale rows, which the result drops
            accs[ci] = accs[ci] + region[pl.ds(8 * (slot + bi), 8), :]
    if row_tiles:  # row j's column tiles of a chunk are its sublanes slot_of(0, j) .. slot_of(group - 1, j)
        assert r in (1, 2), r  # (at r = 4 they interleave)
        return jnp.stack(
            [jnp.concatenate([acc[slot_of(0, j) : slot_of(0, j) + group] for acc in accs], axis=0)[:ntiles] for j in range(r)]
        )
    if pairs:  # each chunk's rows in (column tile, row) order
        q = lax.broadcasted_iota(I32, (8, 128), 0)
        order = (q // r) * pairs + (q % r) // 2 + 4 * (q % 2)
        accs = [jnp.take_along_axis(acc, order, axis=0, mode="promise_in_bounds") for acc in accs]
    return jnp.concatenate([accs[ci][cl * r : cl * r + r] for ci, (_, nc) in enumerate(chunks) for cl in range(nc)], axis=1)


_ADT = FP8


GATE_UP_SCALE_ROWS = GU_BLOCKS  # expanded gate/up multipliers of an entry, one row per block
DOWN_SCALE_ROWS = 3 * DN_SCALE_ROWS  # expanded down multipliers of both entries: row 12 h + b, block b of entry h


def _expand_scales(gate_up_ring, down_ring, gate_up_scales, down_scales, slot, gate_up=True):
    """The repacked layout's scale rows of ``slot`` -> f32 multipliers: gate/up row ``b`` of an entry, natural block ``b``; down rows as
    ``DOWN_SCALE_ROWS`` (see :mod:`routed_expert_layout` for the encodings). Native rings: the same multipliers from Kimi's E8M0 bytes
    (an E8M0 exponent is the f32 exponent field), entry ``h`` taking the gate and up columns ``[h * WS, (h + 1) * WS)`` of their halves.
    ``gate_up`` False (repacked): the down multipliers only (a narrow visit reads the gate/up bytes itself)."""
    if not REPACKED:
        gate_up_bytes, down_bytes = gate_up_ring[1], down_ring[1]
        for entry in range(NSL):
            for half in range(2):
                exponents = gate_up_bytes[slot, :, pl.ds(half * NSL * WS + entry * WS, WS)].astype(jnp.uint32)
                gate_up_scales[entry, :, pl.ds(half * WS, WS)] = lax.bitcast_convert_type(exponents << 23, F32)
        down_scales[...] = lax.bitcast_convert_type(down_bytes[slot].astype(jnp.uint32) << 23, F32)
        return
    for entry in range(NSL if gate_up else 0):
        word = gate_up_ring[slot, entry, pl.ds(K // 8, GU_SCALE_ROWS), :]
        for j in range(4):
            rows = min(GU_SCALE_ROWS, GU_BLOCKS - j * GU_SCALE_ROWS)
            gate_up_scales[entry, pl.ds(j * GU_SCALE_ROWS, rows), :] = lax.bitcast_convert_type(
                _byte_to_f32_bits(word[:rows], j), F32)
    word = down_ring[slot, pl.ds(NSL * WS // 8, DN_SCALE_ROWS), :]
    for plane, bits in enumerate((word & jnp.uint32(255 << 23), word << 23, (word >> 9) << 23)):
        down_scales[pl.ds(plane * DN_SCALE_ROWS, DN_SCALE_ROWS), :] = lax.bitcast_convert_type(bits, F32)


def _gate_up_scale_tile(gate_up_ring, slot, entry):
    """:func:`_block_dot_rows`'s ``scale_tile`` of an entry's gate/up, straight from its scale rows in the ring (as
    :func:`_expand_scales` expands them)."""

    def tile(row, c):
        word = gate_up_ring[slot, entry, pl.ds(K // 8 + row % GU_SCALE_ROWS, 8), pl.ds(128 * c, 128)]
        return lax.bitcast_convert_type(_byte_to_f32_bits(word, row // GU_SCALE_ROWS), F32)

    return tile


def _down_scale_tile(down_ring, slot):
    """:func:`_block_dot_rows`'s ``scale_tile`` of an expert's down (rows as ``DOWN_SCALE_ROWS``), straight from the ring."""

    def tile(row, c):
        word = down_ring[slot, pl.ds(NSL * WS // 8, DN_SCALE_ROWS), pl.ds(128 * c, 128)]
        plane = row // DN_SCALE_ROWS
        bits = word & jnp.uint32(255 << 23) if plane == 0 else word << 23 if plane == 1 else (word >> 9) << 23
        return lax.bitcast_convert_type(bits, F32)

    return tile


class _SplitEntries:
    """Per-entry buffers in separate allocations, indexed like one ``[entry, ...]`` ref (``x[entry, ...] = v``, ``x.at[entry]``)."""

    def __init__(self, *entries):
        self.at = entries

    def __setitem__(self, index, value):
        self.at[index[0]][index[1:]] = value


def _gate_up_activation(lhs, row_scale, gate_up_ring, gate_up_scales, slot, entry, stage=None, narrow=False):
    """Gate/up dot of one entry and the gated activation: ``[rows, WS]`` f32 (bf16 rounded, as Kimi's loop does). ``narrow``: the dot
    of :func:`_narrow_block_dot`, over the repacked layout with the multipliers read from the ring's scale rows (no expansion). With
    ``stage``: :func:`_block_dot_rows`, its multipliers read from the ring (``gate_up_scales`` is not read)."""
    if REPACKED:
        packed = gate_up_ring.at[slot, entry, pl.ds(0, K // 8), :]
    else:  # the entry's gate and up columns of the native array as one operand (the same dot)
        packed = tuple(gate_up_ring[0].at[slot, :, pl.ds(half * NSL * WS + entry * WS, WS)] for half in range(2))
    if narrow:
        words = gate_up_ring.at[slot, entry, pl.ds(K // 8, GU_SCALE_ROWS), :] if REPACKED else None
        r = _narrow_block_dot(lhs, packed, gate_up_scales.at[entry], K, 2 * WS, scale_words=words)
    elif stage is not None:
        assert REPACKED
        r = _block_dot_rows(lhs, packed, _gate_up_scale_tile(gate_up_ring, slot, entry), K, 2 * WS, adt=_ADT, stage=stage)
    else:
        r = _block_dot(lhs, packed, gate_up_scales.at[entry], K, 2 * WS, dot_tile=GATE_UP_DOT_TILE, adt=_ADT)
    r = (r * row_scale).astype(BF16).astype(F32)
    return _gated_activation(r[:, :WS], r[:, WS:]).astype(BF16).astype(F32)


def _down(act, down_ring, down_scales, slot, entry, stage=None, narrow=False):
    """Down dot of one entry: ``[rows, K]`` f32. ``narrow``: the dot of :func:`_narrow_block_dot`. With ``stage``: as
    :func:`_gate_up_activation`, in row tiles ``[rows, KS, 128]``."""
    q, s = _quantize(act)
    packed = (down_ring if REPACKED else down_ring[0]).at[slot, pl.ds(entry * (WS // 8), WS // 8), :]
    if narrow:
        return _narrow_block_dot(q, packed, down_scales, WS, K, first_block=entry * DN_BLOCKS) * s
    if stage is not None:
        assert REPACKED
        scale_tile = _down_scale_tile(down_ring, slot)
        res = _block_dot_rows(q, packed, scale_tile, WS, K, adt=_ADT, stage=stage, first_block=entry * DN_BLOCKS, row_tiles=True)
        return res * s.reshape(-1, 1, 1)
    return _block_dot(q, packed, down_scales, WS, K, dot_tile=256, adt=_ADT, first_block=entry * DN_BLOCKS) * s


def _lane_major(x, m, fill=0):
    """[m, c] (m <= 128 tokens) -> [128 rows, 128 token lanes]: row s is column s of every token."""
    return jnp.pad(x, ((0, 128 - m), (0, 128 - x.shape[1])), constant_values=fill).T


def _token_rows(m: int) -> int:
    """Rows of the per-expert token table: one per token an expert can receive (all ``m``), the count row, padded to a multiple of 8. The
    gathered path (``DIRECT_TOKENS``) reads a whole pass of ``TILE`` rows from it, so it has at least that many; the last step of
    :func:`_expert_tables`' loop may write ``TABLE_ROWS - 2`` rows past the count row."""
    return -(-((max(m, TILE) if DIRECT_TOKENS and m > PRECOPY_MAX else m) + max(1, TABLE_ROWS - 1)) // 8) * 8


def _route_masks(m, selections, probabilities, counts, totals, weights_ref, hot=None):
    """The routing weights and, per half of the batch, the ``[128 tokens, 128 experts]`` int32 mask of the (token, expert) picks.

    ``selections`` ``[m, SEL]`` int32: local expert ids, the first ``counts[t]`` slots of token ``t`` valid. Writes
    ``weights_ref [NLP, 128 * halves]`` (weight of token ``t`` in expert ``e``: summed probability over its slots / ``totals[t]``). The token axis
    is one 128-lane tile, so above 128 tokens the tables are built per half of the batch (``halves`` = ceil(m / 128)).
    ``hot`` (``[m, 128]`` FP32, ``expert_replicas.hot_routes``): also the picks of the hot local experts and replica slots, lane ``e``
    the probability where token ``t`` picked expert ``e`` (-1: not); ``weights_ref`` then has a row for each of them.
    """
    slots = selections.shape[1]
    halves = -(-m // TOKEN_LANES)
    experts = weights_ref.shape[0]
    expert = lax.broadcasted_iota(I32, (experts, 128), 0)
    lane = lax.broadcasted_iota(I32, (experts, 128), 1)
    remaining = []
    for h in range(halves):
        lo, n = h * TOKEN_LANES, min(TOKEN_LANES, m - h * TOKEN_LANES)
        rows = slice(lo, lo + n)
        selection_t = _lane_major(selections[rows], n)
        probability_t = _lane_major(probabilities[rows], n)
        count_row = _lane_major(jnp.broadcast_to(counts[rows][:, None], (n, 128)), n)[0:1, :]
        total_row = _lane_major(jnp.broadcast_to(totals[rows][:, None], (n, 128)), n, 1.0)[0:1, :]
        hit = jnp.zeros((experts, 128), jnp.bool_)
        weight = jnp.zeros((experts, 128), F32)
        for s in range(slots):
            match = (selection_t[s : s + 1, :] == expert) & (s < count_row)
            hit = hit | match
            weight = weight + jnp.where(match, probability_t[s : s + 1, :], 0.0)
        if hot is not None:  # one pick a (token, hot expert): the weight is its probability, as from its slot
            hot_t = _lane_major(hot[rows], n, -1.0)[:experts]
            hit = hit | (hot_t >= 0.0)
            weight = weight + jnp.where(hot_t >= 0.0, hot_t, 0.0)
        picked = hit & (lane < n)
        weights_ref[:, h * TOKEN_LANES : (h + 1) * TOKEN_LANES] = jnp.where(picked, weight * (1.0 / total_row), 0.0)
        mask = picked.astype(I32)
        if experts < 128:
            mask = jnp.concatenate([mask, jnp.zeros((128 - experts, 128), I32)], axis=0)
        remaining.append(mask.T)
    return remaining


def _route_masks_of_picks(m, local_experts, probabilities, owned, totals, weights_ref):
    """:func:`_route_masks` from the routes as picks (``_stream``'s ``route_picks``), already lane-major: half ``h``'s rows
    ``[SEL h, SEL (h + 1))`` of ``local_experts``, ``probabilities`` and ``owned`` hold pick ``p`` of token ``128 h + t`` in lane ``t``, row
    ``h`` of ``totals`` its probability total. A token's owned picks in pick order are its slots, and a pick it does not own adds a zero,
    so the weights are :func:`_route_masks`' bits."""
    halves = -(-m // TOKEN_LANES)
    slots = local_experts.shape[0] // halves
    experts = weights_ref.shape[0]
    expert = lax.broadcasted_iota(I32, (experts, 128), 0)
    lane = lax.broadcasted_iota(I32, (experts, 128), 1)
    remaining = []
    for h in range(halves):
        n = min(TOKEN_LANES, m - h * TOKEN_LANES)
        hit = jnp.zeros((experts, 128), jnp.bool_)
        weight = jnp.zeros((experts, 128), F32)
        for p in range(h * slots, (h + 1) * slots):
            match = (local_experts[p : p + 1, :] == expert) & (owned[p : p + 1, :] != 0)
            hit = hit | match
            weight = weight + jnp.where(match, probabilities[p : p + 1, :], 0.0)
        picked = hit & (lane < n)
        weights_ref[:, h * TOKEN_LANES : (h + 1) * TOKEN_LANES] = jnp.where(picked, weight * (1.0 / totals[h : h + 1, :]), 0.0)
        mask = picked.astype(I32)
        if experts < 128:
            mask = jnp.concatenate([mask, jnp.zeros((128 - experts, 128), I32)], axis=0)
        remaining.append(mask.T)
    return remaining


def _expert_counts(m, selections, probabilities, counts, totals, weights_ref, hot=None, picks=False):
    """The gathered path's routes: writes the weights of :func:`_route_masks` and returns its per-half masks and their ``[1, 128]`` count
    row (lane ``e``: the tokens of expert ``e`` in both halves of the batch). ``picks``: the routes as
    :func:`_route_masks_of_picks` takes them."""
    if picks:
        assert hot is None, "route picks carry no hot routes"
        remaining = _route_masks_of_picks(m, selections, probabilities, counts, totals, weights_ref)
    else:
        remaining = _route_masks(m, selections, probabilities, counts, totals, weights_ref, hot)
    return remaining, sum(jnp.sum(r, axis=0, keepdims=True) for r in remaining)


TABLE_KEY = MAX_ROWS  # :func:`_expert_tables`' key of a pick: rank * TABLE_KEY + token
_NO_TOKEN = float(1 << 20)  # an expert's row past its count
TABLE_ROWS = 4  # rows of the token table one step of :func:`_expert_tables`' loop selects, their reductions side by side


def _expert_tables(m, remaining, counts_row, tokens_ref):
    """Expert-major tables from :func:`_expert_counts`: ``tokens_ref [_token_rows(m), 128]`` (row ``k`` lane ``e``: the ``k``-th smallest
    token of expert ``e``; row ``m``: their count). Rows past the hottest expert's count are not read. The experts' token lists and
    counts span both halves of the batch.

    A pick's rank among its expert's tokens is an exclusive prefix count over the tokens (a log-step scan), so the rows do not wait on each
    other: row ``k`` takes, per expert, the smallest key ``rank * TABLE_KEY + token`` of rank
    ``k`` or more, which is its rank-``k`` token's (an expert's keys rise with its tokens). The keys are integers exact in f32, whose
    minimum is one op (the int32 one a compare and a select).
    """
    keys, before = [], jnp.zeros((1, 128), I32)  # before: lane e, the tokens of expert e in the halves before this one
    for h, r in enumerate(remaining):
        rows = -(-min(TOKEN_LANES, m - h * TOKEN_LANES) // 8) * 8  # the half's tokens: the rows past them pick nothing
        token = lax.broadcasted_iota(I32, (rows, 128), 0)
        picked = r[:rows]
        upto = picked  # a log-step scan over the tokens: lane e, the tokens up to this one that picked e
        # (pltpu.roll moves rows to higher indices, as jnp.roll does)
        shift = 1
        while shift < rows:
            upto = upto + jnp.where(token >= shift, pltpu.roll(upto, shift, 0), 0)
            shift *= 2
        rank = upto - picked + before
        keys.append(jnp.where(picked > 0, (rank * TABLE_KEY + token + h * TOKEN_LANES).astype(F32), _NO_TOKEN))
        before = before + jnp.sum(r, axis=0, keepdims=True)

    def extract(step, carry):  # TABLE_ROWS rows of the hottest expert's tokens: each expert's k-th smallest token
        for u in range(TABLE_ROWS):
            k = step * TABLE_ROWS + u
            floor = k.astype(F32) * TABLE_KEY
            firsts = [jnp.min(jnp.where(key >= floor, key, _NO_TOKEN), axis=0, keepdims=True) for key in keys]
            first = firsts[0]
            for f in firsts[1:]:
                first = jnp.minimum(first, f)
            tokens_ref[pl.ds(k, 1), :] = jnp.where(first < _NO_TOKEN, first - floor, _NO_TOKEN).astype(I32)
        return carry

    # a step's rows past the hottest count hold _NO_TOKEN, or are the count row and final_groups' order rows, written after it
    lax.fori_loop(0, (jnp.max(counts_row) + TABLE_ROWS - 1) // TABLE_ROWS, extract, 0)
    tokens_ref[m : m + 1, :] = counts_row


def _visit_order(tokens_smem, table_smem, token_count, fill_rows, *, split=False, experts=EXPERTS):
    """Scalar loop over the experts: the visit list (``table_smem[3]``: expert ids with tokens, ascending), where each expert's rows start
    (``[4]``) and, through ``fill_rows(expert, first_row, count)``, its token rows
    (``[1]``). Returns (visits, total rows).

    ``split``: the same tables in two loops, a scan over the experts for the list and the row starts that unrolls
    (nothing in it but the two counters), then the token rows visit by visit, so the empty experts cost no row loop."""

    def per_expert(e, carry):
        visit, row = carry
        count = tokens_smem[token_count, e]
        table_smem[3, visit] = e
        table_smem[4, visit] = row
        if not split:
            fill_rows(e, row, count)
        return visit + (count > 0).astype(I32), row + count

    visits, rows = lax.fori_loop(0, experts, per_expert, (jnp.int32(0), jnp.int32(0)), **({"unroll": 8} if split else {}))
    table_smem[4, visits] = rows
    table_smem[5, 0] = visits
    if split:

        def per_visit(j, c):
            e = table_smem[3, j]
            fill_rows(e, table_smem[4, j], tokens_smem[token_count, e])
            return c

        lax.fori_loop(0, visits, per_visit, 0)


def _compact_counts(m, selections, probabilities, counts, totals, weights_ref, hot=None):
    """The compact path's routes: writes the weights of :func:`_route_masks` and returns the ``[128 tokens, 128 experts]`` int32 mask of the
    picks and its ``[1, 128]`` count row (lane ``e``: the tokens of expert ``e``), all the ring's first loads need."""
    assert m <= TOKEN_LANES, m
    (picked,) = _route_masks(m, selections, probabilities, counts, totals, weights_ref, hot)
    return picked, jnp.sum(picked, axis=0, keepdims=True)


def _compact_tables(picked, counts_row, table_ref):
    """The compact path's tables from :func:`_compact_counts`, with vector ops only (no scalar loop over the experts or their rows). Writes
    rows of ``table_ref [8, W]`` (``W``: a multiple of 128 that covers every routed row): ``[1]``, the token of each expert-major routed row
    (the experts in ascending id, each one's tokens ascending; lanes past the routed rows' 128-lane tile are not written); ``[3]``, the visit
    list (expert ids with tokens, ascending); ``[4]``, where each visit's rows start, and at entry ``visits`` the routed rows' count; ``[5]``,
    ``visits``.

    The k-th row of expert ``e`` holds the token of rank ``k`` among the tokens that picked ``e``; ranks (an exclusive prefix count over the
    tokens) and each row's rank are picked out with 0/1 matmuls, whose sums have one nonzero term below 128, so they are exact.
    """
    sub = lax.broadcasted_iota(I32, (128, 128), 0)
    lane = lax.broadcasted_iota(I32, (128, 128), 1)
    lane_row = lax.broadcasted_iota(I32, (1, 128), 1)
    touched_row = (counts_row > 0).astype(I32)
    visits, total = jnp.sum(touched_row), jnp.sum(counts_row)
    # Expert-major columns (sublane e): where expert e's rows start and end, and its visit index.
    start_col = jnp.sum(jnp.where(lane < sub, counts_row, 0), axis=1, keepdims=True)
    end_col = jnp.sum(jnp.where(lane <= sub, counts_row, 0), axis=1, keepdims=True)
    visit_col = jnp.sum(jnp.where(lane < sub, touched_row, 0), axis=1, keepdims=True)
    is_visit = (end_col > start_col) & (visit_col == lane)  # [expert, visit]
    table_ref[3:4, 0:128] = jnp.sum(jnp.where(is_visit, sub, 0), axis=0, keepdims=True)
    table_ref[4:5, 0:128] = jnp.sum(jnp.where(is_visit, start_col, 0), axis=0, keepdims=True) + jnp.where(lane_row == visits, total, 0)
    table_ref[5:6, 0:128] = jnp.broadcast_to(visits, (1, 128))
    rank = lax.dot_general((lane < sub).astype(BF16), picked.astype(BF16), (((1,), (0,)), ((), ())), preferred_element_type=F32)
    code = jnp.where(picked > 0, rank, -1.0).astype(BF16)  # [token, expert]: its rank among the expert's tokens, -1 if not picked
    for lo in range(0, table_ref.shape[1], 128):

        @pl.when(lo < total)
        def _(lo=lo):
            row = lo + lane_row
            in_expert = (start_col <= row) & (row < end_col)  # [expert, row]
            row_start = jnp.sum(jnp.where(in_expert, start_col, 0), axis=0, keepdims=True)
            row_code = lax.dot_general(code, in_expert.astype(BF16), (((1,), (0,)), ((), ())), preferred_element_type=F32)
            match = row_code == (row - row_start).astype(F32)  # [token, row]
            table_ref[1:2, lo : lo + 128] = jnp.sum(jnp.where(match, sub, 0), axis=0, keepdims=True)


def _visit_list(tokens_smem, table_smem, token_count, experts=EXPERTS):
    """The visit list alone (``table_smem[3]``: expert ids with tokens, ascending) and its length (``[5, 0]``), for the path that reads its
    token rows straight from ``tokens_smem``. A scan with nothing to carry but the visit count, so the loop unrolls: eight experts' loads,
    compares and stores are in flight together (the expert id is stored at the current visit slot whether or not the expert has tokens, and
    the next one overwrites it)."""

    def per_expert(e, visit):
        count = tokens_smem[token_count, e]
        table_smem[3, visit] = e
        return visit + (count > 0).astype(I32)

    visits = lax.fori_loop(0, experts, per_expert, jnp.int32(0), unroll=8)
    table_smem[5, 0] = visits
    # The entry after the last visit, which the last visit stages as the next one's (unused) rows: when the last expert has
    # tokens the scan leaves it unwritten, and an id out of range would read past the token table.
    table_smem[3, visits] = jnp.int32(0)


def _visit_list_vector(counts_row, table_ref):
    """``_visit_list`` with vector ops (no scalar scan over the experts), without hot routes: ``table_ref[3]`` lanes 0-127, the expert
    ids with tokens, ascending, then zeros (the entry after the last visit, which the last visit stages as the next one's unused rows, is a
    valid id); ``[5]``, their number.

    Visit ``v``'s expert is the number of experts whose inclusive count of touched experts is at most ``v``: a log-step scan of the counts
    along the lanes, then a binary search of each lane's ``v`` in them, all in one vreg (lane gathers, no transposes)."""
    lane = lax.broadcasted_iota(I32, (8, 128), 1)
    touched = jnp.broadcast_to((counts_row > 0).astype(I32), (8, 128))
    up_to = touched  # lane e: the touched experts up to e (pltpu.roll moves lanes to higher indices, as jnp.roll does)
    shift = 1
    while shift < 128:
        up_to = up_to + jnp.where(lane >= shift, pltpu.roll(up_to, shift, 1), 0)
        shift *= 2
    expert = jnp.zeros((8, 128), I32)  # lane v: the experts whose count is at most v, found a power of two at a time
    step = 64
    while step:
        wider = expert + step
        expert = jnp.where(jnp.take_along_axis(up_to, wider - 1, axis=1, mode="promise_in_bounds") <= lane, wider, expert)
        step //= 2
    visits = jnp.sum(touched[0:1, :])
    table_ref[3:4, 0:128] = jnp.where(lane < visits, expert, 0)[0:1, :]
    table_ref[5:6, 0:128] = jnp.broadcast_to(visits, (1, 128))


def _visit_list_reduced(counts_row, table_ref):
    """:func:`_visit_list_vector`'s table rows from cross-lane reductions instead of its serial scan and search, whose fourteen
    dependent lane rotations and gathers each wait out the cross-lane unit's latency: sublane ``e`` counts the touched experts below
    ``e``, and visit ``v`` sums the one touched expert that counts ``v`` (zero past the visits). The same integers. Eight experts a
    block and REDUCED_VISIT_TRIPS loop trips of the blocks, so few vregs are live at once."""
    sub = lax.broadcasted_iota(I32, (8, 128), 0)
    lane = lax.broadcasted_iota(I32, (8, 128), 1)
    touched_row = (counts_row > 0).astype(I32)
    blocks = 128 // 8 // REDUCED_VISIT_TRIPS

    def trip(i, expert_row):
        for block in range(blocks):
            expert = sub + (i * blocks + block) * 8
            below = jnp.sum(jnp.where(lane < expert, touched_row, 0), axis=1, keepdims=True)  # the touched experts below each
            touched = jnp.sum(jnp.where(lane == expert, touched_row, 0), axis=1, keepdims=True) > 0
            expert_row = expert_row + jnp.sum(jnp.where(touched & (below == lane), expert, 0), axis=0, keepdims=True)
        return expert_row

    table_ref[3:4, 0:128] = lax.fori_loop(0, REDUCED_VISIT_TRIPS, trip, jnp.zeros((1, 128), I32))
    table_ref[5:6, 0:128] = jnp.broadcast_to(jnp.sum(touched_row), (1, 128))


def _group_order(m, group, selections, counts, ref, row, hot=None, picks=None):
    """``final_groups``' order: the groups of ``group`` consecutive tokens sorted by the last local expert any of their tokens picked (ties by
    group). Writes lanes 0-127 of ``ref[row]`` (lane ``r``: the ``r``-th group) and ``ref[row + 1]`` (lane ``r``: its last expert, -1 if its
    tokens picked none). The visits run in ascending expert id, so a group's output rows are final once the visit of that expert has
    accumulated. ``hot`` (:func:`_route_masks`'): the hot picks count too (local ids past the selections', so they come last). ``picks``
    (``_stream``'s ``route_picks``, one half): the routes read from them, already lane-major; a token's owned picks are its slots."""
    assert m <= TOKEN_LANES and m % group == 0, (m, group)
    groups = m // group
    if picks is not None:
        assert hot is None, "route picks carry no hot routes"
        local_experts, _, owned, _ = picks
        last = jnp.max(jnp.where(owned[...] != 0, local_experts[...], -1), axis=0, keepdims=True)  # lane t: token t's last expert
    else:
        selection_t = _lane_major(selections[0:m], m)
        count_row = _lane_major(jnp.broadcast_to(counts[0:m][:, None], (m, 128)), m)[0:1, :]
        last = jnp.full((1, 128), -1, I32)  # lane t: token t's last expert
        for s in range(selections.shape[1]):
            last = jnp.maximum(last, jnp.where(s < count_row, selection_t[s : s + 1, :], -1))
    sub = lax.broadcasted_iota(I32, (128, 128), 0)
    lane = lax.broadcasted_iota(I32, (128, 128), 1)
    if hot is not None:  # sublane e of the transpose: local expert e
        last = jnp.maximum(last, jnp.max(jnp.where(_lane_major(hot[0:m], m, -1.0) >= 0.0, sub, -1), axis=0, keepdims=True))
    after = jnp.int32(1 << 20)  # the padding groups' key: after every real group
    group_col = jnp.max(jnp.where((lane // group == sub) & (lane < m), last, -1), axis=1, keepdims=True)  # sublane g
    group_col = jnp.where(sub[:, 0:1] < groups, group_col, after)
    group_row = jnp.max(jnp.where(sub == lane, group_col, -after), axis=0, keepdims=True)  # lane g
    earlier = (group_col < group_row) | ((group_col == group_row) & (sub < lane))  # [g' sublane, g lane]: g' sorts before g
    at = jnp.sum(earlier.astype(I32), axis=0, keepdims=True) == sub  # [position sublane, g lane]
    order_col = jnp.sum(jnp.where(at, lane, 0), axis=1, keepdims=True)
    last_col = jnp.sum(jnp.where(at, group_row, 0), axis=1, keepdims=True)
    ref[row : row + 1, 0:128] = jnp.max(jnp.where(sub == lane, order_col, -after), axis=0, keepdims=True)
    ref[row + 1 : row + 2, 0:128] = jnp.max(jnp.where(sub == lane, last_col, -after), axis=0, keepdims=True)


def _group_sends(ref, order_row, groups):
    """``planned_sends``: lane ``j`` of ``ref[COMPACT_SENDS_ROW]``, how many groups of :func:`_group_order`'s order are final after visit
    ``j`` (``ref[3]``'s expert): those whose last expert is at most visit ``j``'s. The order is sorted by that expert, so they are its first
    ones, the groups ``final_groups``' check sends by visit ``j``."""
    sub = lax.broadcasted_iota(I32, (128, 128), 0)
    lane = lax.broadcasted_iota(I32, (128, 128), 1)
    last_col = jnp.max(jnp.where(sub == lane, ref[order_row + 1 : order_row + 2, 0:128], -(1 << 20)), axis=1, keepdims=True)  # sublane r
    final = (last_col <= ref[3:4, 0:128]) & (sub < groups)  # [order position, visit]
    ref[COMPACT_SENDS_ROW : COMPACT_SENDS_ROW + 1, 0:128] = jnp.sum(final.astype(I32), axis=0, keepdims=True)


def start_first_loads(selected_experts, local_route_counts, copy_expert, loads, hot=None, hot_routes=0):
    """Start the ring loads of the first ``loads`` visits of :func:`_stream` (its ``started_loads``) from the routes alone: the touched
    local experts in ascending id, the ones the stream's count row picks, each into the slot of its visit index.

    ``selected_experts`` ``[m, SEL]`` and ``local_route_counts`` ``[m]`` are the stream's routes; ``hot`` (with ``hot_routes`` replica
    slots) is its hot routes' ``[m, 128]`` lanes (``_route_masks``)."""
    m, slots = selected_experts.shape
    assert 0 < loads <= SLOTS and m > DENSE_MAX, (loads, m)
    lane = lax.broadcasted_iota(I32, (m, 128), 1)
    counts = local_route_counts[:, None]
    hit = jnp.zeros((m, 128), jnp.bool_)
    for s in range(slots):
        hit = hit | ((selected_experts[:, s : s + 1] == lane) & (s < counts))
    if hot is not None:
        hit = hit | ((hot[0:m] >= 0.0) & (lane < EXPERTS + hot_routes))
    touched = jnp.max(hit.astype(I32), axis=0, keepdims=True) > 0
    row = lax.broadcasted_iota(I32, (1, 128), 1)
    after = -1
    for u in range(loads):
        after = jnp.min(jnp.where(touched & (row > after), row, 1 << 20))

        @pl.when(after < 1 << 20)
        def _(u=u, expert=after):
            for cp in _ring_copies(copy_expert(expert, u)):
                cp.start()


def _check_shapes(m, gate_up_ring, down_ring, expert_input_size, expert_width, expert_output_size, slots=SLOTS):
    assert (expert_input_size, expert_width, expert_output_size) == (K, NSL * WS, K), (
        expert_input_size, expert_width, expert_output_size,
    )
    if not REPACKED:
        assert gate_up_ring[0].shape == (SLOTS, K // 8, 2 * NSL * WS), gate_up_ring[0].shape
        assert gate_up_ring[1].shape == (SLOTS, GU_BLOCKS, 2 * NSL * WS), gate_up_ring[1].shape
        assert down_ring[0].shape == (SLOTS, NSL * WS // 8, K), down_ring[0].shape
        assert down_ring[1].shape == (SLOTS, NSL * DN_BLOCKS, K), down_ring[1].shape
        return
    assert gate_up_ring.shape == (slots, NSL, GU_ROWS, 2 * WS), gate_up_ring.shape
    assert down_ring.shape == (slots, DN_ROWS, K), down_ring.shape
    assert 1 <= m <= MAX_ROWS, m


def _stream(
    latent_vmem, selected_experts, selected_probabilities, local_route_counts, probability_totals,
    gate_up_ring, down_ring, expert_output, copy_expert, *, expert_input_size, expert_width, expert_output_size, progress=None,
    before_latent=None, advance_latent=None, under_latent=None, after_latent=None, router_scores=None, sixteen_rows=False, early_setup=False,
    final_groups=None, hot_routes=0, narrow_rows=0, before_visit=None, advance_latent_ready=None, triple_passes=False, unrolled_quantize=False,
    reduced_visits=False, route_picks=None, two_row_passes=False, before_advance=None, tables_under_latent=False, started_loads=0,
    few_row_passes=False, quad_passes=False, planned_sends=False, compact_few_rows=False, latent_pieces=None, early_gate_up_loads=False, slots=SLOTS,
    lead_loads=LEAD_LOADS, lead_after_tables=False,
):
    """One layer of the routed-expert stream; see the module docstring. ``compact`` (a trace-time constant of ``m``) picks between the
    two row paths at the four places they differ: the compact row buffers, a pass's row fetch, the accumulator and
    the final write-out.

    ``before_latent`` (the caller's wait for the latent all-gather, still in flight when the stream starts) runs right before the first read
    of ``latent_vmem``. Everything ahead of it depends only on the routing (the tables, the visit order, the first ring loads), so it runs
    under the gather: about 18 us of the layer's front end at B128 DP2, against about 6 us of this work. ``advance_latent`` (the staged
    gather's last forwarding stage) runs after the visit order, before the ring loads past the lead ones are queued, so its remote copies do not wait behind
    them; with ``advance_latent_ready`` (a predicate: its receives have landed) it runs at the first setup checkpoint where that holds, and
    there only if none did. ``before_advance`` runs once right before ``advance_latent``'s checkpoint after the visit order, where a
    core whose stage-two receives land last waits for them. ``latent_pieces`` (``(count, piece)``, with ``advance_latent_ready``:
    work that reads no latent, ``piece(i)`` for a traced ``i`` in ``range(count)``) runs its pieces in that wait, right after
    ``before_advance``, as long as ``advance_latent`` has neither run nor become ready, and the rest after the ring loads, before
    ``under_latent``: a piece holds up the stage-three forwards and the ring loads by at most itself. Both are loops over one
    piece's code: an unrolled copy of all of them grows the layer loop by overlays.
    ``under_latent`` (work that reads no latent: the shared-expert reduction's encode) runs after the ring loads, before the wait;
    the gathered path zeroes ``expert_output`` only after it, because until then that buffer still holds the shared activation.
    ``after_latent`` runs once the gather has landed (the shared-expert reduction's sends start there, off the gather's links).

    ``router_scores`` (the router's ``[m, 1024]`` f32 score workspace, free once the routes are selected): at 128 rows entry 0's expanded
    gate/up scales live in its first ``2 * WS`` lanes instead of in the stream's own scratch.

    ``sixteen_rows``: an expert of more than ``TILE`` rows runs its passes in pairs, ``PAIR`` rows a pass (one dot per weight tile
    for both halves, so the weights are converted and pushed once for both), and an odd last pass alone. A row's products, scales
    and sums are those of its ``TILE``-row pass, so the outputs are the same. With ``triple_passes`` the odd last pass and the pair before
    it run as one ``TRIPLE``-row pass instead (the weights converted and pushed once for 24 rows rather than twice). With ``quad_passes``
    as well, an expert of four or more passes runs its leading passes ``QUAD`` rows a pass and the last two, three or five as a pair, a
    ``TRIPLE``-row pass or both (one conversion and push per 32 rows rather than two). A gathered
    single-pass visit of at most ``max(ROW_PACK_ROWS)`` rows (``WIDE_ROW_PACK_ROWS`` above ``ROW_PACK_MAX_M``) runs a pass of just those rows
    (:func:`_block_dot_rows`), with the same products and sums, unless ``narrow_rows`` is set. With ``two_row_passes`` (above
    ``ROW_PACK_MAX_M``) the row packs are ``TWO_ROW_PACK_ROWS``: a 1-row visit runs the 2-row pass, its padding row's result dropped. ``few_row_passes``: such a visit runs
    that pass without ``sixteen_rows`` too, on either row path; the other visits run ``TILE``-row passes.

    ``before_visit(j, expert)`` (gathered path) runs at the top of visit ``j`` of ``expert``, after ``progress``: every expert below
    ``expert`` has been accumulated into ``expert_output``, so a row none of whose routes reaches ``expert`` holds its final sum.

    ``early_setup``: the setup before the first visit is shortened. The ring's first ``lead_loads`` loads start as soon as the count row
    exists, before the expert tables are built, their experts (the touched ones in ascending id, which the visit list repeats) picked from
    it with vector minima; the others still start after the visit order, so the lead loads do not share HBM with them while the setup runs
    (until the first visit, the layer waits for its weights); only the token table's rows up to the hottest expert's count (8-row blocks)
    and its count row's block go to SMEM (nothing reads the others); the compact path copies its rows four a loop step, the rows past the
    buffer's end cut from the loop's bound. The direct path takes the other ring loads' experts from the count row too and waits for the
    token table's SMEM copy only after ``under_latent`` and the zeroing, right before the latent, so the copy's latency runs under them.

    The compact path builds its tables with vector ops (:func:`_compact_tables`), so it has no token table and no scalar visit order.

    ``started_loads`` (with ``early_setup``): the caller has started the loads of the first ``started_loads`` visits
    (:func:`start_first_loads`), which the setup then does not start. Their weights have landed or nearly so by the time the count
    row exists, so ``lead_loads`` up to ``slots`` there keeps HBM busy through the setup instead of idle until the visit order.
    ``lead_after_tables`` (compact): the lead loads start right after :func:`_compact_tables` has read the route masks instead.

    ``tables_under_latent`` (with ``early_setup``, where the other ring loads can take their experts from the count row: the compact path, and
    the direct path without hot routes): the tables' SMEM copy is waited only after the latent's quantization, right before its first
    reader (the compact row copies, the first staged pass), so the copy's latency runs under the latent wait and the quantization.

    ``final_groups`` (``(group, send)``): as soon as a visit has accumulated the last expert of a group of ``group`` consecutive tokens,
    ``send(g, rows)`` gets that group's final ``[group, K]`` output rows (``g``: the group's index; the compact path's from its f32
    accumulator, which holds the values it writes to ``expert_output`` after the stream), so the caller can start their transfer while later
    experts stream; every group is sent by the time the stream returns (order: :func:`_group_order`).
    ``planned_sends`` (compact, with ``final_groups``): each visit's count of final groups is a table row built with the tables
    (:func:`_group_sends`) and read with the visit's other table entries, so a visit sends its groups in a counted loop instead of
    loading and comparing a group's last expert before each send; the same groups in the same order.

    ``unrolled_quantize``: the latent's quantization chunks are unrolled even where the B256 VMEM profile loops them.
    ``reduced_visits`` (the direct path without hot routes): the visit list of :func:`_visit_list_reduced`; with ``early_setup`` the
    ring loads after the lead ones take their experts from its lanes.
    ``route_picks`` (the gathered path without hot routes): the routes as :func:`_route_masks_of_picks` takes them,
    ``(local_experts, probabilities, owned, totals)``, read in place of the slots (``selected_experts`` then only gives ``m``).
    ``hot_routes`` (replica slots, 0: off): the hot routes come from ``router_scores``' lanes ``expert_replicas.ROUTES_LANE``.. and the
    tables cover ``EXPERTS + hot_routes`` local experts, so the replica slots are visited last (and count in a group's last expert).
    ``narrow_rows`` (``NARROW_ROWS`` or 0: off; with ``sixteen_rows``): a visit of at most that many rows runs one pass of exactly its
    rows with :func:`_narrow_block_dot` (reassociated block sums) instead of a ``TILE``-row pass.
    ``compact_few_rows``: the compact path runs the few-row passes too, their rows accumulated into its f32 buffer.

    ``early_gate_up_loads`` (repacked): a single-pass visit (a narrow pass included) starts the gate/up load of visit ``j + slots`` into
    its slot once its gate/up dots have read the slot, before its down dots, and the down load after them, so the two families of a slot
    have their own lifetimes; a visit of several passes starts both after its last pass.

    ``slots``: the ring's slot count (the rings' leading dimension), ``SLOTS`` unless the caller sized its rings otherwise."""
    m, _ = selected_experts.shape
    experts = EXPERTS + hot_routes
    hot = router_scores.at[:, pl.ds(expert_replicas.ROUTES_LANE, 128)] if hot_routes else None
    _check_shapes(m, gate_up_ring, down_ring, expert_input_size, expert_width, expert_output_size, slots)
    compact = m <= PRECOPY_MAX
    if final_groups is not None:
        assert TILE % final_groups[0] == 0 and (compact or 2 * final_groups[0] == TILE), "final_groups: half output tiles, or less compact"
        assert compact or (DIRECT_TOKENS and _token_rows(m) >= m + 3), "gathered: final_groups' order rides in the token table"
    # final_groups' order (two rows): the compact tables' spare rows, or the gathered token table's rows after its count row
    order_row = COMPACT_ORDER_ROW if compact else m + 1
    assert not planned_sends or (compact and final_groups is not None), "planned_sends: the compact tables' final_groups"
    assert before_visit is None or not compact, "the compact path writes expert_output after its last visit"
    assert before_visit is None or not hot_routes, "before_visit's final rows count no hot routes"
    pad = _np_pad(m)
    # the table of routed rows covers every row a batch can route (``m`` tokens x all slots); the compact path's row buffer holds only the
    # first ``pad`` of them (the typical batch, see ``_np_pad``), and a pass that reaches past it reads its rows from the per-token buffer
    chunk = 16 if m >= 16 else m
    sequential = m >= SEQUENTIAL_MIN  # one entry at a time: half the live values, fewer spill slots
    staged = (not compact) and STAGE_NEXT_ROWS
    borrow = router_scores is not None and router_scores.shape[0] >= 128 and router_scores.shape[1] >= 2 * WS
    direct = (not compact) and DIRECT_TOKENS  # rows are read as ``tokens_smem[k, expert]``: ``k`` counts from the expert's first row
    vector_visits = direct and not hot_routes  # the visit list from the count row in one vreg (_visit_list_vector)
    assert not reduced_visits or vector_visits, "reduced_visits replaces the vector visit list"
    assert route_picks is None or (direct and not hot_routes), "route_picks feed the gathered path's tables"
    # vector_visits: the visit list, read up to slots entries past a visit
    table_width = (128 if vector_visits else experts + 8 * slots if direct
                   else -(-m * selected_experts.shape[1] // 128) * 128 + 128)
    assert not vector_visits or table_width >= EXPERTS + slots, EXPERTS
    triple = sixteen_rows and triple_passes
    quad = triple and quad_passes
    assert quad or not quad_passes, "quad passes ride the triple passes"
    capacity = QUAD if quad else TRIPLE if triple else PAIR if sixteen_rows else TILE  # rows of the largest pass
    assert not narrow_rows or (sixteen_rows and not sequential and narrow_rows < TILE), "narrow passes ride the paired visit body"
    row_pack = ROW_PACK_ROWS if m <= ROW_PACK_MAX_M else TWO_ROW_PACK_ROWS if two_row_passes else WIDE_ROW_PACK_ROWS
    # a single-pass visit of at most max(row_pack) rows runs a few-row pass, unless narrow passes run the 1- and 2-row visits
    few_rows = REPACKED and bool(row_pack) and not narrow_rows and (
        few_row_passes or (sixteen_rows and (compact_few_rows or not compact)))
    assert not (few_row_passes and sixteen_rows and compact), "the paired visit body's few-row passes accumulate into expert_output"
    assert not early_gate_up_loads or (REPACKED and not sequential), "early_gate_up_loads: the two entries' gate/up dots before their down dots"
    looped = m >= 2 * TOKEN_LANES and chunk % 8 == 0 and _config().attention_dp == 2 and not unrolled_quantize

    # scoped scratch in allocation order: name -> spec
    specs = {
        "gate_up_scales": pltpu.VMEM((NSL - borrow, GATE_UP_SCALE_ROWS, 2 * WS), F32),  # expanded scales of the visit being computed
        "down_scales": pltpu.VMEM((DOWN_SCALE_ROWS, K), F32),
        "latent_q": pltpu.VMEM((m, LATENT_Q_ROWS, 128), FP8),  # the per-token quantized rows: KS of each token's, then zeros
        "scale_lanes": pltpu.VMEM((1, TOKEN_LANES * -(-m // TOKEN_LANES)), F32),  # lane t: the quantization scale of token t
        "scale_cols": pltpu.VMEM((m if looped else 8, 128), F32),  # the looped quantization's per-token scales
    }
    if compact:
        specs |= {
            "row_q": pltpu.VMEM((pad + capacity, KS, 128), BF16),  # every routed row, expert after expert
            "pass_out": pltpu.VMEM((capacity, KS, 128), F32),
            "mix": pltpu.VMEM((m, KS, 128), F32),  # the f32 accumulator, written to expert_output at the end
        }
    else:
        specs |= {
            "row_q": pltpu.VMEM((capacity, LATENT_Q_ROWS, 128), FP8),  # the rows of the pass being computed, as latent_q holds them
            "pass_out": pltpu.VMEM((capacity, KS, 128), F32),  # row-tile layout, as the strided expert_output row is read
        }
        if staged:
            specs |= {
                "lhs_ref": pltpu.VMEM((TILE, K), _ADT),  # the next visit's first pass: its rows (FP8, the layout the dots take)
            }
    if few_rows:
        specs |= {"row_stage": pltpu.VMEM((64 * ROW_STAGE_SLOTS, 128), F32)}  # a few-row pass's scaled block partials
    specs |= {
        "weights_ref": pltpu.VMEM((experts, TOKEN_LANES * -(-m // TOKEN_LANES)), F32),
    }
    if compact or vector_visits:
        specs |= {"table_vmem": pltpu.VMEM((8, table_width), I32)}  # table_smem's rows, built by ``_compact_tables`` or ``_visit_list_vector``
    if not compact:
        specs |= {"tokens_vmem": pltpu.VMEM((_token_rows(m), 128), I32)}
    specs |= {"table_smem": pltpu.SMEM((8, table_width), I32)}
    if not compact:
        specs |= {"tokens_smem": pltpu.SMEM((_token_rows(m), 128), I32)}
    poll_advance = advance_latent is not None and advance_latent_ready is not None
    assert latent_pieces is None or poll_advance, "latent_pieces run while the polled stage three waits"
    if poll_advance:
        specs |= {"advanced": pltpu.SMEM((1,), I32)}  # 1 once advance_latent has run
    specs |= {"sem": pltpu.SemaphoreType.DMA((1,))}
    names = list(specs)

    def body(*refs):
        b = SimpleNamespace(**dict(zip(names, refs)))
        gate_up_scales = (
            _SplitEntries(router_scores.at[pl.ds(0, GATE_UP_SCALE_ROWS), pl.ds(0, 2 * WS)], b.gate_up_scales.at[0])
            if borrow else b.gate_up_scales
        )
        row_stage = [b.row_stage.at[pl.ds(64 * i, 64)] for i in range(ROW_STAGE_SLOTS)] if few_rows else None

        def copies(visit):
            c = copy_expert(b.table_smem[3, visit], lax.rem(visit, slots))
            return _ring_copies(c)

        def token_copies():
            """(condition, copy) of the tables (the compact path's, the direct path's visit list) and the token table's blocks to SMEM;
            ``None``: always."""
            tables = [(None, pltpu.make_async_copy(b.table_vmem, b.table_smem, b.sem.at[0]))] if compact or vector_visits else []
            if compact:
                return tables
            if not early_setup:
                return tables + [(None, pltpu.make_async_copy(b.tokens_vmem, b.tokens_smem, b.sem.at[0]))]

            def block(row):
                return pltpu.make_async_copy(b.tokens_vmem.at[pl.ds(row, 8)], b.tokens_smem.at[pl.ds(row, 8)], b.sem.at[0])

            hottest = jnp.max(b.tokens_vmem[pl.ds(m, 1), :])
            count_block = m // 8 * 8
            return tables + [(None, block(count_block))] + [
                (8 * c < hottest, block(8 * c)) for c in range(-(-m // 8)) if 8 * c != count_block
            ]

        def run_copies(pairs, method):
            for condition, cp in pairs:
                if condition is None:
                    getattr(cp, method)()
                else:
                    pl.when(condition)(lambda cp=cp: getattr(cp, method)())

        def ring_experts(counts_row, n, after=-1):
            """The experts of the ``n`` visits after the visit of expert ``after`` (the touched ones in ascending id, which the visit list
            repeats), straight from the count row (``table_smem`` may still be in flight)."""
            lane = lax.broadcasted_iota(I32, (1, 128), 1)
            experts = []
            for _ in range(n):
                after = jnp.min(jnp.where((counts_row > 0) & (lane > after), lane, 1 << 20))
                experts.append(after)
            return experts

        def visit_experts(first, n):
            """The experts of visits ``first`` .. ``first + n - 1`` from the visit list in ``table_vmem`` (``table_smem`` may still be in
            flight), each lane on its own: none waits for another's, as :func:`ring_experts`' chain of minima does."""
            visit_row = b.table_vmem[3:4, 0:128]
            lane = lax.broadcasted_iota(I32, (1, 128), 1)
            return [jnp.sum(jnp.where(lane == u, visit_row, 0)) for u in range(first, first + n)]

        def start_ring_loads(experts, touched, first):
            """The loads of visits ``first`` .. ``first + len(experts) - 1``, into the slots of their visit index."""
            for u, expert in enumerate(experts, first):

                @pl.when(touched > u)
                def _(*, u=u, expert=expert):
                    for cp in _ring_copies(copy_expert(expert, u)):
                        cp.start()

        def try_advance():
            """A checkpoint of ``advance_latent_ready``: run ``advance_latent`` if its receives have landed and it has not run."""
            if not poll_advance:
                return

            @pl.when((b.advanced[0] == 0) & advance_latent_ready())
            def _():
                with _phase("expert_stream_latent_advance"):
                    advance_latent()
                b.advanced[0] = 1

        if poll_advance:
            b.advanced[0] = 0
            try_advance()
        with _phase("expert_stream_routes"):
            if route_picks is not None:
                masks, counts_row = _expert_counts(m, *route_picks, b.weights_ref, picks=True)
            else:
                masks, counts_row = (_compact_counts if compact else _expert_counts)(
                    m, selected_experts, selected_probabilities, local_route_counts, probability_totals, b.weights_ref, hot)
        assert early_setup or not started_loads, "started_loads come before the early setup's lead loads"
        lead = max(min(lead_loads, slots) if early_setup else 0, started_loads)
        # the token table's wait right before the latent's (or after its quantization): the other ring loads take their experts from
        # the count row
        late_tables = early_setup and (vector_visits or (compact and tables_under_latent))
        tables_after_quantize = late_tables and tables_under_latent
        touched = jnp.sum((counts_row > 0).astype(I32))
        assert compact or not lead_after_tables, "lead_after_tables: the compact tables"

        def start_lead_loads():
            with _phase("expert_stream_prime"):
                experts = ring_experts(counts_row, lead)
                start_ring_loads(experts[started_loads:], touched, started_loads)
            return experts

        if lead and not lead_after_tables:
            lead_experts = start_lead_loads()
        try_advance()
        with _phase("expert_stream_tables"):
            if compact:
                _compact_tables(masks, counts_row, b.table_vmem)
                if lead and lead_after_tables:
                    lead_experts = start_lead_loads()
            else:
                _expert_tables(m, masks, counts_row, b.tokens_vmem)
                if vector_visits:
                    (_visit_list_reduced if reduced_visits else _visit_list_vector)(counts_row, b.table_vmem)
            if final_groups is not None:  # gathered: in the count row's block, which always goes to SMEM
                _group_order(m, final_groups[0], selected_experts, local_route_counts, b.table_vmem if compact else b.tokens_vmem,
                             order_row, hot, picks=route_picks)
                if planned_sends:
                    _group_sends(b.table_vmem, order_row, m // final_groups[0])
            tokens_copies = token_copies()
            run_copies(tokens_copies, "start")
        try_advance()
        if not late_tables:
            with _phase("expert_stream_tablewait"):
                run_copies(tokens_copies, "wait")

        def fill_rows(e, first, count):
            def per_row(k, c):
                b.table_smem[1, first + k] = b.tokens_smem[k, e]
                return c

            lax.fori_loop(0, count, per_row, 0)

        with _phase("expert_stream_visit_order"):
            if direct and not vector_visits:
                _visit_list(b.tokens_smem, b.table_smem, m, experts)
            elif not (compact or direct):
                _visit_order(b.tokens_smem, b.table_smem, m, fill_rows, split=early_setup, experts=experts)
            if not late_tables:
                visits = b.table_smem[5, 0]
            if compact:
                b.mix[...] = jnp.zeros(b.mix.shape, F32)

        if before_advance is not None:
            before_advance()
        if latent_pieces is not None:
            piece_count, piece = latent_pieces

            def waiting_piece(i):
                piece(i)
                return i + 1

            with _phase("expert_stream_latent_pieces"):
                pieces_done = lax.while_loop(
                    lambda i: (i < piece_count) & (b.advanced[0] == 0) & jnp.logical_not(advance_latent_ready()),
                    waiting_piece, jnp.int32(0))
        if advance_latent is not None:
            with _phase("expert_stream_latent_advance"):
                if poll_advance:
                    pl.when(b.advanced[0] == 0)(advance_latent)
                else:
                    advance_latent()

        if late_tables:
            with _phase("expert_stream_prime"):
                late_experts = (visit_experts(lead, slots - lead) if reduced_visits
                                else ring_experts(counts_row, slots - lead, lead_experts[-1] if lead else -1))
                start_ring_loads(late_experts, touched, lead)
        elif lead < slots:
            with _phase("expert_stream_prime"):
                for u in range(lead, slots):

                    @pl.when(visits > u)
                    def _(*, u=u):
                        for cp in copies(u):
                            cp.start()

        if latent_pieces is not None:
            lax.fori_loop(pieces_done, piece_count, lambda i, carry: (piece(i), carry)[1], 0)
        if under_latent is not None:
            under_latent()
        if not compact:  # accumulated in place into expert_output (zero in the padding columns too)
            expert_output[...] = jnp.zeros(expert_output.shape, F32)

        def wait_tables():
            with _phase("expert_stream_tablewait"):
                run_copies(tokens_copies, "wait")
            return b.table_smem[5, 0]

        if late_tables and not tables_after_quantize:
            visits = wait_tables()
        if before_latent is not None:
            with _phase("expert_stream_latent_wait"):
                before_latent()
        if after_latent is not None:
            after_latent()
        with _phase("expert_stream_quantize"):
            if looped:
                # The B256 VMEM profile: the chunks as a real loop (unrolled, the scheduler overlaps them and holds every row's f32 latent at
                # once); the scales go to a per-token column buffer, turned lane-major below.
                def quantize_loop(index, carry):
                    lo = pl.multiple_of(index * chunk, chunk)
                    q, s = _quantize(latent_vmem[pl.ds(lo, chunk), 0:K].astype(F32))
                    tiles = _token_tiles(q)
                    for r in range(chunk):  # row by row: a [chunk, 32, 128] store at a dynamic row does not lower (tile index not provably aligned)
                        b.latent_q[lo + r] = tiles[r]
                    b.scale_cols[pl.ds(lo, chunk), :] = jnp.broadcast_to(s, (chunk, 128))
                    return carry

                lax.fori_loop(0, m // chunk, quantize_loop, 0)
                tail = m % chunk
                if tail:
                    lo = m - tail
                    q, s = _quantize(latent_vmem[lo:m, 0:K].astype(F32))
                    b.latent_q[lo:m] = _token_tiles(q)
                    b.scale_cols[lo:m, :] = jnp.broadcast_to(s, (tail, 128))
                for h in range(-(-m // TOKEN_LANES)):
                    n = min(TOKEN_LANES, m - h * TOKEN_LANES)
                    half = b.scale_cols[h * TOKEN_LANES : h * TOKEN_LANES + n, :]
                    b.scale_lanes[:, h * TOKEN_LANES : (h + 1) * TOKEN_LANES] = _lane_major(half, n, 1.0)[0:1, :]
            else:
                scales = []
                for lo in range(0, m, chunk):  # any m: chunks, the last one shorter
                    n = min(chunk, m - lo)
                    rows = slice(lo, lo + n)
                    x = latent_vmem[rows, 0:K].astype(F32)
                    q, s = _quantize(x)
                    b.latent_q[rows] = _token_tiles(q)
                    scales.append(s)
                every = jnp.concatenate(scales, axis=0)
                for h in range(-(-m // TOKEN_LANES)):  # one 128-lane tile per half of the batch (lane t: token h * 128 + t)
                    n = min(TOKEN_LANES, m - h * TOKEN_LANES)
                    half = every[h * TOKEN_LANES : h * TOKEN_LANES + n]
                    b.scale_lanes[:, h * TOKEN_LANES : (h + 1) * TOKEN_LANES] = _lane_major(jnp.broadcast_to(half, (n, 128)), n, 1.0)[0:1, :]
        if tables_after_quantize:
            visits = wait_tables()
        if compact:  # each routed row is copied once into its expert's compact run, up to the buffer's end

            def copy_row(r, c):
                t = b.table_smem[1, r]

                @pl.when(r < pad)
                def _():
                    b.row_q[r] = b.latent_q[t, 0:KS].astype(BF16)

                return c

            def copy_four(g, c):
                for u in range(4):
                    r = 4 * g + u
                    b.row_q[r] = b.latent_q[b.table_smem[1, r], 0:KS].astype(BF16)
                return c

            def copy_tail(r, c):
                b.row_q[r] = b.latent_q[b.table_smem[1, r], 0:KS].astype(BF16)
                return c

            with _phase("expert_stream_row_copy"):
                if early_setup:
                    total = b.table_smem[4, visits]
                    copied = jnp.where(total < pad, total, pad)
                    groups = lax.shift_right_logical(copied, 2)
                    lax.fori_loop(0, groups, copy_four, 0)
                    lax.fori_loop(lax.shift_left(groups, 2), copied, copy_tail, 0)
                else:
                    lax.fori_loop(0, b.table_smem[4, visits], copy_row, 0)

        def token_of(row, expert):
            """The token of a routed row: ``row`` is the expert-major row, or (``direct``) the row within the ``expert``'s own list."""
            return b.tokens_smem[row, expert] if direct else b.table_smem[1, row]

        def pass_rows(row0, expert, rows=TILE):
            """The pass's ``[rows, K]`` activations."""
            if compact:
                packed = row0 + rows <= pad  # every row of the pass is in the compact buffer

                @pl.when(jnp.logical_not(packed))
                def _():  # a pass that reaches past the buffer: gather its rows into the spare rows after it
                    for r in range(rows):
                        t = jnp.clip(b.table_smem[1, row0 + r], 0, m - 1)
                        b.row_q[pad + r] = b.latent_q[t, 0:KS].astype(BF16)

                return b.row_q[pl.ds(jnp.where(packed, row0, pad), rows)].reshape(rows, K).astype(_ADT)
            # straight from the per-token rows; rows past the expert's count read some valid token (index clipped) and are never
            # accumulated
            for r in range(rows):
                t = jnp.clip(token_of(row0 + r, expert), 0, m - 1)
                b.row_q[r] = b.latent_q[t]
            return b.row_q[pl.ds(0, rows)].reshape(rows, LATENT_Q_ROWS * 128)[:, 0:K].astype(_ADT)

        def stage_rows(row0, expert):
            """Gather and repack the rows of the pass starting at ``row0`` (of ``expert``) into ``lhs_ref``."""
            b.lhs_ref[...] = pass_rows(row0, expert)

        def lane_lookup(row, token_of_row):
            """``[rows, 1]``: lane ``token_of_row[r]`` of the ``[1, lanes]`` row (a sum of one lane and zeros, so exact)."""
            rows = token_of_row.shape[0]
            return jnp.sum(jnp.where(lax.broadcasted_iota(I32, (rows, row.shape[1]), 1) == token_of_row, row, 0.0), axis=1, keepdims=True)

        def expand_slot(s_, gate_up=True):
            _expand_scales(gate_up_ring, down_ring, gate_up_scales, b.down_scales, s_, gate_up=gate_up)

        def wait_visit(visit, s_):
            for cp in _ring_copies(copy_expert(b.table_smem[3, visit], s_)):
                cp.wait()

        # a branch ends the visit's top block before the first pass reads the scales: the count's, or the compact overflow's
        expand_at_top = sixteen_rows or compact

        def send_final_groups(limit, sent):
            """Send the groups (in :func:`_group_order`'s order, from the ``sent``-th) whose last expert is at most ``limit``."""
            group, send = final_groups
            groups = m // group
            order = b.table_smem if compact else b.tokens_smem

            def unsent(k):
                return (k < groups) & (order[order_row + 1, jnp.minimum(k, groups - 1)] <= limit)

            def send_next(k):
                g = order[order_row, k]
                if compact:
                    send(g, b.mix[pl.ds(g * group, group)].reshape(group, K))
                else:
                    # the group's half of its whole 8-row tile (a 4-row load at a 4-aligned row does not lower)
                    tile = expert_output[pl.ds(pl.multiple_of(g // 2 * TILE, TILE), TILE), pl.ds(0, K)]
                    send(g, jnp.where(g % 2 == 0, tile[:group], tile[group:]))
                return k + 1

            return lax.while_loop(unsent, send_next, sent)

        def send_planned_groups(bound, sent):
            """``planned_sends``: send the groups ``sent`` .. ``bound - 1`` of the order (``bound``: the visit's entry of the sends row)."""
            group, send = final_groups

            def send_one(k, c):
                g = b.table_smem[order_row, k]
                send(g, b.mix[pl.ds(g * group, group)].reshape(group, K))
                return c

            lax.fori_loop(sent, bound, send_one, 0)
            return bound

        def visit_body(j, carry):
            """One visit. ``slot`` (the ring slot of visit ``j``, carried in the loop instead of ``j % slots``; with ``final_groups`` the carry
            is ``(slot, sent)``, ``sent`` the groups sent so far) already holds its weights:
            the next visit's weights are waited for in this visit's tail, which keeps the DMA lead at two visits (a wait at the top of the
            visit for the next one would cut it to one). The expansion's stores must be a block ahead of the loads that read them (in the
            middle of a visit the packer places a load at its 7-bundle minimum after the store, and the hardware holds it for about 3 more
            cycles). With ``expand_at_top`` the visit expands its own scales at its top, in the block of the loop's scalar reads, whose
            scalar work then runs under the expansion's stores; otherwise it expands the next visit's after that wait."""
            slot, sent = carry if final_groups is not None else (carry, None)
            if progress is not None:  # Kimi's hook: advances the shared-expert reduction while the experts stream
                progress(j)
            expert_id = b.table_smem[3, j]
            if before_visit is not None:
                before_visit(j, expert_id)
            if direct:
                first, count = 0, b.tokens_smem[m, expert_id]
            else:
                first = b.table_smem[4, j]
                count = b.table_smem[4, j + 1] - first
            next_expert = b.table_smem[3, j + slots]  # read here, in the compute block: only the DMA starts are left for the tail
            send_bound = b.table_smem[COMPACT_SENDS_ROW, j] if planned_sends else None
            if expand_at_top and not narrow_rows:
                with _phase("expert_stream_expand"):
                    if few_rows:  # a few-row pass reads its multipliers from the ring
                        pl.when(count > row_pack[-1])(lambda: expand_slot(slot))
                    else:
                        expand_slot(slot)

            def stage_following():
                """Stage the next visit's first pass (clamped at the last visit)."""
                following = jnp.minimum(j + 1, visits)  # (the entry at ``visits``: expert 0, or the routed rows' count: a valid dummy)
                if direct:
                    stage_rows(0, b.table_smem[3, following])
                else:
                    stage_rows(b.table_smem[4, following], 0)

            def compute_pass(start, staged_rows=False, rows=TILE, narrow=False, held=False, padded=False, after_gate_up=None):
                """``held``: a few-row pass whose ``rows`` are all the expert's; it accumulates them into ``expert_output`` (the compact
                path: its f32 buffer) itself.
                ``padded`` (held): its rows past ``count`` are padding, whose sums are row 0's, stored again at row 0's token.
                ``after_gate_up`` runs once both entries' gate/up dots are done, before the down dots."""
                row0 = first + start
                # the previous visit (or the prologue) staged the rows of a visit's first pass
                lhs = b.lhs_ref[...] if staged_rows else pass_rows(row0, expert_id, rows)
                if staged_rows and rows < TILE:
                    lhs = lhs[:rows]
                stage = row_stage if few_rows and rows in row_pack else None
                # after the rows: the compact path's overflow branch in pass_rows ends a block, and the scalar token lookups
                # overlap the dots only in the block that runs them
                token_of_row = jnp.zeros((rows, 1), I32)
                row_iota = lax.broadcasted_iota(I32, (rows, 1), 0)
                for r in range(rows):
                    token_of_row = jnp.where(row_iota == r, jnp.clip(token_of(row0 + r, expert_id), 0, m - 1), token_of_row)
                sc = lane_lookup(b.scale_lanes[...], token_of_row)
                if sequential:
                    parts = [
                        _down(_gate_up_activation(lhs, sc, gate_up_ring, gate_up_scales, slot, u, stage), down_ring, b.down_scales,
                              slot, u, stage)
                        for u in range(NSL)
                    ]
                else:
                    acts = [_gate_up_activation(lhs, sc, gate_up_ring, gate_up_scales, slot, u, stage, narrow=narrow) for u in range(NSL)]
                    if after_gate_up is not None:
                        after_gate_up()
                    parts = [_down(acts[u], down_ring, b.down_scales, slot, u, stage, narrow=narrow) for u in range(NSL)]
                if staged_rows:
                    # Unconditional, so it is in the same block as the dots and can fill the idle slots while the last matmul results
                    # are on their way back, which the pops below wait for.
                    stage_following()
                weight_col = lane_lookup(b.weights_ref[pl.ds(expert_id, 1), :], token_of_row)
                out = sum(parts[1:], parts[0]) * weight_col.reshape(rows, *(1,) * (parts[0].ndim - 1))  # (a few-row pass: row tiles)
                if held:  # in the dots' block, without pass_out's store and reload; an expert's rows hold distinct tokens
                    assert stage is not None, rows
                    tokens = [token_of(row0 + r, expert_id) for r in range(rows)]
                    if padded:
                        tokens = tokens[:1] + [jnp.where(r < count, t, tokens[0]) for r, t in enumerate(tokens) if r]
                    if compact:
                        sums = [b.mix[t] + out[r] for r, t in enumerate(tokens)]
                        for t, total in zip(tokens, sums):
                            b.mix[t] = total
                        return
                    sums = [expert_output[pl.ds(t, 1), pl.ds(0, K)].reshape(KS, 128) + out[r] for r, t in enumerate(tokens)]
                    if padded:
                        sums = sums[:1] + [jnp.where(r < count, total, sums[0]) for r, total in enumerate(sums) if r]
                    for t, total in zip(tokens, sums):
                        expert_output[pl.ds(t, 1), pl.ds(0, K)] = total.reshape(1, K)
                    return
                b.pass_out[pl.ds(0, rows)] = out.reshape(rows, KS, 128)

            def accumulate_pass(start, size=TILE):
                base = first + start
                rows = jnp.minimum(count - start, size)

                def acc_row(r, c):
                    t = token_of(base + r, expert_id)
                    b.mix[t] = b.mix[t] + b.pass_out[r]
                    return c

                def row_sum(r, t):
                    return expert_output[pl.ds(t, 1), pl.ds(0, K)].reshape(KS, 128) + b.pass_out[r]

                def acc_next_row(r, carry):
                    """Gathered path, one row ahead: add row ``r`` and look up row ``r + 1``'s token before storing row ``r - 1``,
                    so a row's loads do not wait for the previous row's stores. An expert's rows hold distinct tokens."""
                    t_prev, s_prev, t = carry
                    s = row_sum(r, t)
                    t_next = token_of(base + r + 1, expert_id)
                    expert_output[pl.ds(t_prev, 1), pl.ds(0, K)] = s_prev.reshape(1, K)
                    return t, s, t_next

                if compact:
                    lax.fori_loop(0, rows, acc_row, 0)
                else:  # row 0 always holds a token; the lookup past the last row reads the count row at most
                    t0 = token_of(base, expert_id)
                    t, s, _ = lax.fori_loop(1, rows, acc_next_row, (t0, row_sum(0, t0), token_of(base + 1, expert_id)))
                    expert_output[pl.ds(t, 1), pl.ds(0, K)] = s.reshape(1, K)

            def refill(done, gate_up=True, down=True):
                """Start the load of visit ``j + slots`` into this visit's slot once ``done`` (its last pass has read the slot); with
                ``early_gate_up_loads``, ``gate_up`` / ``down`` pick the repacked families."""

                @pl.when(done & (j + slots < visits))
                def _():
                    if gate_up and down:
                        copies = _ring_copies(copy_expert(next_expert, slot))
                    else:
                        c = copy_expert(next_expert, slot, gate_up=gate_up, down=down)
                        copies = [c.gate_up if gate_up else c.down]
                    for cp in copies:
                        cp.start()

            def gate_up_refill(done):
                """``compute_pass``'s ``after_gate_up`` of a pass after which the visit reads no gate/up weights once ``done``."""
                return (lambda: refill(done, down=False)) if early_gate_up_loads else None

            def paired_passes():
                """One ``TILE``-row pass (or few-row pass), or paired passes (an odd last pass alone, or with ``triple`` with the pair before it)."""
                # a single-pass visit runs a pass of the fewest rows of row_pack or TILE that holds its count
                bounds = (0, *row_pack, TILE) if few_rows else (None, TILE)
                for low, rows in zip(bounds, bounds[1:]):

                    padded = few_rows and two_row_passes and rows in row_pack and rows > low + 1  # rows past the count pad it
                    held = few_rows and rows in row_pack and (rows == low + 1 or padded)  # the pass's rows are exactly the count, or it and padding

                    @pl.when(count <= rows if low is None else (count > low) & (count <= rows))
                    def _(rows=rows, held=held, padded=padded):
                        with _phase("expert_stream_compute"):
                            compute_pass(0, staged_rows=staged, rows=rows, held=held, padded=padded,
                                         after_gate_up=gate_up_refill(True))
                            refill(True, gate_up=not early_gate_up_loads)
                        if not held:
                            with _phase("expert_stream_accumulate"):
                                accumulate_pass(0)

                @pl.when(count > TILE)
                def _():
                    passes = (count + TILE - 1) // TILE
                    rest = passes  # the TILE-row passes after the QUAD-row ones
                    if quad:  # the leading QUAD-row passes leave two, three or five TILE-row passes (none if a multiple of four)
                        quads = passes // 4 - (passes % 4 == 1).astype(I32)
                        rest = passes - 4 * quads
                    last = TRIPLE if triple else TILE  # rows of the pass that takes an odd last TILE rows
                    pairs = rest // 2 - rest % 2 if triple else rest // 2  # the pairs before it

                    def quad_body(q, c):
                        compute_pass(q * QUAD, rows=QUAD)
                        accumulate_pass(q * QUAD, QUAD)
                        return c

                    def pair_start(q):
                        return quads * QUAD + q * PAIR if quad else q * PAIR

                    def pair_body(q, c):
                        compute_pass(pair_start(q), rows=PAIR)
                        accumulate_pass(pair_start(q), PAIR)
                        return c

                    with _phase("expert_stream_compute"):
                        if quad:
                            lax.fori_loop(0, quads, quad_body, 0)
                        lax.fori_loop(0, pairs, pair_body, 0)

                        @pl.when(passes % 2 == 1)
                        def _():
                            compute_pass(passes * TILE - last, rows=last)
                            accumulate_pass(passes * TILE - last, last)

                        if staged:
                            stage_following()
                        refill(True)

            def wide_visit():
                """A visit of more than ``narrow_rows`` rows: its scale expansion and passes as without narrow passes."""
                with _phase("expert_stream_expand"):
                    expand_slot(slot)
                paired_passes()

            def narrow_visit():
                """A visit of at most ``narrow_rows`` rows: one narrow pass of exactly its rows; only the down scales are expanded."""
                with _phase("expert_stream_expand"):
                    expand_slot(slot, gate_up=not REPACKED)
                for rows in range(1, narrow_rows + 1):

                    @pl.when(count == rows)
                    def _(rows=rows):
                        with _phase("expert_stream_compute"):
                            compute_pass(0, staged_rows=staged, rows=rows, narrow=True, after_gate_up=gate_up_refill(True))
                            refill(True, gate_up=not early_gate_up_loads)
                        with _phase("expert_stream_accumulate"):
                            accumulate_pass(0)

            def tile_passes():
                """``TILE``-row passes over the expert's rows."""
                with _phase("expert_stream_compute"):
                    # (the comparison only with the option: the other shapes' programs keep their ops)
                    compute_pass(0, staged_rows=staged, after_gate_up=gate_up_refill(count <= TILE) if early_gate_up_loads else None)
                    # in the pass's block, so its scalar work overlaps the pass rather than following the visit
                    refill(count <= TILE, gate_up=not early_gate_up_loads)
                with _phase("expert_stream_accumulate"):
                    accumulate_pass(0)

                @pl.when(count > TILE)
                def _():
                    def pass_body(p, c):
                        compute_pass(p * TILE)
                        accumulate_pass(p * TILE)
                        return c

                    lax.fori_loop(1, (count + TILE - 1) // TILE, pass_body, 0)
                    refill(True)

            def few_row_visit():
                """A visit of at most ``max(row_pack)`` rows as one few-row pass of the fewest ``row_pack`` rows that hold them, the
                others as :func:`tile_passes` (``few_row_passes`` without ``sixteen_rows``). Its results go through ``pass_out`` as an
                8-row pass's do."""
                for low, rows in zip((0, *row_pack), row_pack):

                    @pl.when((count > low) & (count <= rows))
                    def _(rows=rows):
                        with _phase("expert_stream_compute"):
                            compute_pass(0, staged_rows=staged, rows=rows, after_gate_up=gate_up_refill(True))
                            refill(True, gate_up=not early_gate_up_loads)
                        with _phase("expert_stream_accumulate"):
                            accumulate_pass(0)

                pl.when(count > row_pack[-1])(tile_passes)

            if sixteen_rows and narrow_rows:  # the wider visits' path last: it falls through to the visit's tail
                lax.cond(count <= narrow_rows, narrow_visit, wide_visit)
            elif sixteen_rows:
                paired_passes()
            elif few_rows:
                few_row_visit()
            else:
                tile_passes()

            if final_groups is not None:
                with _phase("expert_stream_routed_send"):
                    sent = send_planned_groups(send_bound, sent) if planned_sends else send_final_groups(expert_id, sent)

            next_slot = jnp.where(slot == slots - 1, 0, slot + 1)
            with _phase("expert_stream_visit_wait"):

                @pl.when(j + 1 < visits)
                def _():
                    wait_visit(j + 1, next_slot)

            if not expand_at_top:
                with _phase("expert_stream_expand"):
                    expand_slot(next_slot)  # after the last pass: a hot expert's extra passes still read this visit's scales; the last visit expands junk

            return next_slot if final_groups is None else (next_slot, sent)

        with _phase("expert_stream_visits"):
            if staged:
                if direct:
                    stage_rows(0, b.table_smem[3, 0])
                else:
                    stage_rows(b.table_smem[4, 0], 0)

            @pl.when(visits > 0)
            def _():  # the first visit's weights (and scales)
                wait_visit(0, 0)
                if not expand_at_top:
                    expand_slot(0)

            if final_groups is None:
                lax.fori_loop(0, visits, visit_body, jnp.int32(0))
            else:
                _, sent = lax.fori_loop(0, visits, visit_body, (jnp.int32(0), jnp.int32(0)))
                with _phase("expert_stream_routed_send"):  # without visits: every group, zero
                    send_final_groups(jnp.int32(1 << 20), sent)

        if compact:
            with _phase("expert_stream_output"):  # Kimi's accumulator: probability-weighted routed latent, zero in the padding columns
                expert_output[:, pl.ds(0, K)] = b.mix[...].reshape(m, K)
                if expert_output.shape[1] > K:
                    expert_output[:, pl.ds(K, expert_output.shape[1] - K)] = jnp.zeros((m, expert_output.shape[1] - K), F32)

    pl.run_scoped(body, *specs.values())


def _stream_dense(
    latent_vmem, selected_experts, selected_probabilities, local_route_counts, probability_totals,
    gate_up_ring, down_ring, expert_output, copy_expert, *, expert_input_size, expert_width, expert_output_size, progress=None,
):
    """Dense feed for ``M <= DENSE_MAX`` rows: every touched expert runs against all rows (one pass, ``TILE`` rows), and the
    routing weight of (expert, token), zero for a token that did not pick the expert, masks the accumulate. With so few rows the
    matmul is bound by loading the expert's weights, so the extra rows are free, and the expert-major machinery of the other
    paths (per-expert token lists, compact row copies, token-indexed accumulate) disappears: the stream needs only the list of
    touched experts.

    That list is never built whole. ``pending`` holds the touched expert ids (a large sentinel elsewhere); ``take_next``
    pulls the smallest one with a vector min, so the first ``SLOTS`` loads start right after the touched mask is known, before the
    weights are computed and the activations quantized, and each later load is scheduled as its slot frees up. Experts are visited in
    ascending id, so every token's f32 sum is accumulated in the same order as the compact path's: the outputs are bit-identical.
    """
    m, slots = selected_experts.shape
    _check_shapes(m, gate_up_ring, down_ring, expert_input_size, expert_width, expert_output_size)
    assert m <= DENSE_MAX, m
    none = 1 << 20  # sentinel of ``pending``: larger than any expert id

    specs = {
        "gate_up_scales": pltpu.VMEM((NSL, GATE_UP_SCALE_ROWS, 2 * WS), F32),  # expanded scales of the visit being computed
        "down_scales": pltpu.VMEM((DOWN_SCALE_ROWS, K), F32),
        "lhs": pltpu.VMEM((TILE, KS, 128), BF16),  # the quantized rows, padded to TILE with zeros
        "lhs_scale": pltpu.VMEM((TILE, 1, 128), F32),
        "mix": pltpu.VMEM((TILE, KS, 128), F32),  # the f32 accumulator, written to expert_output at the end
        "weights_ref": pltpu.VMEM((EXPERTS, 128), F32),  # [expert, token]
        "pending": pltpu.VMEM((EXPERTS, 128), I32),  # touched experts not yet scheduled
        "ids_smem": pltpu.SMEM((8, 128), I32),  # row 0: the scheduled experts in visit order
    }
    names = list(specs)

    def body(*refs):
        b = SimpleNamespace(**dict(zip(names, refs)))
        expert = lax.broadcasted_iota(I32, (EXPERTS, 128), 0)
        lane = lax.broadcasted_iota(I32, (EXPERTS, 128), 1)

        with _phase("expert_stream_touched"):
            selection_t = _lane_major(selected_experts, m)
            count_row = _lane_major(jnp.broadcast_to(local_route_counts[:, None], (m, 128)), m)[0:1, :]
            hit = jnp.zeros((EXPERTS, 128), jnp.bool_)
            for s in range(slots):
                hit = hit | ((selection_t[s : s + 1, :] == expert) & (s < count_row))
            picked = hit & (lane < m)
            touched = jnp.max(picked.astype(I32), axis=1, keepdims=True) > 0
            b.pending[...] = jnp.where(touched, expert, none)
            visits = jnp.sum(touched.astype(I32))

        def take_next(j):
            """Schedule the smallest pending expert as visit ``j``."""
            pending = b.pending[...]
            e = jnp.min(pending)
            b.ids_smem[0, j] = e
            b.pending[...] = jnp.where(pending == e, none, pending)

        def copies(visit):
            c = copy_expert(b.ids_smem[0, visit], lax.rem(visit, SLOTS))
            return _ring_copies(c)

        with _phase("expert_stream_prime"):
            for u in range(SLOTS):

                @pl.when(visits > u)
                def _(*, u=u):
                    take_next(u)
                    for cp in copies(u):
                        cp.start()

        with _phase("expert_stream_weights"):  # while the first loads are in flight
            probability_t = _lane_major(selected_probabilities, m)
            total_row = _lane_major(jnp.broadcast_to(probability_totals[:, None], (m, 128)), m, 1.0)[0:1, :]
            weight = jnp.zeros((EXPERTS, 128), F32)
            for s in range(slots):
                match = (selection_t[s : s + 1, :] == expert) & (s < count_row)
                weight = weight + jnp.where(match, probability_t[s : s + 1, :], 0.0)
            b.weights_ref[...] = jnp.where(picked, weight * (1.0 / total_row), 0.0)
        with _phase("expert_stream_quantize"):
            x = latent_vmem[0:m, 0:K].astype(F32)
            q, s = _quantize(x)
            b.lhs[...] = jnp.zeros(b.lhs.shape, BF16)
            b.lhs[0:m] = q.astype(BF16).reshape(m, KS, 128)
            b.lhs_scale[...] = jnp.ones(b.lhs_scale.shape, F32)
            b.lhs_scale[0:m] = jnp.broadcast_to(s, (m, 128)).reshape(m, 1, 128)
            b.mix[...] = jnp.zeros(b.mix.shape, F32)

        def visit_body(j, carry):
            if progress is not None:  # Kimi's hook: advances the shared-expert reduction while the experts stream
                progress(j)
            slot = lax.rem(j, SLOTS)
            with _phase("expert_stream_visit_wait"):
                for cp in copies(j):
                    cp.wait()
            with _phase("expert_stream_expand"):
                _expand_scales(gate_up_ring, down_ring, b.gate_up_scales, b.down_scales, slot)
            with _phase("expert_stream_compute"):
                lhs = b.lhs[...].reshape(TILE, K).astype(_ADT)
                sc = b.lhs_scale[...].reshape(TILE, 128)[:, 0:1]
                acts = [_gate_up_activation(lhs, sc, gate_up_ring, b.gate_up_scales, slot, u) for u in range(NSL)]
                parts = [_down(acts[u], down_ring, b.down_scales, slot, u) for u in range(NSL)]
                weight_row = b.weights_ref[pl.ds(b.ids_smem[0, j], 1), :]
                weight_col = jnp.sum(
                    jnp.where(lax.broadcasted_iota(I32, (TILE, 128), 1) == lax.broadcasted_iota(I32, (TILE, 1), 0), weight_row, 0.0),
                    axis=1, keepdims=True,
                )
                b.mix[...] = b.mix[...] + (sum(parts[1:], parts[0]) * weight_col).reshape(TILE, KS, 128)

            @pl.when(j + SLOTS < visits)
            def _():
                take_next(j + SLOTS)
                for cp in copies(j + SLOTS):
                    cp.start()
            return carry

        with _phase("expert_stream_visits"):
            lax.fori_loop(0, visits, visit_body, 0)
        with _phase("expert_stream_output"):  # Kimi's accumulator: probability-weighted routed latent, zero in the padding columns
            expert_output[:, pl.ds(0, K)] = b.mix[0:m].reshape(m, K)
            if expert_output.shape[1] > K:
                expert_output[:, pl.ds(K, expert_output.shape[1] - K)] = jnp.zeros((m, expert_output.shape[1] - K), F32)

    pl.run_scoped(body, *specs.values())


def _stream_single(
    latent_vmem, selected_experts, selected_probabilities, local_route_counts, probability_totals,
    gate_up_ring, down_ring, expert_output, copy_expert, *, expert_input_size, expert_width, expert_output_size, progress=None,
):
    """One row (``M = EARLY_START_ROWS``) whose first expert loads are already in flight.

    **Contract with the caller.** ``moe()``'s route hook (``prefetch_shared_route_prefix``) runs after every top-k selection and, at
    this batch size, starts the load of each locally owned selection into ring slot ``route index`` (weights only: the scales ride in
    them) as long as the slot exists. So when this stream is entered the first ``min(count, SLOTS)`` local routes, in selection order, are
    loading into slots ``0 ..``. Selections are distinct experts, so the stream needs no touched-expert list at all: visit ``j`` is the
    ``j``-th entry of the selection row, its weight is that entry's probability over the row's total, and loads of later routes start as
    slots free up. The loads overlap the rest of routing, so the first visit rarely waits.

    Experts are visited in selection order, not ascending id, so the f32 sum differs from the other paths' in rounding only.
    """
    m, slots = selected_experts.shape
    _check_shapes(m, gate_up_ring, down_ring, expert_input_size, expert_width, expert_output_size)
    assert m == EARLY_START_ROWS, m

    specs = {
        "gate_up_scales": pltpu.VMEM((NSL, GATE_UP_SCALE_ROWS, 2 * WS), F32),  # expanded scales of the visit being computed
        "down_scales": pltpu.VMEM((DOWN_SCALE_ROWS, K), F32),
        "lhs": pltpu.VMEM((TILE, KS, 128), BF16),  # the quantized row, padded to TILE with zeros
        "lhs_scale": pltpu.VMEM((TILE, 1, 128), F32),
        "mix": pltpu.VMEM((TILE, KS, 128), F32),  # the f32 accumulator, written to expert_output at the end
    }
    names = list(specs)

    def body(*refs):
        b = SimpleNamespace(**dict(zip(names, refs)))
        lane = lax.broadcasted_iota(I32, (1, slots), 1)
        count = jnp.sum(local_route_counts)

        def route_expert(j):
            return jnp.sum(jnp.where(lane == j, selected_experts, 0))

        def copies(visit):
            c = copy_expert(route_expert(visit), lax.rem(visit, SLOTS))
            return _ring_copies(c)

        with _phase("expert_stream_quantize"):
            x = latent_vmem[0:1, 0:K].astype(F32)
            q, s = _quantize(x)
            b.lhs[...] = jnp.zeros(b.lhs.shape, BF16)
            b.lhs[0:1] = q.astype(BF16).reshape(1, KS, 128)
            b.lhs_scale[...] = jnp.ones(b.lhs_scale.shape, F32)
            b.lhs_scale[0:1] = jnp.broadcast_to(s, (1, 128)).reshape(1, 1, 128)
            b.mix[...] = jnp.zeros(b.mix.shape, F32)
        inverse_total = 1.0 / jnp.sum(probability_totals)

        def visit_body(j, carry):
            if progress is not None:  # Kimi's hook: advances the shared-expert reduction while the experts stream
                progress(j)
            slot = lax.rem(j, SLOTS)
            with _phase("expert_stream_visit_wait"):
                for cp in copies(j):
                    cp.wait()
            with _phase("expert_stream_expand"):
                _expand_scales(gate_up_ring, down_ring, b.gate_up_scales, b.down_scales, slot)
            with _phase("expert_stream_compute"):
                lhs = b.lhs[...].reshape(TILE, K).astype(_ADT)
                sc = b.lhs_scale[...].reshape(TILE, 128)[:, 0:1]
                acts = [_gate_up_activation(lhs, sc, gate_up_ring, b.gate_up_scales, slot, u) for u in range(NSL)]
                parts = [_down(acts[u], down_ring, b.down_scales, slot, u) for u in range(NSL)]
                weight = jnp.sum(jnp.where(lane == j, selected_probabilities, 0.0)) * inverse_total
                weight_col = jnp.where(lax.broadcasted_iota(I32, (TILE, 1), 0) == 0, weight, 0.0)
                b.mix[...] = b.mix[...] + (sum(parts[1:], parts[0]) * weight_col).reshape(TILE, KS, 128)

            @pl.when(j + SLOTS < count)
            def _():
                for cp in copies(j + SLOTS):
                    cp.start()
            return carry

        with _phase("expert_stream_visits"):
            lax.fori_loop(0, count, visit_body, 0)
        with _phase("expert_stream_output"):  # Kimi's accumulator: probability-weighted routed latent, zero in the padding columns
            expert_output[:, pl.ds(0, K)] = b.mix[0:1].reshape(1, K)
            if expert_output.shape[1] > K:
                expert_output[:, pl.ds(K, expert_output.shape[1] - K)] = jnp.zeros((1, expert_output.shape[1] - K), F32)

    pl.run_scoped(body, *specs.values())


def run_routed_expert_stream(
    latent_vmem, selected_experts, selected_probabilities, local_route_counts, probability_totals,
    gate_up_ring, gate_up_scale_ring, down_ring, down_scale_ring, expert_output,
    gate_up_accumulator, down_accumulator, processed_routes_vmem, first_compact_source_vmem, second_compact_source_vmem,
    copy_expert, *, expert_input_size, expert_width, expert_output_size, progress=None, before_latent=None, advance_latent=None,
    under_latent=None, after_latent=None, router_scores=None, sixteen_row_passes=False, early_setup=False, final_groups=None, hot_routes=0,
    narrow_rows=0, before_visit=None, advance_latent_ready=None, triple_passes=False, unrolled_quantize=False, reduced_visits=False,
    route_picks=None, two_row_passes=False, before_advance=None, tables_under_latent=False, started_loads=0, few_row_passes=False,
    quad_passes=False, planned_sends=False, compact_few_rows=False, latent_pieces=None, early_gate_up_loads=False, slots=SLOTS, lead_loads=LEAD_LOADS,
    lead_after_tables=False, **unused,
):
    """``decode_megakernel._run_routed_expert_stream``'s signature; the scale rings, accumulators and compact sources are Kimi's loop's and
    unused here (the repacked arrays carry the scales; ``unused`` absorbs Kimi's scheduling options). ``before_latent``: the wait for the
    latent all-gather, which only the gathered and compact paths overlap with their routing-only work; the one-row and dense feeds wait
    first, as the caller used to (after ``under_latent``, see ``_stream``). ``sixteen_row_passes``: the gathered and compact paths' paired passes (``_stream``'s ``sixteen_rows``);
    ``early_setup``, ``final_groups``, ``hot_routes``, ``narrow_rows``, ``before_visit``, ``advance_latent_ready``, ``triple_passes``,
    ``unrolled_quantize``, ``reduced_visits``, ``route_picks``, ``two_row_passes``, ``before_advance``, ``tables_under_latent``,
    ``started_loads``, ``few_row_passes``, ``quad_passes``, ``planned_sends``, ``compact_few_rows``, ``latent_pieces``, ``early_gate_up_loads``, ``slots``,
    ``lead_loads``, ``lead_after_tables``: ``_stream``'s."""
    m = selected_experts.shape[0]
    gate_up_ring, down_ring = _native_rings(gate_up_ring, gate_up_scale_ring, down_ring, down_scale_ring)
    args = (
        latent_vmem, selected_experts, selected_probabilities, local_route_counts, probability_totals,
        gate_up_ring, down_ring, expert_output, copy_expert,
    )
    sizes = dict(expert_input_size=expert_input_size, expert_width=expert_width, expert_output_size=expert_output_size, progress=progress)
    if m <= DENSE_MAX:
        assert final_groups is None, "final_groups needs the gathered or compact stream"
        assert advance_latent is None, "the staged latent gather needs the gathered or compact stream's progress point"
        assert before_advance is None, "before_advance needs the gathered or compact stream's progress point"
        assert latent_pieces is None, "latent_pieces need the gathered or compact stream's progress point"
        assert not hot_routes, "expert replicas need the gathered or compact stream"
        assert not narrow_rows, "narrow passes need the gathered or compact stream"
        assert before_visit is None, "before_visit needs the gathered stream"
        assert route_picks is None, "route picks need the gathered stream"
        assert not tables_under_latent, "tables_under_latent needs the gathered or compact stream"
        assert not started_loads, "started_loads need the gathered or compact stream"
        assert not few_row_passes, "few-row passes need the gathered or compact stream"
        assert not planned_sends, "planned sends need the compact stream"
        assert not early_gate_up_loads, "early gate/up loads need the gathered or compact stream"
        assert slots == SLOTS, "another ring depth needs the gathered or compact stream"
        if under_latent is not None:
            under_latent()
        if before_latent is not None:
            before_latent()
        if after_latent is not None:
            after_latent()
        (_stream_single if m == EARLY_START_ROWS else _stream_dense)(*args, **sizes)
    else:
        _stream(*args, **sizes, before_latent=before_latent, advance_latent=advance_latent, under_latent=under_latent, after_latent=after_latent,
                router_scores=router_scores, sixteen_rows=sixteen_row_passes, early_setup=early_setup, final_groups=final_groups,
                hot_routes=hot_routes, narrow_rows=narrow_rows, before_visit=before_visit, advance_latent_ready=advance_latent_ready,
                triple_passes=triple_passes, unrolled_quantize=unrolled_quantize, reduced_visits=reduced_visits,
                route_picks=route_picks, two_row_passes=two_row_passes, before_advance=before_advance,
                tables_under_latent=tables_under_latent, started_loads=started_loads, few_row_passes=few_row_passes,
                quad_passes=quad_passes, planned_sends=planned_sends, compact_few_rows=compact_few_rows,
                latent_pieces=latent_pieces,
                early_gate_up_loads=early_gate_up_loads, slots=slots, lead_loads=lead_loads,
                lead_after_tables=lead_after_tables)
