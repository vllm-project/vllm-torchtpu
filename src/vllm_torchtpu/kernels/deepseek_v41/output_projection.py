# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused DeepSeek-V4.1 attention output projection: wo_a, then wo_b.

Computes ``buffered_matmul(wo_a_projection(x, wa, sa, None), wb, sb)`` in one
call. The wo_a result stays in VMEM instead of a write to HBM and a read back,
and the wo_b weight stream starts while the last wo_a groups compute. Both
matmuls are hand-scheduled on the two MXUs, and each wo_a group's quantize
runs inside the previous group's matmul.
Arithmetic and rounding match the two buffered kernels: wo_a quantizes each
group row of 4096 to FP8 with a BF16 scale; wo_b quantizes each full row of
8192 with an FP32 scale, whose amax the wo_a epilogues collect.

Up to MAX_TILE tokens (decode) are one tile, _tile. More (prefill) run as
_prefill_tile tiles of up to PREFILL_TILE: equal ones as grid steps of one
kernel, then a shorter last tile as a second, static call, each writing its
rows of one shared output. Every quantization is per row, so tiling does not
change any bits.
"""

import functools
import itertools
import math
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.collectives.util import chip_mate
from vllm_torchtpu.kernels.quantized_matmul.tuned_block_sizes import get_tpu_version
from vllm_torchtpu.layers.core.quantization import FP8_E4M3_MAX

HEADS_PER_GROUP = 8
# wo_b output columns per weight window, in a tile of up to MAX_TILE rows and
# in a prefill tile.
WINDOW = 1024
PREFILL_WINDOW = 512


class Depths(NamedTuple):
    # wo_a groups (x and weight slice) in flight.
    group: int
    # wo_b weight windows in flight. Window i + window refills after window
    # i's matmul, so each refill has window - 1 windows of compute to land.
    window: int
    # wo_a loop iterations at which the first `window` wo_b windows start;
    # the last iteration index means just before the final group's matmul.
    b_issue: tuple[int, ...]


# Rows per MXU accumulator and per quantize work item. fp8 matmul_acc_lhs
# takes multiples of it, so the rows held in VMEM are padded up to one.
QUANT_ROWS = 32
# MXU RHS tile edge; the hand-scheduled matmuls work in these tiles.
MXU_TILE = 256
# Tiles up to MAX_TILE. b_issue, v7 T288, 100 calls each: (5, 6, 7) 35.9 us,
# (4, 6, 7) 37.0 us, (4, 5, 6) 37.2 us, (3, 4, 5) 40.2 us; earlier starts take
# bandwidth from wo_a groups.
DEPTHS = Depths(group=3, window=3, b_issue=(5, 6, 7))
# Weight streams yield to activation and scale copies.
WEIGHT_PRIORITY = 1
# All of v7's VMEM: it holds a MAX_TILE tile with DEPTHS, or a PREFILL_TILE
# tile (56 MiB).
VMEM_LIMIT_BYTES = 64 * 1024**2
# A single tile of up to DECODE_TILE rows (decode, or a short prefill
# remainder) needs ~40 MiB (wo_b weight windows and wo_a groups dominate).
# Claiming all of VMEM there leaves XLA no room to keep the layer's small
# live values (mHC gates, router weights) in VMEM across the call, so it
# evicts them before it and fetches them back, exposed, after it.
DECODE_TILE = 64
DECODE_VMEM_LIMIT_BYTES = 48 * 1024**2
MAX_TILE = 352
# Every tile re-reads all 75.5 MB of weights, so a prefill tile is as many rows
# as an MXU's accumulators hold, in two passes for wo_a.
PREFILL_TILE = 1024
# A prefill tile's x half and weight block are copied in this many parts.
COPY_PARTS = 4
# Token counts in (MAX_TILE, TWO_TILE_MIN) take the two-kernel chain, measured
# when they ran as two fused tiles that each read the full weights (v7, 50
# calls each, fused vs chain: T384 64.3 vs 63.3 us, T416 65.3 vs 69.9 us).
# They now fit one PREFILL_TILE tile; not re-measured.
TWO_TILE_MIN = 416
# Row granule of the 2D output DMA: Mosaic rejects bf16 row slices that are
# not whole (16, 128) tiles (v7: T = 1, 100, 300 failed to compile).
STORE_ROWS = 16


_LANES = 128


def is_supported(
    x: jax.Array, wa: jax.Array, sa: jax.Array, wb: jax.Array, sb: jax.Array
) -> bool:
    """Whether inputs match the v7 output-projection contract at a token count
    where the fused kernel beats the two-kernel chain."""
    return (
        x.ndim == 3
        and (0 < x.shape[0] <= MAX_TILE or x.shape[0] >= TWO_TILE_MIN)
        and x.shape[1:] == (64, 512)
        and wa.shape == (4096, 8192)
        and sa.shape == (8192,)
        and wb.shape == (8192, 5120)
        and sb.shape == (5120,)
        and x.dtype == jnp.bfloat16
        and wa.dtype == jnp.float8_e4m3fn
        and wb.dtype == jnp.float8_e4m3fn
        and sa.dtype == jnp.float32
        and sb.dtype == jnp.float32
        and get_tpu_version() == 7
    )


def _kernel(
    # HBM inputs and output; each grid step reads and writes rows
    # start .. start + tokens.
    x,  # [T, 64, 512] bf16
    wa,  # [4096, 8192] fp8
    sa,  # [8, 1024] f32
    wb,  # [8192, 5120] fp8
    sb,  # [5120] f32
    *refs,
    tile: Callable,
    tokens: int,
    start: int | None,
    x_base: int,
):
    # start None: grid step i covers rows i * tokens, found at run time, so
    # the full tiles share one body for any token count. A static start > 0
    # is the shorter remainder tile, which takes the full tiles' output as
    # an input aliased to its own; their rows pass through.
    if start is None:
        start = pl.multiple_of(pl.program_id(0) * tokens, QUANT_ROWS)
    elif start:
        refs = refs[1:]
    tile(x, wa, sa, wb, sb, *refs, start=start, tokens=tokens, x_base=x_base)


def _aligned(start, size):
    if not isinstance(start, int):
        start = pl.multiple_of(start, size)
    return pl.ds(start, size)


def _accumulators(chunks: int, block_pairs: int = 2):
    """accs[mx][p][m]: one [QUANT_ROWS, 256] f32 accumulator per MXU mx,
    block pair p and row chunk m."""
    return tuple(
        tuple(
            tuple(
                jax.empty_ref(
                    jax.ShapeDtypeStruct((QUANT_ROWS, MXU_TILE), jnp.float32),
                    memory_space=pltpu.ACC(mx),
                )
                for _ in range(chunks)
            )
            for _ in range(block_pairs)
        )
        for mx in range(2)
    )


def _mxu_matmul(accs, lhs, rhs, k_tiles, epilogue, quant=None, rhs_ready=None):
    """lhs(rows, ks) @ rhs(ks, cols) over all row chunks.

    Every matmul is hand-scheduled, CSA2-style: with P block pairs
    (len(accs[0])), an output window is 2 * P 256-column blocks, MXU mx
    owning blocks P * mx + p, with one [QUANT_ROWS, 256] accumulator per row
    chunk. K tiles stream through two RHS staging registers; one pair pops
    while the next streams. Each output column is still one full-K MXU
    accumulation.

    epilogue(p, mx, m, value) consumes each popped [QUANT_ROWS, 256] block.
    quant(c), c in [0, chunks), is one vector work item; the items are
    spread evenly over the K-tile pairs of every block pair.
    rhs_ready(p, kb), if given, runs before K tile kb of block pair p is
    pushed (to wait for its weights).
    """
    block_pairs, chunks = len(accs[0]), len(accs[0][0])
    pairs = k_tiles // 2

    def push(p, kb, stage):
        if rhs_ready is not None:
            rhs_ready(p, kb)
        for mx in range(2):
            block = pl.ds((block_pairs * mx + p) * MXU_TILE, MXU_TILE)
            pltpu.matmul_push_rhs(
                rhs(_aligned(kb * MXU_TILE, MXU_TILE), block), stage, mx
            )

    def acc(p, kb, stage):
        for m in range(chunks):
            part = lhs(
                pl.ds(m * QUANT_ROWS, QUANT_ROWS), _aligned(kb * MXU_TILE, MXU_TILE)
            )
            for mx in range(2):
                pltpu.matmul_acc_lhs(
                    accs[mx][p][m], part, load_staged_rhs=stage if m == 0 else None
                )

    def two(p, kb, following):
        # Tiles kb (staged in 0) and kb + 1; stage `following` behind.
        push(p, kb + 1, 1)
        acc(p, kb, 0)
        if following is not None:
            fp, fkb = following
            push(fp, fkb, 0)
        acc(p, kb + 1, 1)

    def pop(p):
        for mx in range(2):
            for m in range(chunks):
                epilogue(p, mx, m, pltpu.matmul_pop(accs[mx][p][m]))

    # Fully unrolled: a loop around the K-tile pairs refills the MXU
    # pipeline every iteration (v7 T288 wo_a group, VMEM-resident: fori
    # 2.60 us vs unrolled 2.15 us with the quantize interleaved).
    seq = [(p, 2 * j) for p in range(block_pairs) for j in range(pairs)]
    at = {}
    if quant is not None:
        for c in range(chunks):
            at.setdefault(c * len(seq) // chunks, []).append(c)
    # Block pair 0 pops right after pair 1's first K-tile pair, so its
    # epilogue runs beside pair 1's MXU work (v7 T288 wo_a group,
    # VMEM-resident, quantize interleaved: 2.11 us vs 2.51 us popping
    # both pairs at the end).
    push(0, 0, 0)
    for i, (p, kb) in enumerate(seq):
        two(p, kb, seq[i + 1] if i + 1 < len(seq) else None)
        if quant is not None:
            for c in at.get(i, ()):
                quant(c)
        if block_pairs > 1 and i == pairs:
            pop(0)
    for p in range(1 if block_pairs > 1 else 0, block_pairs):
        pop(p)


def _succ(slot, depth):
    # Next ring slot. Loops carry the slot instead of computing i % depth,
    # a scalar division.
    if isinstance(slot, int):
        return (slot + 1) % depth
    return jnp.where(slot == depth - 1, 0, slot + 1)


def _tile(
    x,
    wa,
    sa,
    wb,
    sb,
    out,  # [T, 5120] bf16
    # VMEM scratch; P is tokens rounded up to QUANT_ROWS. Padding rows of xb
    # stay zero, so they quantize and project to zeros.
    xb,  # [group depth, P, 8, 512] bf16
    wab,  # [group depth, 4096, 1024] fp8
    # Quantized wo_a input of groups g and g + 1; once wo_a is done, the
    # quantized wo_b input, columns slot * 4096 .. (slot + 1) * 4096.
    qa,  # [2, P, 4096] fp8
    ia,  # [2, P, 1] f32, wo_a's BF16 inverse scales
    y,  # [P, 8192] bf16, wo_a output
    ya,  # [P, 1] f32, running row amax of y
    xs,  # [P, 1] f32, wo_b's row scales
    wbb,  # [window depth, 8192, WINDOW] fp8
    sav,  # [8, 1024] f32
    sbv,  # [5120] f32
    ob,  # [2, P, WINDOW] bf16
    xsem,
    wsem,
    bsem,
    osem,
    ssem,
    *,
    start: int,
    tokens: int,
    x_base: int,
):
    rows_p = y.shape[0]
    groups = x.shape[1] // HEADS_PER_GROUP
    width = wa.shape[1] // groups
    windows = wb.shape[1] // WINDOW
    chunks = rows_p // QUANT_ROWS
    half = qa.shape[2]
    group_depth, window_depth = xb.shape[0], wbb.shape[0]

    def x_copy(g, slot):
        return pltpu.make_async_copy(
            x.at[
                pl.ds(x_base + start, tokens),
                pl.ds(g * HEADS_PER_GROUP, HEADS_PER_GROUP),
            ],
            xb.at[slot, pl.ds(0, tokens)],
            xsem.at[slot],
        )

    def wa_copy(g, slot):
        return pltpu.make_async_copy(
            wa.at[:, pl.ds(g * width, width)],
            wab.at[slot],
            wsem.at[slot],
        )

    def wb_copy(i, slot):
        return pltpu.make_async_copy(
            wb.at[:, pl.ds(i * WINDOW, WINDOW)],
            wbb.at[slot],
            bsem.at[slot],
        )

    # The output DMA moves whole bf16 row tiles; out has room for the zero
    # padding rows past the last token, which the caller slices off.
    stored = -(-tokens // STORE_ROWS) * STORE_ROWS

    def out_copy(i):
        return pltpu.make_async_copy(
            ob.at[i % 2, pl.ds(0, stored)],
            out.at[pl.ds(start, stored), pl.ds(i * WINDOW, WINDOW)],
            osem.at[i % 2],
        )

    sa_copy = pltpu.make_async_copy(sa, sav, ssem.at[0])
    sb_copy = pltpu.make_async_copy(sb, sbv, ssem.at[1])

    # The quantized wo_a input alternates between two slots. Callers pass the
    # slot as a Python int: with a traced index the compiler cannot tell the
    # slots apart and keeps one group's quantize stores ahead of the other
    # group's matmul loads.
    def quantize_a(xslot, slot, rows=None):
        # Same operations as wo_a_projection's quantized _kernel body. Rows
        # are independent, so a row chunk gives the same bits as the whole.
        rows = pl.ds(0, rows_p) if rows is None else rows
        v = xb[xslot, rows].reshape(rows.size, -1)
        amax = jnp.max(jnp.abs(v), axis=1, keepdims=True)
        inv = (FP8_E4M3_MAX / jnp.maximum(amax, jnp.bfloat16(1e-30))).astype(
            jnp.bfloat16
        )
        qa[slot, rows] = (v * inv).astype(qa.dtype)
        ia[slot, rows] = inv.astype(jnp.float32)

    aligned = _aligned
    accs = _accumulators(chunks)

    def mxu_matmul(lhs, rhs, k_tiles, epilogue, quant=None):
        _mxu_matmul(accs, lhs, rhs, k_tiles, epilogue, quant)

    def project_a(g, wslot, slot, quant=None):
        def epilogue(p, mx, m, r):
            rows = pl.ds(m * QUANT_ROWS, QUANT_ROWS)
            block = (2 * mx + p) * MXU_TILE
            cols = aligned(g * width + block, MXU_TILE)
            at = pl.ds(g, 1), pl.ds(block, MXU_TILE)
            v = ((r * (1.0 / ia[slot, rows])) * sav[at]).astype(y.dtype)
            y[rows, cols] = v
            # wo_b's row amax, exact: max is order independent.
            ya[rows] = jnp.maximum(
                ya[rows],
                jnp.max(jnp.abs(v), axis=1, keepdims=True).astype(ya.dtype),
            )

        mxu_matmul(
            lambda r, k: qa[slot, r, k],
            lambda k, c: wab[wslot, k, c],
            wab.shape[1] // MXU_TILE,
            epilogue,
            quant,
        )

    def issue_b(g):
        for i, at in enumerate(DEPTHS.b_issue):
            if isinstance(g, int):
                if g == at:
                    wb_copy(i, i).start(priority=WEIGHT_PRIORITY)
            else:

                @pl.when(g == at)
                def _(i=i):
                    wb_copy(i, i).start(priority=WEIGHT_PRIORITY)

    with jax.named_scope("op_start"):
        sa_copy.start()
        # Group 0's matmul needs both x0 and wa0; queue wa0 right behind x0
        # instead of behind every activation copy.
        x_copy(0, 0).start()
        wa_copy(0, 0).start()
        for g in range(1, group_depth):
            x_copy(g, g).start()
        sb_copy.start()
        for g in range(1, group_depth):
            wa_copy(g, g).start(priority=WEIGHT_PRIORITY)
        ya[...] = jnp.zeros(ya.shape, ya.dtype)
        if rows_p > tokens:
            pad = xb.at[:, tokens:]
            pad[...] = jnp.zeros(pad.shape, xb.dtype)
        x_copy(0, 0).wait()
        quantize_a(0, 0)
        sa_copy.wait()

    # Step g quantizes group g + 1 and multiplies group g; the two are
    # independent, so the quantize's row chunks run between the matmul's
    # K-tile pairs. slot is g's parity, static in every caller; cur is g's
    # ring slot, which group g + group_depth reuses once g's matmul is done.
    # Returns g + 1's slot.
    def step(g, slot, cur):
        nxt = _succ(cur, group_depth)
        with jax.named_scope("op_a_group"):
            # Both waits first: the scheduler does not move vector work
            # across a DMA wait, so a wait between the two would serialize them.
            x_copy(g + 1, nxt).wait()
            wa_copy(g, cur).wait()
            project_a(
                g,
                cur,
                slot,
                lambda j: quantize_a(
                    nxt, 1 - slot, aligned(j * QUANT_ROWS, QUANT_ROWS)
                ),
            )

        if isinstance(g, int):
            if g + group_depth < groups:
                x_copy(g + group_depth, cur).start()
                wa_copy(g + group_depth, cur).start(priority=WEIGHT_PRIORITY)
        else:

            @pl.when(g + group_depth < groups)
            def _():
                x_copy(g + group_depth, cur).start()
                wa_copy(g + group_depth, cur).start(priority=WEIGHT_PRIORITY)

        issue_b(g)
        return nxt

    with jax.named_scope("op_a_first"):
        # Group 0's matmul needs only wa0, which lands before x1: run it
        # first instead of waiting for x1 with the steady-state step.
        wa_copy(0, 0).wait()
        project_a(0, 0, 0)
        x_copy(1, 1).wait()
        quantize_a(1, 1)
    x_copy(group_depth, 0).start()
    wa_copy(group_depth, 0).start(priority=WEIGHT_PRIORITY)
    issue_b(0)

    # Two steps per iteration, so every quantized-input slot is static; the
    # rest run straight-line. Every copy of a matmul is 0.3 MB of code, so
    # group 1 and wo_b's window 0 stay in their loops: at 2.7 MB a 512-row
    # tile's call behind another large kernel waited 16 us at its start for
    # its own instructions, at 1.8 MB it does not (v7).
    pairs = (groups - 2) // 2

    def pair(p, cur):
        g = 2 * p + 1
        return step(g + 1, 0, step(g, 1, cur))

    jax.lax.fori_loop(0, pairs, pair, jnp.int32(1))
    for g in range(1 + 2 * pairs, groups - 1):
        step(g, g % 2, g % group_depth)

    with jax.named_scope("op_a_last"):
        g = groups - 1
        issue_b(g)
        wa_copy(g, g % group_depth).wait()
        project_a(g, g % group_depth, g % 2)

    def project_b(i, slot):
        def epilogue(p, mx, m, z):
            r = pl.ds(m * QUANT_ROWS, QUANT_ROWS)
            block = (2 * mx + p) * MXU_TILE
            scale = sbv[aligned(i * WINDOW + block, MXU_TILE)][None, :]
            ob[i % 2, r, pl.ds(block, MXU_TILE)] = ((z * xs[r]) * scale).astype(
                out.dtype
            )

        mxu_matmul(
            lambda r, k: qa[k.start // half, r, pl.ds(k.start % half, k.size)],
            lambda k, c: wbb[slot, k, c],
            y.shape[1] // MXU_TILE,
            epilogue,
        )

    def refill_and_store(i, slot):
        @pl.when(i + window_depth < windows)
        def _():
            wb_copy(i + window_depth, slot).start(priority=WEIGHT_PRIORITY)

        out_copy(i).start()

    # Same operations and order as buffered._quantize_rows. Window 0's weights
    # land during wo_a, so its matmul only waits for the quantize. Running it
    # on all rows at once beats splitting it into two row chunks that each
    # start as soon as they are quantized (v7 T288: 36.0 us vs 36.7 us).
    with jax.named_scope("op_b_quant"):
        s = ya[...] * jnp.float32(1.0 / 448.0)
        xs[...] = jnp.where(s == 0, 1.0, s)
        sb_copy.wait()
        for r in range(0, rows_p, QUANT_ROWS):
            rows = pl.ds(r, QUANT_ROWS)
            scale = xs[rows]
            for c in range(0, y.shape[1], width):
                a = y[rows, pl.ds(c, width)].astype(jnp.float32)
                qa[c // half, rows, pl.ds(c % half, width)] = jnp.clip(
                    a / scale, -448.0, 448.0
                ).astype(qa.dtype)

    # Same operations as buffered._kernel's window loop. slot is window i's
    # ring slot, which window i + window_depth refills; returns i + 1's slot.
    def window(i, slot):
        with jax.named_scope("op_b_window"):
            wb_copy(i, slot).wait()

            @pl.when(i >= 2)
            def _():
                out_copy(i - 2).wait()

            project_b(i, slot)

        refill_and_store(i, slot)
        return _succ(slot, window_depth)

    jax.lax.fori_loop(0, windows, window, jnp.int32(0))

    with jax.named_scope("op_drain"):
        out_copy(windows - 2).wait()
        out_copy(windows - 1).wait()


def _spread(count: int, blocks: range) -> dict[int, list[int]]:
    """Items 0 .. count - 1 in order, evenly over ``blocks``: block -> its items."""
    out: dict[int, list[int]] = {}
    for i in range(count):
        out.setdefault(blocks[i * len(blocks) // count], []).append(i)
    return out


def _prefill_tile(
    x,
    wa,
    sa,
    wb,
    sb,
    tick,  # SMEM [1] i32, always 0: see block below
    out,  # [T, 5120] bf16
    # VMEM scratch. H is a row half: half of tokens, rounded up to QUANT_ROWS.
    xb,  # [3, 512 / 128, H, 8, 128] bf16, x by 128-lane column block
    wab,  # [2, 4096, 1024] fp8
    # Quantized inputs: wo_a's row half h in slot h; wo_b's row half h, K half k
    # in slot 2 * (1 - h) + k, so its first rows do not wait for wo_a's last.
    qa,  # [4, H, 4096] fp8
    iq,  # [H, 128] bf16, wo_a's inverse scales of the half being quantized
    ia,  # [2, H, 128] f32, 1 / inverse scale of each half
    ib,  # [H, 128] f32, ia of the half whose bank 1 is still to pop
    y,  # [2H, 8192] bf16, wo_a output
    ya,  # [2H, 128] bf16, running row amax of y, by lane
    xs,  # [2H, 128] f32, wo_b's row scales
    rs,  # [2H, 128] f32, 1 / xs
    wbb,  # [2, 8192, PREFILL_WINDOW] fp8
    sav,  # [8, 1024] f32
    sbv,  # [5120] f32
    ob,  # [2, 2H, PREFILL_WINDOW] bf16
    xsem,
    wsem,
    bsem,
    osem,
    ssem,
    *,
    start: int | jax.Array,
    tokens: int,
    x_base: int,
):
    """The fused projection of one tile of more than MAX_TILE rows.

    A pass fills an MXU's 32 row-chunk accumulators as two banks of 16:
    wo_a's pass (g, h) is row half h of group g, a bank per half of the group's
    columns; wo_b's pass i is window i, a bank per row half. Each weight thus
    streams once for all rows.

    The MXUs are the limit in wo_b and close to it in wo_a, and their queue is
    shallow, so all other work (quantizing the next pass's input, popping the
    last results, starting copies) is cut into scheduling blocks and dealt out
    evenly beside the matmuls. v7, 1,024 rows: 78 us, of which wo_a's 101 MB
    take 34 from HBM and wo_b's matmuls 38.
    """
    half = y.shape[0] // 2
    chunks = half // QUANT_ROWS
    groups, width = sa.shape
    windows = wb.shape[1] // PREFILL_WINDOW
    columns = xb.shape[1]
    pairs = HEADS_PER_GROUP // 2
    tiles_a, tiles_b = wa.shape[0] // MXU_TILE, wb.shape[0] // MXU_TILE
    # K tiles a block: at most 256 cycles of matmuls. Shorter ones do not hide the
    # quantize's cross-lane max, which takes 150 (v7, 2 x 1,024 rows: 205 us in
    # blocks of 64 cycles, 177 of 128); in longer ones the MXUs run dry.
    span = 4 if chunks <= 8 else 2
    # A bank's results pop beside the first tiles_a K tiles of the bank after it.
    pop_blocks = range(1, tiles_a // span)
    a_blocks = range(2 * tiles_a // span)
    accs = _accumulators(chunks)

    def when(cond, body):
        if isinstance(cond, bool):
            if cond:
                body()
        else:
            pl.when(cond)(body)

    def block(n, body):
        # A scheduling block: always true, but the compiler moves no work across a
        # condition it cannot decide, and cannot merge two that differ. In one block
        # a pass it puts 400 bundles of quantize between two matmuls (v7, 2 x 1,024
        # rows: 368 us against 257 with blocks).
        pl.when(tick[0] >= n - 1024)(body)

    def chunk_rows(c, h=0):
        return pl.ds(h * half + c * QUANT_ROWS, QUANT_ROWS)

    # Copies come in COPY_PARTS, rows or K tiles in the order of their use, so a
    # pass starts on the first part. Their starts are dealt over the blocks: each
    # is 16 bundles without a matmul.
    all_parts = range(COPY_PARTS)
    x_parts = [
        range(q * chunks // COPY_PARTS, (q + 1) * chunks // COPY_PARTS)
        for q in all_parts
    ]

    def x_rows(h, q):
        lo, hi = (
            h * half + c * QUANT_ROWS for c in (x_parts[q].start, x_parts[q].stop)
        )
        return lo, max(min(hi, tokens) - lo, 0), hi

    def x_copies(g, h, slot, parts=all_parts):
        """The copies of half (g, h) into slot, in the order of use."""
        copies = []
        for q in parts:
            lo, size, _ = x_rows(h, q)
            for c in range(columns if size else 0):
                src = x.at[
                    pl.ds(x_base + start + lo, size),
                    pl.ds(g * HEADS_PER_GROUP, HEADS_PER_GROUP),
                    pl.ds(c * _LANES, _LANES),
                ]
                dst = xb.at[slot, c, pl.ds(lo - h * half, size)]
                copies.append(pltpu.make_async_copy(src, dst, xsem.at[slot, q]))
        return copies

    def x_wait(g, h, slot, q):
        for copy in x_copies(g, h, slot, (q,)):
            copy.wait()
        lo, size, hi = x_rows(h, q)
        if lo + size < hi:
            # Rows past the last token quantize and project to zeros.
            pad = xb.at[slot, :, pl.ds(lo - h * half + size, hi - lo - size)]
            pad[...] = jnp.zeros(pad.shape, pad.dtype)

    def wa_copy(g, slot, q):
        ks = pl.ds(q * wa.shape[0] // COPY_PARTS, wa.shape[0] // COPY_PARTS)
        return pltpu.make_async_copy(
            wa.at[ks, pl.ds(g * width, width)], wab.at[slot, ks], wsem.at[slot, q]
        )

    def wb_copy(i, slot, q):
        ks = pl.ds(q * wb.shape[0] // COPY_PARTS, wb.shape[0] // COPY_PARTS)
        cols = pl.ds(i * PREFILL_WINDOW, PREFILL_WINDOW)
        return pltpu.make_async_copy(
            wb.at[ks, cols], wbb.at[slot, ks], bsem.at[slot, q]
        )

    stored = -(-tokens // STORE_ROWS) * STORE_ROWS

    def out_copy(i, h):
        size = min(half, stored - h * half)
        cols = pl.ds(i * PREFILL_WINDOW, PREFILL_WINDOW)
        return pltpu.make_async_copy(
            ob.at[i % 2, pl.ds(h * half, size)],
            out.at[pl.ds(start + h * half, size), cols],
            osem.at[i % 2, h],
        )

    sa_copy = pltpu.make_async_copy(sa, sav, ssem.at[0])
    sb_copy = pltpu.make_async_copy(sb, sbv, ssem.at[1])

    def x_words(slot, c, pair, column):
        # Heads 2 * pair and 2 * pair + 1 of a row chunk in the low and high half
        # of each 32-bit lane: one strided load for 8 rows of both, where bf16
        # loads take four.
        flat = xb.at[slot, column].bitcast(jnp.int32).reshape(half * pairs, _LANES)
        return flat[pl.ds(c * QUANT_ROWS * pairs + pair, QUANT_ROWS, stride=pairs), :]

    def scale_a(h, slot, c):
        """Row chunk c's BF16 inverse scales, as wo_a_projection's."""
        amax = None
        for pair, column in itertools.product(range(pairs), range(columns)):
            words = x_words(slot, c, pair, column)
            v = jnp.abs(pltpu.bitcast(words, jnp.bfloat16))
            amax = v if amax is None else jnp.maximum(amax, v)
        words = pltpu.bitcast(amax, jnp.int32)
        low, high = (
            jax.lax.bitcast_convert_type(w, jnp.float32)
            for w in (words << 16, words & -65536)
        )
        amax = jnp.max(jnp.maximum(low, high), axis=1, keepdims=True)
        amax = jnp.maximum(amax.astype(jnp.bfloat16), jnp.bfloat16(1e-30))
        inv = (FP8_E4M3_MAX / amax).astype(jnp.bfloat16)
        rows, shape = chunk_rows(c), (QUANT_ROWS, _LANES)
        iq[rows] = jnp.broadcast_to(inv, shape)
        ia[h, rows] = jnp.broadcast_to(1.0 / inv.astype(jnp.float32), shape)

    def quantize_a(h, slot, c):
        rows = chunk_rows(c)
        inv = iq[rows]
        for pair, column in itertools.product(range(pairs), range(columns)):
            words = x_words(slot, c, pair, column)
            for head, bits in ((2 * pair, words), (2 * pair + 1, words >> 16)):
                v = jax.lax.bitcast_convert_type(bits.astype(jnp.int16), x.dtype)
                lanes = pl.ds((head * columns + column) * _LANES, _LANES)
                qa[h, rows, lanes] = (v * inv).astype(qa.dtype)

    def prepare_a(h, slot, n):
        """Block n of quantizing a half: row chunk n, scaled a block ahead, where
        the cross-lane max has time to land."""
        for c in range(chunks):
            if max(c - 1, 0) == n:
                scale_a(h, slot, c)
        for c in range(chunks):
            if max(c, 1) == n:
                quantize_a(h, slot, c)

    # The block of prepare_a that first reads row part q.
    x_first = [max(part.start - 1, 0) for part in x_parts]

    def run_pass(lhs, rhs, tiles, columns_of, epilogue, trailing, beside, before):
        """Two banks of ``tiles`` K tiles: bank p of MXU mx accumulates
        lhs(p, rows, kb) @ rhs(ks, 256-column block columns_of(mx, p)).

        K tile t + 1 is staged half way through tile t. epilogue(p, mx, m, v)
        takes bank 0's results beside bank 1's matmuls; bank 1's are left to the
        next pass, which gets them as ``trailing``(mx, m). beside(n) is block n's
        other work, before(n) what it waits for.
        """

        def push(t):
            p, kb = divmod(t, tiles)
            ks = pl.ds(kb * MXU_TILE, MXU_TILE)
            for mx in range(2):
                cols = pl.ds(columns_of(mx, p) * MXU_TILE, MXU_TILE)
                pltpu.matmul_push_rhs(rhs(ks, cols), t % 2, mx)

        pops = _spread(2 * chunks, pop_blocks)

        def body(n):
            for t in range(n * span, (n + 1) * span):
                p, kb = divmod(t, tiles)
                for m in range(chunks):
                    if m == chunks // 2 and t + 1 < 2 * tiles:
                        push(t + 1)
                    rows = lhs(p, chunk_rows(m), kb)
                    for mx in range(2):
                        pltpu.matmul_acc_lhs(
                            accs[mx][p][m], rows, load_staged_rhs=None if m else t % 2
                        )
            p, n_bank = divmod(n, tiles // span)
            pop = bank_pop(epilogue, 0) if p else trailing
            for i in pops.get(n_bank, ()) if pop else ():
                pop(i % 2, i // 2)
            beside(n)

        for n in range(2 * tiles // span):
            before(n)
            if n == 0:
                push(0)
            block(n, functools.partial(body, n))

    def bank_pop(epilogue, p):
        return lambda mx, m: epilogue(p, mx, m, pltpu.matmul_pop(accs[mx][p][m]))

    def staged(kb):
        """The block that stages a pass's K tile kb."""
        return max(kb - 1, 0) // span

    def epilogue_a(g, h):
        def epilogue(p, mx, m, r):
            rows, half_rows = chunk_rows(m, h), chunk_rows(m)
            # The next pass overwrites ia[h] before it pops bank 1.
            inv = ib[half_rows] if p else ia[h, half_rows]
            if not p and not mx:
                ib[half_rows] = inv
            first = (2 * mx + p) * MXU_TILE
            scale = sav[pl.ds(g, 1), pl.ds(first, MXU_TILE)]
            amax = ya[rows]
            for c in range(0, MXU_TILE, _LANES):
                lanes = slice(c, c + _LANES)
                v = ((r[:, lanes] * inv) * scale[:, lanes]).astype(y.dtype)
                y[rows, _aligned(g * width + first + c, _LANES)] = v
                amax = jnp.maximum(amax, jnp.abs(v))
            ya[rows] = amax

        return epilogue

    def epilogue_b(i):
        def epilogue(p, mx, m, z):
            rows = chunk_rows(m, p)
            row_scale = xs[rows]
            cols = _aligned(i * PREFILL_WINDOW + mx * MXU_TILE, MXU_TILE)
            scale = sbv[cols][None, :]
            for c in range(0, MXU_TILE, _LANES):
                lanes = slice(c, c + _LANES)
                v = ((z[:, lanes] * row_scale) * scale[:, lanes]).astype(out.dtype)
                ob[i % 2, rows, pl.ds(mx * MXU_TILE + c, _LANES)] = v

        return epilogue

    def project_a(g, h, slot, trailing, beside, before=lambda n: None):
        run_pass(
            lambda p, rows, kb: qa[h, rows, pl.ds(kb * MXU_TILE, MXU_TILE)],
            lambda ks, cols: wab[slot, ks, cols],
            tiles_a,
            lambda mx, p: 2 * mx + p,
            epilogue_a(g, h),
            trailing,
            beside,
            before,
        )

    def step(g, h, xslot, wslot, trailing):
        """wo_a's pass (g, h), quantizing the half after it from the next x slot
        and refilling the slots the pass before this one freed. Returns that slot."""
        nxt = _succ(xslot, xb.shape[0])

        def before(n):
            for q in all_parts:
                if n == x_first[q]:
                    x_wait(g + h, 1 - h, nxt, q)
                if h == 0 and n == staged(q * tiles_a // COPY_PARTS):
                    wa_copy(g, wslot, q).wait()

        refills = x_copies(g + 1 + h, 1 - h, xslot)
        refill_at = _spread(len(refills), a_blocks)

        def beside(n):
            prepare_a(1 - h, nxt, n)

            def refill():
                for i in refill_at.get(n, ()):
                    refills[i].start(priority=WEIGHT_PRIORITY)

            when(g + 1 + h < groups, refill)
            if h == 0 and not isinstance(g, int) and n < COPY_PARTS:
                copy = wa_copy(g + 1, _succ(wslot, wab.shape[0]), n)
                when(g + 1 < groups, lambda: copy.start(priority=WEIGHT_PRIORITY))
            if h == 1 and n < 2 * COPY_PARTS:
                # No activation is left to copy: wo_b's first two windows.
                i, q = divmod(n, COPY_PARTS)
                copy = wb_copy(i, i, q)
                when(g == groups - 2, lambda: copy.start(priority=WEIGHT_PRIORITY))

        with jax.named_scope("op_a_step"):
            project_a(g, h, wslot, trailing, beside, before)
        return nxt

    with jax.named_scope("op_start"):
        # The first half alone in the fast queue, since everything waits for it.
        # The rest in the order of use, a few a block: copies under way share the
        # bandwidth (v7, 2 x 1,024 rows, all at once: 2 us more).
        sa_copy.start()
        for copy in x_copies(0, 0, 0):
            copy.start()
        ya[...] = jnp.zeros(ya.shape, ya.dtype)
        copies = [wa_copy(0, 0, q) for q in all_parts]
        copies += x_copies(0, 1, 1) + x_copies(1, 0, 2)
        copies += [wa_copy(1, 1, q) for q in all_parts] + [sb_copy]
        copies_at = _spread(len(copies), range(chunks))

        def quantize_first(n):
            prepare_a(0, 0, n)
            for i in copies_at.get(n, ()):
                copies[i].start(priority=WEIGHT_PRIORITY)

        for n in range(chunks):
            for q in all_parts:
                if n == x_first[q]:
                    x_wait(0, 0, 0, q)
            block(n, functools.partial(quantize_first, n))
        sa_copy.wait()

    # A pass pops the last one's bank 1, so the loop's body is (g, 1), (g + 1, 0).
    xslot = step(0, 0, 0, 0, None)

    def two_steps(g, slots):
        xslot, wslot = slots
        xslot = step(g, 1, xslot, wslot, bank_pop(epilogue_a(g, 0), 1))
        wslot = _succ(wslot, wab.shape[0])
        xslot = step(g + 1, 0, xslot, wslot, bank_pop(epilogue_a(g, 1), 1))
        return xslot, wslot

    jax.lax.fori_loop(0, groups - 1, two_steps, (jnp.int32(xslot), jnp.int32(0)))

    # wo_b's input is quantized beside wo_a's last pass and window 0, which are
    # short of VALU: its pieces (row half, eighth of K, row chunk) are dealt out
    # evenly, in the order window 0 multiplies them, from the block after the
    # first row scale to the last piece's use.
    popped = {
        i // 2: n for n, pops in _spread(2 * chunks, pop_blocks).items() for i in pops
    }
    eighth = y.shape[1] // 8
    pieces = list(itertools.product(range(2), range(8), range(chunks)))
    dealt = {}
    last_block = len(a_blocks) + tiles_b * 15 // 8 // span
    for n in range(popped[0] + 2, last_block):
        ready = [p for p in pieces if n >= p[0] * len(a_blocks) + popped[p[2]] + 2]
        dealt[n] = ready[: -(-len(pieces) // (last_block - n))]
        pieces = [p for p in pieces if p not in dealt[n]]
        assert all(
            n < len(a_blocks) + (p[0] * tiles_b + p[1] * tiles_b // 8) // span
            for p in dealt[n]
        ), "window 0 reads a piece before its block"

    def prepare_b(h, n):
        """Block n of pass h of the two, which pops row half h's last results."""
        for c in range(chunks):
            if n == popped[c] + 1:
                rows, shape = chunk_rows(c, h), (QUANT_ROWS, _LANES)
                s = jnp.max(ya[rows], axis=1, keepdims=True).astype(jnp.float32)
                s = s * jnp.float32(1.0 / 448.0)
                scale = jnp.where(s == 0, 1.0, s)
                xs[rows] = jnp.broadcast_to(scale, shape)
                rs[rows] = jnp.broadcast_to(1.0 / scale, shape)
        for half_b, e, c in dealt.get(h * len(a_blocks) + n, ()):
            rows = chunk_rows(c, half_b)
            for k in range(e * eighth, (e + 1) * eighth, _LANES):
                # No clip: |a / scale| exceeds 448 by rounding at most, which the
                # conversion to FP8 takes back.
                a = y[rows, pl.ds(k, _LANES)].astype(jnp.float32)
                k_half, k = divmod(k, qa.shape[2])
                slot = 2 * (1 - half_b) + k_half
                v = (a * rs[rows]).astype(qa.dtype)
                qa[slot, chunk_rows(c), pl.ds(k, _LANES)] = v

    with jax.named_scope("op_a_last"):
        g = groups - 1
        trailing = bank_pop(epilogue_a(g, 0), 1)
        project_a(g, 1, g % wab.shape[0], trailing, functools.partial(prepare_b, 0))
        sb_copy.wait()

    def window(i, slot, trailing, vector=lambda n: None):
        nxt = _succ(slot, wbb.shape[0])
        popped_at = pop_blocks.stop

        def before(n):
            if n == 0:

                @pl.when(i >= 2)
                def _():
                    for h in range(2):
                        out_copy(i - 2, h).wait()

            for q in all_parts:
                if n == staged(q * tiles_b // COPY_PARTS):
                    wb_copy(i, slot, q).wait()

        def beside(n):
            vector(n)
            if not isinstance(i, int) and n < COPY_PARTS:
                copy = wb_copy(i + 1, nxt, n)
                when(i + 1 < windows, lambda: copy.start(priority=WEIGHT_PRIORITY))
            if n == popped_at:
                when(i >= 1, lambda: out_copy(i - 1, 1).start())
            if n == popped_at + tiles_b // span:
                out_copy(i, 0).start()

        with jax.named_scope("op_b_window"):
            run_pass(
                lambda p, rows, kb: qa[
                    2 * (1 - p) + kb // tiles_a,
                    rows,
                    pl.ds(kb % tiles_a * MXU_TILE, MXU_TILE),
                ],
                lambda ks, cols: wbb[slot, ks, cols],
                tiles_b,
                lambda mx, p: mx,
                epilogue_b(i),
                trailing,
                beside,
                before,
            )
        return nxt

    trailing = bank_pop(epilogue_a(groups - 1, 1), 1)
    window(0, 0, trailing, functools.partial(prepare_b, 1))
    jax.lax.fori_loop(
        1,
        windows,
        lambda i, slot: window(i, slot, bank_pop(epilogue_b(i - 1), 1)),
        jnp.int32(1),
    )

    with jax.named_scope("op_drain"):
        for m, mx in itertools.product(range(chunks), range(2)):
            bank_pop(epilogue_b(windows - 1), 1)(mx, m)
        out_copy(windows - 1, 1).start()
        for i, h in itertools.product((windows - 2, windows - 1), range(2)):
            out_copy(i, h).wait()


# Headroom over the scratch buffers for Mosaic's internal scratch.
VMEM_FIT_MARGIN = 2 * 1024**2


def _vmem_bytes(scratch) -> int:
    """VMEM bytes of the scratch buffers, each padded to whole tiles of
    (8 x 32-bit packing) sublanes by 128 lanes. Entries without a numeric
    dtype (semaphores) are skipped."""
    total = 0
    for buf in scratch:
        if not hasattr(getattr(buf, "dtype", None), "itemsize"):
            continue
        dims = list(buf.shape) if len(buf.shape) > 1 else [1, *buf.shape]
        itemsize = buf.dtype.itemsize
        sublanes = 8 * max(1, 4 // itemsize)
        dims[-1] = -(-dims[-1] // 128) * 128
        dims[-2] = -(-dims[-2] // sublanes) * sublanes
        total += math.prod(dims) * itemsize
    return total


def _call(
    x,
    wa,
    sa,
    wb,
    sb,
    out,
    *,
    tokens: int,
    count: int,
    start: int | None,
    total: int,
    x_base: int,
):
    """``count`` tiles of ``tokens`` rows as grid steps (start None), or one
    tile at a static ``start``, written into ``out`` (fresh when None) of
    ``total`` rows; output row r is input row ``x_base + r``."""
    _, heads, head_dim = x.shape
    reduction, features = wa.shape
    width = features // (heads // HEADS_PER_GROUP)
    k, n = wb.shape
    # The output DMA moves whole bf16 row tiles, so the output has
    # STORE_ROWS-aligned rows; the caller's rows are sliced back out.
    padded = -(-total // STORE_ROWS) * STORE_ROWS
    hbm = pltpu.HBM
    inputs = (x, wa, sa, wb, sb) + (() if out is None else (out,))
    inputs = tuple(pltpu.with_memory_space_constraint(a, hbm) for a in inputs)
    in_specs = (pl.BlockSpec(memory_space=hbm),) * len(inputs)
    f32, bf16, fp8 = jnp.float32, x.dtype, wa.dtype
    if tokens > MAX_TILE:
        assert head_dim % _LANES == 0
        tile = _prefill_tile
        inputs += (jnp.zeros((1,), jnp.int32),)
        in_specs += (pl.BlockSpec(memory_space=pltpu.SMEM),)
        half = -(-tokens // (2 * QUANT_ROWS)) * QUANT_ROWS
        xb_shape = (3, head_dim // _LANES, half, HEADS_PER_GROUP, _LANES)
        scratch = (
            pltpu.VMEM(xb_shape, bf16),
            pltpu.VMEM((2, reduction, width), fp8),
            pltpu.VMEM((4, half, reduction), fp8),
            pltpu.VMEM((half, _LANES), bf16),
            pltpu.VMEM((2, half, _LANES), f32),
            pltpu.VMEM((half, _LANES), f32),
            pltpu.VMEM((2 * half, features), bf16),
            pltpu.VMEM((2 * half, _LANES), bf16),
            pltpu.VMEM((2 * half, _LANES), f32),
            pltpu.VMEM((2 * half, _LANES), f32),
            pltpu.VMEM((2, k, PREFILL_WINDOW), fp8),
            pltpu.VMEM(sa.shape, f32),
            pltpu.VMEM((n,), f32),
            pltpu.VMEM((2, 2 * half, PREFILL_WINDOW), bf16),
            pltpu.SemaphoreType.DMA((3, COPY_PARTS)),
            pltpu.SemaphoreType.DMA((2, COPY_PARTS)),
            pltpu.SemaphoreType.DMA((2, COPY_PARTS)),
            pltpu.SemaphoreType.DMA((2, 2)),
            pltpu.SemaphoreType.DMA((2,)),
        )
    else:
        tile = _tile
        rows = -(-tokens // QUANT_ROWS) * QUANT_ROWS
        group_depth, window_depth = DEPTHS.group, DEPTHS.window
        scratch = (
            pltpu.VMEM((group_depth, rows, HEADS_PER_GROUP, head_dim), bf16),
            pltpu.VMEM((group_depth, reduction, width), fp8),
            pltpu.VMEM((2, rows, reduction), fp8),
            pltpu.VMEM((2, rows, 1), f32),
            pltpu.VMEM((rows, features), bf16),
            pltpu.VMEM((rows, 1), f32),
            pltpu.VMEM((rows, 1), f32),
            pltpu.VMEM((window_depth, k, WINDOW), fp8),
            pltpu.VMEM(sa.shape, f32),
            pltpu.VMEM((n,), f32),
            pltpu.VMEM((2, rows, WINDOW), bf16),
            pltpu.SemaphoreType.DMA((group_depth,)),
            pltpu.SemaphoreType.DMA((group_depth,)),
            pltpu.SemaphoreType.DMA((window_depth,)),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
        )
    vmem_limit = (
        DECODE_VMEM_LIMIT_BYTES
        if count == 1 and tokens <= DECODE_TILE
        else VMEM_LIMIT_BYTES
    )
    if envs.TPU_DEEPSEEK_V41_OPROJ_VMEM_FIT:
        # A 64 MiB limit makes XLA evict every live buffer around the call;
        # reserving only what the kernel allocates keeps them resident.
        vmem_limit = min(VMEM_LIMIT_BYTES, _vmem_bytes(scratch) + VMEM_FIT_MARGIN)
    return pl.pallas_call(
        functools.partial(
            _kernel,
            tile=tile,
            tokens=tokens,
            start=start,
            x_base=x_base,
        ),
        out_shape=jax.ShapeDtypeStruct((padded, n), x.dtype),
        grid=(count,),
        in_specs=in_specs,
        out_specs=pl.BlockSpec(memory_space=hbm),
        scratch_shapes=scratch,
        input_output_aliases={} if out is None else {5: 0},
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=vmem_limit,
        ),
        name="fused_output_projection",
    )(*inputs)


@functools.partial(jax.jit, static_argnames=("row_start", "rows"))
def fused_output_projection(
    x: jax.Array,  # [T, 64, 512] bf16
    wa: jax.Array,  # [4096, 8192] fp8
    sa: jax.Array,  # [8192] f32
    wb: jax.Array,  # [8192, 5120] fp8
    sb: jax.Array,  # [5120] f32
    row_start: int = 0,
    rows: int | None = None,
) -> jax.Array:
    """``wo_b(wo_a(x))`` for any token count, see ``is_supported``.

    ``rows`` projects only x[row_start : row_start + rows] (both static),
    reading them in place, into a [rows, 5120] result: each row's bits are
    the whole projection's, since rows are independent."""
    if not is_supported(x, wa, sa, wb, sb):
        raise ValueError("Fused output projection requires qualified v7 inputs")
    total = x.shape[0] - row_start if rows is None else rows
    if row_start < 0 or total <= 0 or row_start + total > x.shape[0]:
        raise ValueError(f"rows [{row_start}, +{total}) outside {x.shape[0]} tokens")
    groups = x.shape[1] // HEADS_PER_GROUP
    assert len(DEPTHS.b_issue) == DEPTHS.window
    assert all(0 <= at < groups for at in DEPTHS.b_issue)
    assert groups > DEPTHS.group
    # Ordinary JAX primitives cannot consume Pallas memory-space annotations.
    # Reshape before constraining the array at the custom-call boundary. One
    # row per wo_a group: whole (8, 128) tiles, which one DMA block copies; as
    # one row of 8192 they are 64 pieces and take 4.8 us (v7).
    sa = sa.reshape(groups, -1)
    count, tokens, rest = token_tiles(total, PREFILL_TILE)
    # At most two kernels for any token count: the full tiles as grid steps
    # of one, a shorter remainder tile as a second, static call.
    out = None
    if count:
        out = _call(
            x,
            wa,
            sa,
            wb,
            sb,
            None,
            tokens=tokens,
            count=count,
            start=None,
            total=total,
            x_base=row_start,
        )
    if rest:
        start = count * tokens
        out = _call(
            x,
            wa,
            sa,
            wb,
            sb,
            out,
            tokens=rest,
            count=1,
            start=start,
            total=total,
            x_base=row_start,
        )
    assert out is not None
    # A no-op on the serving buckets, which are STORE_ROWS multiples.
    return out[:total] if out.shape[0] != total else out


def token_tiles(total: int, tile: int = MAX_TILE) -> tuple[int, int, int]:
    """(count, tokens, rest): ``count`` full tiles of ``tokens`` rows, a
    QUANT_ROWS multiple of at most ``tile``, then a shorter last tile of
    ``rest`` rows (0 if none). One tile up to ``tile`` is the whole input."""
    if total <= tile:
        return 0, 0, total
    tiles = -(-total // tile)
    tokens = -(-total // tiles // QUANT_ROWS) * QUANT_ROWS
    count = total // tokens
    return count, tokens, total - count * tokens


# Chip-pair split (``fused_output_projection_pair``): the two TensorCores of a
# chip each run half of the wo_a groups and half of wo_b's output columns for
# both cores' rows, so each core streams half of the weights.
# Rows per core: up to PAIR_MAX_ROWS, each core's in a slot of the next
# STORE_ROWS multiple. At 16, both cores' rows fill the QUANT_ROWS accumulator
# tile a single core's rows pad to; at 128 both fill one MXU tile (v7: 23.1 us
# against the single-core kernel's 29.3).
PAIR_MAX_ROWS = 128
# wo_b output columns per weight window; a core's 2560 columns are 5 of them.
PAIR_WINDOW = 512
# Without a multi-group head, the wo_a step (the group's index in this core's
# half) at which each wo_b window starts; the last index means just before the
# final group's matmul. With one, every window starts once the x exchange is
# queued (_pair_body).
PAIR_B_ISSUE = (1, 1, 2, 2, 3)
# Each wo_b window streams as this many row (K) chunks, and its matmul waits
# for each chunk just before pushing that chunk's K tiles, so the last
# window's matmul runs behind its own copy instead of after it.
PAIR_WINDOW_CHUNKS = 4
# Barrier semaphore id; distinct from the MoE kernels' (0-2).
PAIR_COLLECTIVE_ID = 3
# wo_a groups of a core's half the call reads from ``wa_head``, a VMEM input
# XLA copies in ahead of the call (during csa2, which leaves HBM idle), so
# the call streams that much less.
PAIR_HEAD_GROUPS = 2
# Rows per core up to which a call reads ``wa_head``. Past it the wo_b stream
# that a head starts early costs more than the head saves (v7, with and without
# the head: 11.8 and 13.8 us at 16 rows, 15.1 and 16.0 at 64, 22.4 and 19.3 at
# 96, 26.2 and 23.1 at 128).
PAIR_HEAD_MAX_ROWS = 64


def pair_head_columns(half: int, features: int = 8192, groups: int = 8):
    """(first, last) wo_a columns of ``fused_output_projection_pair``'s
    ``wa_head`` for the core of ``half``: its first PAIR_HEAD_GROUPS groups."""
    width = features // groups
    first = half * (groups // 2) * width
    return first, first + PAIR_HEAD_GROUPS * width


def is_pair_supported(
    x: jax.Array, wa: jax.Array, sa: jax.Array, wb: jax.Array, sb: jax.Array
) -> bool:
    """Whether ``fused_output_projection_pair`` takes these per-core inputs."""
    return x.shape[0] <= PAIR_MAX_ROWS and is_supported(x, wa, sa, wb, sb)


def _pair_kernel(rank, x, *refs, staged, pairs):
    # ``rank``: SMEM [1] i32, this core's mesh index (one word: passed by
    # value, while a table operand is copied into SMEM before the body).
    # ``staged``: the first wo_a groups come in as a VMEM operand after x.
    wa_head, refs = (refs[0], refs[1:]) if staged else (None, refs)
    _pair_body(chip_mate(rank[0], pairs), x, wa_head, *refs)


def _pair_body(
    ids,  # (the chip-mate's mesh index, this core's half (0, 1))
    x,  # HBM [T, 64, 512] bf16, this core's rows
    wa_head,  # VMEM [4096, H * width] fp8: this half's first H wo_a groups, or None
    wa,  # HBM [4096, 8192] fp8
    sa,  # HBM [1, 8192] f32
    wb,  # HBM [8192, 5120] fp8
    sb,  # HBM [5120] f32
    out,  # VMEM [S, 5120] bf16: this core's rows in a slot of S >= T rows
    # VMEM scratch. Rows are both cores' slots (2S, QUANT_ROWS tiles), half
    # h's at rows h * S, in the same place on both cores; rows past T stay
    # zero.
    xb,  # [G, 2S, 8, 512] bf16: this half's G wo_a groups
    wab,  # [D, 4096, 1024] fp8: the streamed wo_a groups in flight
    qa,  # [2, 2S, 4096] fp8
    ia,  # [2, 2S, 1] f32
    y,  # [2S, 8192] bf16: this half's columns computed here, the rest received
    ya,  # [2S, 1] f32
    qb,  # [2S, 8192] fp8
    xs,  # [2S, 1] f32
    wbb,  # [W, 8192, PAIR_WINDOW] fp8: this half's wo_b columns
    sav,  # [1, 8192] f32
    sbv,  # [5120] f32
    ob,  # [W, 2S, PAIR_WINDOW] bf16
    xsem,  # DMA [G]
    wsem,  # DMA [D]
    bsem,  # DMA [W, PAIR_WINDOW_CHUNKS]
    osem,  # DMA
    ssem,  # DMA [2]
    xrecv,  # DMA [G]: the mate's rows of group g
    yrecv,  # DMA: the mate's wo_a columns
    orecv,  # DMA: the mate's wo_b columns of this core's rows
    send,  # DMA: every copy to the mate
):
    tokens = x.shape[0]
    rows_p = y.shape[0]
    span = rows_p // 2  # rows per core slot
    chunks = rows_p // QUANT_ROWS
    groups, group_depth = xb.shape[0], wab.shape[0]
    width = wab.shape[2]
    windows, window = wbb.shape[0], wbb.shape[2]
    mate, half = ids[0], ids[1]
    mine = pl.multiple_of(half * span, STORE_ROWS)
    theirs = pl.multiple_of(span - mine, STORE_ROWS)
    first = half * groups  # this half's first wo_a group
    mate_first = groups - first
    col0 = half * (windows * window)  # this half's first wo_b column
    peer = dict(device_id=(mate,), device_id_type=pl.DeviceIdType.MESH)
    head_groups = 0 if wa_head is None else wa_head.shape[1] // width

    def heads(g):
        return pl.ds(g * HEADS_PER_GROUP, HEADS_PER_GROUP)

    def x_copy(j):
        return pltpu.make_async_copy(
            x.at[:, heads(first + j)], xb.at[j, pl.ds(mine, tokens)], xsem.at[j]
        )

    def x_send(j):
        # This core's rows of the mate's group j. Its wait_recv retires the
        # mate's rows of this core's group j (same size, same semaphore).
        return pltpu.make_async_remote_copy(
            x.at[:, heads(mate_first + j)],
            xb.at[j, pl.ds(mine, tokens)],
            send,
            xrecv.at[j],
            **peer,
        )

    def wa_copy(j, slot):
        return pltpu.make_async_copy(
            wa.at[:, _aligned((first + j) * width, width)], wab.at[slot], wsem.at[slot]
        )

    chunk_rows = wbb.shape[1] // PAIR_WINDOW_CHUNKS

    def wb_chunk(i, c):
        rows = _aligned(c * chunk_rows, chunk_rows)
        return pltpu.make_async_copy(
            wb.at[rows, _aligned(col0 + i * window, window)],
            wbb.at[i, rows],
            bsem.at[i, c],
        )

    def y_send(j):
        cols = y.at[:, _aligned((first + j) * width, width)]
        return pltpu.make_async_remote_copy(cols, cols, send, yrecv, **peer)

    def out_cols(i):
        return out.at[:, _aligned(col0 + i * window, window)]

    def out_copy(i):
        return pltpu.make_async_copy(ob.at[i, pl.ds(mine, span)], out_cols(i), osem)

    def out_send(i):
        return pltpu.make_async_remote_copy(
            ob.at[i, pl.ds(theirs, span)], out_cols(i), send, orecv, **peer
        )

    sa_copy = pltpu.make_async_copy(sa, sav, ssem.at[0])
    sb_copy = pltpu.make_async_copy(sb, sbv, ssem.at[1])

    def quantize_a(j, slot, rows=None):
        # _tile's quantize_a.
        rows = pl.ds(0, rows_p) if rows is None else rows
        v = xb[j, rows].reshape(rows.size, -1)
        amax = jnp.max(jnp.abs(v), axis=1, keepdims=True)
        inv = (FP8_E4M3_MAX / jnp.maximum(amax, jnp.bfloat16(1e-30))).astype(
            jnp.bfloat16
        )
        qa[slot, rows] = (v * inv).astype(qa.dtype)
        ia[slot, rows] = inv.astype(jnp.float32)

    accs = _accumulators(chunks)

    def project_a(j, wslot, slot, quant=None):
        # _tile's project_a on global group first + j.
        def epilogue(p, mx, m, r):
            rows = pl.ds(m * QUANT_ROWS, QUANT_ROWS)
            cols = _aligned((first + j) * width + (2 * mx + p) * MXU_TILE, MXU_TILE)
            v = ((r * (1.0 / ia[slot, rows])) * sav[:, cols]).astype(y.dtype)
            y[rows, cols] = v
            ya[rows] = jnp.maximum(
                ya[rows],
                jnp.max(jnp.abs(v.astype(jnp.float32)), axis=1, keepdims=True),
            )

        _mxu_matmul(
            accs,
            lambda r, k: qa[slot, r, k],
            (lambda k, c: wa_head[k, pl.ds(j * width + c.start, c.size)])
            if j < head_groups
            else (lambda k, c: wab[wslot, k, c]),
            wab.shape[1] // MXU_TILE,
            epilogue,
            quant,
        )

    def wait_rows(j):
        x_copy(j).wait()
        x_send(j).wait_recv()

    # Every wo_b window has its own buffer. Behind a multi-group head only two
    # wo_a groups stream, so the whole wo_b stream queues once the x exchange
    # is (-1): at PAIR_B_ISSUE HBM would idle between them (v7 T16, 2 head
    # groups: 13.25 -> 12.25 us/call; behind 1 head group the early stream
    # is slower, 13.26 -> 13.50).
    b_issue = (-1,) * windows if head_groups > 1 else PAIR_B_ISSUE

    def issue_b(j):
        for i, at in enumerate(b_issue):
            if at == j:
                for c in range(PAIR_WINDOW_CHUNKS):
                    wb_chunk(i, c).start(priority=WEIGHT_PRIORITY)

    with jax.named_scope("op_start"):
        # Both cores must be inside this call before either writes to the
        # other's scratch or output; signal first, wait once the local
        # copies are queued.
        barrier = pltpu.get_barrier_semaphore()
        pl.semaphore_signal(barrier, 1, **peer)
        sa_copy.start()
        x_copy(0).start()
        if wa_head is None:
            wa_copy(0, 0).start()
        for j in range(1, groups):
            x_copy(j).start()
        sb_copy.start()
        # The first group_depth streamed groups start at entry; staged groups
        # take no ring slot.
        for j in range(max(head_groups, 1), group_depth + head_groups):
            wa_copy(j, j % group_depth).start(priority=WEIGHT_PRIORITY)
        ya[...] = jnp.zeros(ya.shape, ya.dtype)
        if span > tokens:
            for h in range(2):
                pad = pl.ds(h * span + tokens, span - tokens)
                xb[:, pad] = jnp.zeros((groups, span - tokens) + xb.shape[2:], xb.dtype)
        pl.semaphore_wait(barrier, 1)
        for j in range(groups):
            x_send(j).start()
        issue_b(-1)
        wait_rows(0)
        quantize_a(0, 0)
        sa_copy.wait()

    with jax.named_scope("op_a_first"):
        if wa_head is None:
            wa_copy(0, 0).wait()
        project_a(0, 0, 0)
        y_send(0).start()
        wait_rows(1)
        quantize_a(1, 1)
    if group_depth < groups and wa_head is None:
        wa_copy(group_depth, 0).start(priority=WEIGHT_PRIORITY)
    issue_b(0)

    # Step j quantizes group j + 1 between the K-tile pairs of group j's
    # matmul, as _tile's steps do.
    for j in range(1, groups - 1):
        slot, cur = j % 2, j % group_depth
        with jax.named_scope("op_a_group"):
            wait_rows(j + 1)
            if j >= head_groups:
                wa_copy(j, cur).wait()
            project_a(
                j,
                cur,
                slot,
                lambda c, j=j, slot=slot: quantize_a(
                    j + 1, 1 - slot, _aligned(c * QUANT_ROWS, QUANT_ROWS)
                ),
            )
            y_send(j).start()
        if j >= head_groups and j + group_depth < groups:
            wa_copy(j + group_depth, cur).start(priority=WEIGHT_PRIORITY)
        issue_b(j)

    with jax.named_scope("op_a_last"):
        last = groups - 1
        issue_b(last)
        wa_copy(last, last % group_depth).wait()
        project_a(last, last % group_depth, last % 2)
        y_send(last).start()

    block_pairs = window // (2 * MXU_TILE)
    chunk_tiles = chunk_rows // MXU_TILE

    def project_b(i):
        def epilogue(p, mx, m, z):
            r = pl.ds(m * QUANT_ROWS, QUANT_ROWS)
            block = (block_pairs * mx + p) * MXU_TILE
            scale = sbv[_aligned(col0 + i * window + block, MXU_TILE)][None, :]
            ob[i, r, pl.ds(block, MXU_TILE)] = ((z * xs[r]) * scale).astype(out.dtype)

        def rhs_ready(p, kb):
            # _mxu_matmul pushes all of block pair 0's K tiles, in order,
            # before any later pair's: the first push of a chunk waits for it.
            if p == 0 and kb % chunk_tiles == 0:
                wb_chunk(i, kb // chunk_tiles).wait()

        _mxu_matmul(
            tuple(a[:block_pairs] for a in accs),
            lambda r, k: qb[r, k],
            lambda k, c: wbb[i, k, c],
            qb.shape[1] // MXU_TILE,
            epilogue,
            rhs_ready=rhs_ready,
        )

    with jax.named_scope("op_b_quant"):
        for j in range(groups):
            y_send(j).wait_recv()
        # The row amax over the mate's columns joins this half's: exact, as
        # max is order independent.
        for r in range(0, rows_p, QUANT_ROWS):
            rows = pl.ds(r, QUANT_ROWS)
            for j in range(groups):
                a = y[rows, _aligned((mate_first + j) * width, width)]
                ya[rows] = jnp.maximum(
                    ya[rows],
                    jnp.max(jnp.abs(a.astype(jnp.float32)), axis=1, keepdims=True),
                )
        # _tile's op_b_quant.
        s = ya[...] * jnp.float32(1.0 / 448.0)
        xs[...] = jnp.where(s == 0, 1.0, s)
        sb_copy.wait()
        for r in range(0, rows_p, QUANT_ROWS):
            rows = pl.ds(r, QUANT_ROWS)
            scale = xs[rows]
            for c in range(0, y.shape[1], width):
                cols = pl.ds(c, width)
                a = y[rows, cols].astype(jnp.float32)
                qb[rows, cols] = jnp.clip(a / scale, -448.0, 448.0).astype(qb.dtype)

    for i in range(windows):
        with jax.named_scope("op_b_window"):
            project_b(i)
        out_copy(i).start()
        out_send(i).start()

    with jax.named_scope("op_drain"):
        for i in range(windows):
            out_copy(i).wait()
            out_send(i).wait_recv()
        for j in range(groups):
            x_send(j).wait_send()
            y_send(j).wait_send()
        for i in range(windows):
            out_send(i).wait_send()


@functools.partial(jax.jit, static_argnames=("pairs",))
def fused_output_projection_pair(
    x: jax.Array,  # [T, 64, 512] bf16, this core's rows (is_pair_supported)
    wa: jax.Array,  # [4096, 8192] fp8
    sa: jax.Array,  # [8192] f32
    wb: jax.Array,  # [8192, 5120] fp8
    sb: jax.Array,  # [5120] f32
    rank: jax.Array,  # this core's mesh index (one i32)
    wa_head: jax.Array | None = None,  # [4096, H * 1024] fp8 (pair_head_columns)
    *,
    pairs: tuple[tuple[int, int], ...],
) -> jax.Array:
    """``fused_output_projection(x, ...)``, bit for bit, with the work split
    between this core and its chip-mate, which runs the same call on its own
    rows: each takes half of the wo_a groups and half of wo_b's columns for
    both cores' rows. Call inside ``shard_map`` over the mesh axis ``rank``
    indexes; ``pairs[r]`` is (mesh index r's chip-mate, r's half), and the two
    cores of a pair hold the same weights. ``wa_head``, if
    given, is this core's half's first wo_a groups, read from VMEM (XLA copies
    it in ahead of the call) instead of streamed."""
    if not is_pair_supported(x, wa, sa, wb, sb):
        raise ValueError("Paired output projection requires qualified v7 inputs")
    tokens, heads, head_dim = x.shape
    if tokens > PAIR_HEAD_MAX_ROWS:
        wa_head = None
    reduction, features = wa.shape
    k, n = wb.shape
    groups = heads // HEADS_PER_GROUP // 2
    width = features // (2 * groups)
    windows = n // 2 // PAIR_WINDOW
    slot = -(-tokens // STORE_ROWS) * STORE_ROWS
    rows = 2 * slot
    assert rows % QUANT_ROWS == 0
    assert n == 2 * windows * PAIR_WINDOW and PAIR_WINDOW % (2 * MXU_TILE) == 0
    assert len(PAIR_B_ISSUE) == windows and max(PAIR_B_ISSUE) < groups
    assert k % (PAIR_WINDOW_CHUNKS * MXU_TILE) == 0
    assert groups > 1
    hbm = pltpu.HBM
    inputs = (x, wa, sa.reshape(1, features), wb, sb)
    inputs = tuple(pltpu.with_memory_space_constraint(a, hbm) for a in inputs)
    f32, fp8, dma = jnp.float32, wa.dtype, pltpu.SemaphoreType.DMA
    staged = wa_head is not None
    head_groups = wa_head.shape[1] // width if staged else 0
    assert not staged or (
        wa_head.shape == (reduction, head_groups * width)
        and 0 < head_groups < groups
        and wa_head.dtype == wa.dtype
    ), "wa_head must be pair_head_columns of this half"
    # Only the streamed groups take ring slots.
    group_depth = min(DEPTHS.group, groups - head_groups)
    head_args = (wa_head,) if staged else ()
    scratch = (
        pltpu.VMEM((groups, rows, HEADS_PER_GROUP, head_dim), x.dtype),
        pltpu.VMEM((group_depth, reduction, width), fp8),
        pltpu.VMEM((2, rows, reduction), fp8),
        pltpu.VMEM((2, rows, 1), f32),
        pltpu.VMEM((rows, features), x.dtype),
        pltpu.VMEM((rows, 1), f32),
        pltpu.VMEM((rows, k), fp8),
        pltpu.VMEM((rows, 1), f32),
        pltpu.VMEM((windows, k, PAIR_WINDOW), fp8),
        pltpu.VMEM((1, features), f32),
        pltpu.VMEM((n,), f32),
        pltpu.VMEM((windows, rows, PAIR_WINDOW), x.dtype),
        dma((groups,)),
        dma((group_depth,)),
        dma((windows, PAIR_WINDOW_CHUNKS)),
        dma,
        dma((2,)),
        dma((groups,)),
        dma,
        dma,
        dma,
    )
    return pl.pallas_call(
        functools.partial(_pair_kernel, staged=staged, pairs=pairs),
        # The output stays in VMEM, where the next mHC seam reads it in place;
        # left to XLA, it goes to HBM and is copied back in first.
        out_shape=pltpu.VMEM((slot, n), x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[pl.BlockSpec(memory_space=hbm)]
            + [pl.BlockSpec(memory_space=pltpu.VMEM)] * len(head_args)
            + [pl.BlockSpec(memory_space=hbm)] * (len(inputs) - 1),
            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
            scratch_shapes=scratch,
            grid=(),
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=PAIR_COLLECTIVE_ID,
            # Every semaphore wait is matched; Mosaic's exit checks of the
            # ~34 semaphores cost 0.3 us a call (v7 T16).
            disable_semaphore_checks=True,
            # What the call leaves is where XLA stages the head and keeps the
            # layer's live values across it (128 rows: 45 MiB of scratch).
            vmem_limit_bytes=_vmem_bytes(scratch) + VMEM_FIT_MARGIN,
        ),
        name="fused_output_projection_pair",
    )(jnp.asarray(rank, jnp.int32).reshape(1), inputs[0], *head_args, *inputs[1:])[
        :tokens
    ]
