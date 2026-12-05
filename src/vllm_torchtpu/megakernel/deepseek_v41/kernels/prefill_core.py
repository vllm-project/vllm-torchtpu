# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CSA2 attention of the prefill encoder on one rank's own rows (all 64 heads
in layout ``own``; any multiple of 8 heads, e.g. a TP8 head shard).

The rows are the rank's stripe of the window: tiles of ``bq`` (the stock prefill's:
the stock tile of its 64-head call, also on a TP8 shard since a head's result
does not depend on the other heads; 8 above 384 tokens) consecutive rows of one
piece (pieces start at 16-row window offsets, so a piece's tiles are the
stock kernel's tiles of that request). The compute is the stock CSA2
kernel's (``kernels/deepseek_v41/csa2/csa2.py``, its prefill form at the
same ``bq``), op for op: the window QK of the tile's rows on
one pushed window, the record QK of each row on its FP8 records, one softmax
over [512 records | 256 window slots] with the sink, record PV on the FP8
records and the window PV of the tile's rows into the same MRB accumulators,
the PV of tile ``k`` drained while tile ``k + 1`` computes, inverse RoPE. So
every output row is bit for bit the stock kernel's on the same inputs.

What differs is where the operands come from:

* ``q`` [rows, 64, 512] BF16 and the gathered records (CSA2 words [rows,
  512, 128] int32 and FP32 scales [rows, 1, 512], one row per own row, the
  record gather's output) are read from HBM per tile;
* the window: the stock kernel reads the SWA pool after this chunk's rows
  were published; here the keys of the window are rows of ``kvw`` [n, 512]
  FP32 (BF16 values), a per-rank linear buffer of positions laid out by the
  caller (:func:`tile_info`): each piece segment of the stripe holds its own
  rows and the visible rows before them (the previous rank's rows of the
  piece, the pool's rows of earlier chunks), so that the row of every
  64-aligned position is a multiple of 8. Each tile DMAs the 256 rows of its
  window (anchor ``max(0, p0 - 127) // 64 * 64``, as stock) and zeroes the
  rows outside ``[left, right)`` as the stock word mask does.

Per tile the scalars come from ``tiles`` [n_tiles * 9] int32 (SMEM):
``(row of the anchor in kvw, anchor position, left, right, position of the
read row, read row, first, last, whole)``: the tile reads ``bq`` rows from
the read row, its rows ``[first, last)`` are its own (written out), a row
past ``right`` gives zeros, an inactive tile has ``right == left``;
``whole`` 1: the ``bq`` rows go out in one copy (no other tile writes them).

Row tiles are the stock kernel's: ``bq`` rows from each piece's first row
(:func:`stock_bq` gives the stock's ``bq`` for a call). When ``bq`` divides
16 they are the fixed tiles ``k * bq`` of the rows (pieces start at 16-row
offsets); otherwise (``bq`` 6) a piece's tiles start anywhere and may cross
a stripe edge, so a rank's tile is a stock tile cut to its stripe, with the
stock tile's window anchor (the anchor changes a row's bits), read from a
row clamped into the stripe, and written row by row.
"""

from __future__ import annotations

import dataclasses
import math
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from . import prefill_build
from .attn_core import inverse_coefficients

BF16, F32, FP8 = jnp.bfloat16, jnp.float32, jnp.float8_e4m3fn
HEADS = 64
HEAD_DIM = 512
TOPK = 512
SPAN = 256
WINDOW = 128
SWA_PAGE = 64
BQ = 8
LANES = 128
LOG2_E = math.log2(math.e)
VMEM_LIMIT = 62 << 20
TILE_FIELDS = 9
MAX_SEGMENTS = 16  # piece segments of a stripe (the window's pieces)
IN_BANKS = 4  # input tiles in flight: tile k computes while k + 1 .. k + 3 load


@dataclasses.dataclass(frozen=True)
class CoreSpec:
    """``rows`` own rows (a multiple of 8); ``has_main``: compressed layers
    (SWA-only layers 0 and 1 read no records)."""

    rows: int
    has_main: bool = True
    heads: int = HEADS
    scale: float = HEAD_DIM**-0.5
    bq: int = BQ  # rows per tile

    def __post_init__(self):
        if self.fixed_tiles and self.rows % self.bq:
            raise ValueError("rows must be whole row tiles")
        if self.bq * -(-self.heads // 16) * 4 > 128:
            raise ValueError("the tile's accumulators exceed the stock bound")
        if self.rows < self.bq:
            raise ValueError("fewer rows than a tile")

    @property
    def fixed_tiles(self) -> bool:
        """Tiles ``k * bq`` (``bq`` divides the 16-row piece alignment)."""
        return 16 % self.bq == 0

    @property
    def tiles(self) -> int:
        return tile_count(self.rows, self.bq)

    def scratch(self) -> dict:
        h, bq = self.heads, self.bq
        refs = {
            "q_buf": pltpu.VMEM((IN_BANKS, bq, h, HEAD_DIM), BF16),
            "win": pltpu.VMEM((IN_BANKS, SPAN, HEAD_DIM), F32),
            "swa_work": pltpu.VMEM((2, SPAN, HEAD_DIM), BF16),
            "swa_scores": pltpu.VMEM((bq, h, SPAN), F32),
            "swa_p": pltpu.VMEM((bq, h, SPAN), BF16),
            "pv_raw": pltpu.VMEM((bq, h, HEAD_DIM), F32),
            "outputs": pltpu.VMEM((2, bq, h, HEAD_DIM), BF16),
            "inverses": pltpu.VMEM((2, bq, h, 1), F32),
            # The inverse RoPE lanes of every row, built once per call.
            "rope_in": pltpu.VMEM((self.rows, 64), F32),
            "rope_cos": pltpu.VMEM((self.rows, LANES), F32),
            "rope_sin": pltpu.VMEM((self.rows, LANES), F32),
            "in_sem": pltpu.SemaphoreType.DMA((IN_BANKS, 5)),
            "out_sem": pltpu.SemaphoreType.DMA((2,)),
        }
        if self.has_main:
            refs |= {
                "kv_buf": pltpu.VMEM((IN_BANKS, bq, TOPK, LANES), jnp.int32),
                "scales_buf": pltpu.VMEM((IN_BANKS, bq, 1, TOPK), F32),
                "decoded": pltpu.VMEM((bq, TOPK, HEAD_DIM), FP8),
                "main_p": pltpu.VMEM((bq, h, TOPK), BF16),
            }
        return refs

    def vmem_bytes(self) -> int:
        total = 0
        for name, ref in self.scratch().items():
            if name.endswith("_sem"):
                continue
            total += math.prod(ref.shape) * jnp.dtype(ref.dtype).itemsize
        return total


class PrefillCore:
    """The attention of ``spec`` over its scratch ``refs``; ``tiles`` the
    per-tile scalars (SMEM), ``counts`` [rows] (SMEM) the valid selections
    per row."""

    def __init__(self, spec: CoreSpec, refs: dict, tiles, counts=None):
        self.spec, self.refs, self.tiles, self.counts = spec, refs, tiles, counts

    def _field(self, tile, k):
        return self.tiles[tile * TILE_FIELDS + k]

    def __call__(self, q_hbm, words_hbm, scales_hbm, kvw_hbm, rope_rows, sink, out_hbm):
        """``out_hbm`` [rows, 64, 512] BF16 = attention of ``q_hbm``.
        ``rope_rows`` [rows, 64] FP32 (HBM) the layer's RoPE rows at the row
        positions; ``sink`` [64, 1] FP32 (VMEM); records as the module doc
        (None on SWA-only layers)."""
        spec, refs = self.spec, self.refs
        has_main = spec.has_main
        count = spec.tiles
        bq = spec.bq
        heads = spec.heads
        mxu_heads = -(-heads // 16) * 16  # LHS rows padded to whole BF16 tiles
        log2_e = LOG2_E
        scale = spec.scale
        accumulators = tuple(
            tuple(
                jax.empty_ref(
                    jax.ShapeDtypeStruct((mxu_heads, 256), F32),
                    memory_space=pltpu.ACC(mxu),
                )
                for _ in range(2 * bq)
            )
            for mxu in range(2)
        )

        fixed = spec.fixed_tiles

        def read_row(tile):
            return tile * bq if fixed else self._field(tile, 5)

        def rows(tile):
            if fixed:
                return pl.ds(pl.multiple_of(tile * bq, bq), bq)
            return pl.ds(self._field(tile, 5), bq)

        def pad(lhs):
            if mxu_heads == heads:
                return lhs
            return jnp.pad(lhs, ((0, mxu_heads - heads), (0, 0)))

        def input_copies(tile, bank):
            sem = refs["in_sem"]
            window_rows = pl.ds(pl.multiple_of(self._field(tile, 0), 8), SPAN)
            window_dst = refs["win"].at[bank]
            copies = [
                pltpu.make_async_copy(
                    q_hbm.at[rows(tile)], refs["q_buf"].at[bank], sem.at[bank, 0]
                ),
                pltpu.make_async_copy(
                    kvw_hbm.at[window_rows], window_dst, sem.at[bank, 1]
                ),
            ]
            if has_main:
                copies += [
                    pltpu.make_async_copy(
                        words_hbm.at[rows(tile)],
                        refs["kv_buf"].at[bank],
                        sem.at[bank, 3],
                    ),
                    pltpu.make_async_copy(
                        scales_hbm.at[rows(tile)],
                        refs["scales_buf"].at[bank],
                        sem.at[bank, 4],
                    ),
                ]
            return copies

        def start(tile, bank):
            for copy in input_copies(tile, bank):
                copy.start()

        def wait(tile, bank, window=None):
            """Wait for the tile's inputs: all, only its window (``window``
            True) or all but its window (False)."""
            for k, copy in enumerate(input_copies(tile, bank)):
                if window is None or (k == 1) == window:
                    copy.wait()

        def output_copy(tile, bank):
            return pltpu.make_async_copy(
                refs["outputs"].at[bank],
                out_hbm.at[rows(tile)],
                refs["out_sem"].at[bank],
            )

        def row_copy(tile, bank, i):
            return pltpu.make_async_copy(
                refs["outputs"].at[bank, pl.ds(i, 1)],
                out_hbm.at[pl.ds(read_row(tile) + i, 1)],
                refs["out_sem"].at[bank],
            )

        def out_rows(tile, fn):
            """``fn(i)`` for the tile's own rows ``[first, last)``."""
            first, last = self._field(tile, 6), self._field(tile, 7)
            for i in range(bq):
                pl.when((i >= first) & (i < last))(lambda i=i: fn(i))

        def out_each(tile, bank, method: str):
            """Start or wait the tile's output: one copy (fixed tiles, or a
            ``whole`` tile), else one per own row."""
            if fixed:
                getattr(output_copy(tile, bank), method)()
                return
            whole = self._field(tile, 8) != 0
            pl.when(whole)(getattr(output_copy(tile, bank), method))

            @pl.when(~whole)
            def _():
                out_rows(tile, lambda i: getattr(row_copy(tile, bank, i), method)())

        def out_start(tile, bank):
            out_each(tile, bank, "start")

        def out_wait(tile, bank):
            out_each(tile, bank, "wait")

        def bounds(tile):
            return self._field(tile, 1), self._field(tile, 2), self._field(tile, 3)

        def first_position(tile):
            return self._field(tile, 4)

        def prepare(tile, bank, sb):
            """The tile's window (input bank ``sb``) into work bank ``bank``:
            rows outside [left, right) zeroed (the stock word mask), BF16."""
            anchor, left, right = bounds(tile)
            position = anchor + lax.broadcasted_iota(jnp.int32, (SPAN, 1), 0)
            valid = (position >= left) & (position < right)
            refs["swa_work"][bank] = jnp.where(valid, refs["win"][sb], 0.0).astype(BF16)

        def finish(tile, bank):
            """Drain the tile's PV, inverse RoPE, padded rows zero."""
            target = refs["outputs"].at[bank]
            _, left, right = bounds(tile)
            for i in range(bq):
                refs["pv_raw"][i] = jnp.concatenate(
                    [
                        pltpu.matmul_pop(accumulators[mxu][bq + i])[:heads]
                        for mxu in range(2)
                    ],
                    axis=1,
                )
            if fixed:
                cos = refs["rope_cos"][rows(tile)]
                sin = refs["rope_sin"][rows(tile)]
            else:
                r0 = read_row(tile)
                cos = jnp.concatenate(
                    [refs["rope_cos"][pl.ds(r0 + i, 1)] for i in range(bq)]
                )
                sin = jnp.concatenate(
                    [refs["rope_sin"][pl.ds(r0 + i, 1)] for i in range(bq)]
                )
            for i in range(bq):
                output = refs["pv_raw"][i]
                if has_main:
                    output = output * refs["inverses"][bank, i]
                tail = output[:, 384:]
                partner = jnp.take_along_axis(
                    tail,
                    jnp.broadcast_to((jnp.arange(128) ^ 1)[None, :], tail.shape),
                    axis=1,
                    mode="promise_in_bounds",
                )
                rotated = tail * cos[i : i + 1] + partner * sin[i : i + 1]
                valid = (right > left) & (first_position(tile) + i < right)
                target[i, :, :384] = jnp.where(valid, output[:, :384], 0).astype(BF16)
                target[i, :, 384:] = jnp.where(valid, rotated, 0).astype(BF16)

        def compute(tile, bank, sb, *, first_tile, has_next):
            """Finish the preceding tile while leaving this tile's PV live
            (the stock ``compute``); ``sb`` the tile's input bank."""
            q_ref = refs["q_buf"].at[sb]
            main_cache_ref = refs["kv_buf"].at[sb] if has_main else None
            main_scale_ref = refs["scales_buf"].at[sb] if has_main else None
            main_kv_ref = cast(jax.Ref, refs["decoded"] if has_main else None)
            swa_ref = refs["swa_work"].at[bank]
            anchor, left, right = bounds(tile)
            key_positions = anchor + jnp.arange(256)
            position_start = first_position(tile)
            t0 = read_row(tile)

            def prepare_next():
                nxt = (sb + 1) % IN_BANKS
                if has_next is True:
                    prepare(tile + 1, 1 - bank, nxt)
                else:
                    pl.when(has_next)(lambda: prepare(tile + 1, 1 - bank, nxt))

            def preload_next(mxu):
                def push():
                    pltpu.matmul_push_rhs(
                        (refs["swa_work"][1 - bank])[:, pl.ds(mxu * 256, 256)],
                        1,
                        mxu,
                        transpose=True,
                    )

                if has_next is True:
                    push()
                else:
                    pl.when(has_next)(push)

            def swa_qk_compute(first, size):
                for mxu in range(2):
                    ks = pl.ds(mxu * 256, 256)
                    if first_tile:
                        pltpu.matmul_push_rhs(swa_ref[:, ks], 0, mxu, transpose=True)
                    for r in range(size):
                        lhs = pad(q_ref[first + r, :, ks])
                        pltpu.matmul_acc_lhs(
                            accumulators[mxu][r],
                            lhs,
                            load_staged_rhs=(0 if first_tile else 1)
                            if r == 0
                            else None,
                        )

            def swa_qk_pop(first, size):
                for r in range(size):
                    halves = [
                        pltpu.matmul_pop(accumulators[mxu][r])[:heads]
                        for mxu in range(2)
                    ]
                    position = position_start + first + r
                    start_ = jnp.maximum(left, position - 127)
                    end = jnp.minimum(right, position + 1)
                    valid = (key_positions >= start_) & (key_positions < end)
                    refs["swa_scores"][first + r] = jnp.where(
                        valid[None, :],
                        (halves[0] + halves[1]) * (scale * log2_e),
                        -jnp.inf,
                    )

            def main_unpack(indices):
                unpack_rows = 64
                for i in indices:
                    for row in range(0, 512, unpack_rows):
                        rows_ = pl.ds(row, unpack_rows)
                        words = cast(jax.Ref, main_cache_ref)[i, rows_, :]
                        for subrow in range(0, unpack_rows, 32):
                            subwords = words[pl.ds(subrow, 32)]
                            halves = (
                                subwords.astype(jnp.uint16),
                                lax.shift_right_logical(subwords, 16).astype(
                                    jnp.uint16
                                ),
                            )
                            for group in range(4):
                                half = halves[group // 2]
                                if group % 2:
                                    pairs = pltpu.bitcast(half, jnp.uint32)
                                    pairs = lax.shift_right_logical(
                                        pairs, jnp.uint32(8)
                                    )
                                    half = pltpu.bitcast(pairs, jnp.uint16)
                                bits = half.astype(jnp.uint8)
                                values = lax.bitcast_convert_type(bits, FP8)
                                subrows = pl.ds(row + subrow, 32)
                                main_kv_ref[i, subrows, pl.ds(group * 128, 128)] = (
                                    values
                                )

            def main_qk_compute(indices):
                tiles = [
                    (r, i, block) for r, i in enumerate(indices) for block in range(2)
                ]

                def push(tile_index):
                    r, i, block = tiles[tile_index]
                    ks = pl.ds(block * 256, 256)
                    for mxu in range(2):
                        ns = pl.ds(mxu * 256, 256)
                        pltpu.matmul_push_rhs(
                            main_kv_ref[i, ns, ks], tile_index % 2, mxu, transpose=True
                        )

                push(0)
                for tile_index, (r, i, block) in enumerate(tiles):
                    if tile_index + 1 < len(tiles):
                        push(tile_index + 1)
                    ks = pl.ds(block * 256, 256)
                    for mxu in range(2):
                        lhs = pad(q_ref[i, :, ks])
                        pltpu.matmul_acc_lhs(
                            accumulators[mxu][r], lhs, load_staged_rhs=tile_index % 2
                        )

            def softmax(indices, qk_values):
                for r, i in enumerate(indices):
                    kv_scales = cast(jax.Ref, main_scale_ref)[i]
                    factor = kv_scales * (scale * log2_e)
                    main_count = cast(jax.Ref, self.counts)[
                        jnp.minimum(t0 + i, spec.rows - 1)
                    ]
                    main_logits = jnp.where(
                        jnp.arange(512)[None, :] < main_count,
                        qk_values[r] * factor,
                        -jnp.inf,
                    )
                    sink_ = sink[...] * log2_e
                    swa_logits = refs["swa_scores"][i]
                    logits = jnp.concatenate((main_logits, swa_logits), axis=1)
                    maximum = jnp.maximum(sink_, jnp.max(logits, axis=1, keepdims=True))
                    exponentials = jnp.exp2(logits - maximum)
                    sink_exponential = jnp.exp2(sink_ - maximum)
                    denominator = sink_exponential + jnp.sum(
                        exponentials, axis=1, keepdims=True
                    )
                    refs["inverses"][bank, i] = 1.0 / denominator
                    kv_scales = cast(jax.Ref, main_scale_ref)[i]
                    refs["main_p"][i] = (exponentials[:, :512] * kv_scales).astype(BF16)
                    refs["swa_p"][i] = exponentials[:, 512:].astype(BF16)

            def fused_pv(indices):
                tiles = [
                    (r, i, block) for r, i in enumerate(indices) for block in range(2)
                ]

                def push(tile_index):
                    r, i, block = tiles[tile_index]
                    ks = pl.ds(block * 256, 256)
                    for mxu in range(2):
                        ns = pl.ds(mxu * 256, 256)
                        pltpu.matmul_push_rhs(
                            main_kv_ref[i, ks, ns], tile_index % 2, mxu, transpose=False
                        )

                push(0)
                for tile_index, (r, i, block) in enumerate(tiles):
                    if tile_index + 1 < len(tiles):
                        push(tile_index + 1)
                    ks = pl.ds(block * 256, 256)
                    for mxu in range(2):
                        lhs = pad(refs["main_p"][i, :, ks])
                        pltpu.matmul_acc_lhs(
                            accumulators[mxu][bq + r],
                            lhs,
                            load_staged_rhs=tile_index % 2,
                        )
                swa_pv(indices)

            def swa_pv(indices):
                for mxu in range(2):
                    pltpu.matmul_push_rhs(swa_ref[:, pl.ds(mxu * 256, 256)], 0, mxu)
                    for r, i in enumerate(indices):
                        lhs = pad(refs["swa_p"][i])
                        pltpu.matmul_acc_lhs(
                            accumulators[mxu][bq + r],
                            lhs,
                            load_staged_rhs=0 if r == 0 else None,
                        )
                        if r == bq - 1:
                            preload_next(mxu)

            indices = tuple(range(bq))
            if not has_main:
                swa_qk_compute(0, bq)
                prepare_next()
                if not first_tile:
                    finish(tile - 1, 1 - bank)
                swa_qk_pop(0, bq)
                sink_ = sink[...] * log2_e
                for r in indices:
                    swa_logits = refs["swa_scores"][r]
                    maximum = jnp.maximum(
                        sink_, jnp.max(swa_logits, axis=1, keepdims=True)
                    )
                    exponentials = jnp.exp2(swa_logits - maximum)
                    denominator = jnp.exp2(sink_ - maximum) + jnp.sum(
                        exponentials, axis=1, keepdims=True
                    )
                    refs["swa_p"][r] = (exponentials * (1.0 / denominator)).astype(BF16)
                swa_pv(indices)
                if not first_tile:
                    out_start(tile - 1, 1 - bank)
                return
            if not first_tile:
                finish(tile - 1, 1 - bank)
            swa_qk_compute(0, bq)
            prepare_next()
            main_unpack(indices)
            swa_qk_pop(0, bq)
            main_qk_compute(indices)
            for r, i in enumerate(indices):
                logits = jnp.concatenate(
                    [
                        pltpu.matmul_pop(accumulators[mxu][r])[:heads]
                        for mxu in range(2)
                    ],
                    axis=1,
                )
                softmax((i,), (logits,))
            fused_pv(indices)
            if not first_tile:
                out_start(tile - 1, 1 - bank)

        # Tile t computes in work bank t % 2 from input bank t % 4 while the
        # inputs of t + 1 .. t + 3 are in flight (t + 1's window is prepared
        # inside compute(t)); t + 4 is issued after compute(t). Quartets keep
        # every bank static.
        for t in range(min(IN_BANKS, count)):
            start(t, t)
        rope_copy = pltpu.make_async_copy(
            rope_rows, refs["rope_in"], refs["out_sem"].at[0]
        )
        rope_copy.start()
        rope_copy.wait()
        for r0 in range(0, spec.rows, 64):
            n = min(64, spec.rows - r0)
            cos, sin = inverse_coefficients(refs["rope_in"][pl.ds(r0, n)])
            refs["rope_cos"][pl.ds(r0, n)] = cos
            refs["rope_sin"][pl.ds(r0, n)] = sin
        wait(0, 0)
        if count > 1:
            wait(1, 1, window=True)
        prepare(0, 0, 0)
        compute(0, 0, 0, first_tile=True, has_next=count > 1)
        if count > IN_BANKS:
            start(IN_BANKS, 0)

        def step(tile, j, has_next):
            """Tile ``tile`` with static banks from ``j`` (= tile mod 4)."""
            sb, bank = j % IN_BANKS, j % 2
            nxt = tile + 1
            # This tile's q and records now; the next tile's window before
            # compute(tile) prepares it (the stock kernel's order).
            wait(tile, sb, window=False)

            def wait_next():
                wait(nxt, (j + 1) % IN_BANKS, window=True)

            if has_next is True:
                wait_next()
            elif has_next is not False:
                pl.when(has_next)(wait_next)

            # outputs[1 - bank] last held tile - 3 (its copy started at the end
            # of compute(tile - 2)); finish(tile - 1) refills it.
            @pl.when(tile >= 3)
            def _():
                out_wait(tile - 3, 1 - bank)

            compute(tile, bank, sb, first_tile=False, has_next=has_next)
            # This tile's inputs are consumed (its window was prepared during
            # the previous tile): refill its bank with tile + 4.
            ahead = tile + IN_BANKS

            def issue():
                start(ahead, sb)

            if isinstance(ahead, int):
                if ahead < count:
                    issue()
            else:
                pl.when(ahead < count)(issue)

        # Tiles 1 .. 4 q with every tile followed by another, in quartets.
        quartets = max(count - 2, 0) // IN_BANKS
        if quartets:

            @pl.loop(0, quartets)
            def _(k):
                for j in range(IN_BANKS):
                    tile = 1 + IN_BANKS * k + j
                    step(tile, (1 + j) % IN_BANKS, True)

        for tile in range(1 + IN_BANKS * quartets, count):
            step(tile, tile % IN_BANKS, tile + 1 < count)
        last = count - 1
        if last >= 2:
            out_wait(last - 2, last % 2)
        finish(last, last % 2)
        out_start(last, last % 2)
        if last >= 1:
            out_wait(last - 1, (last - 1) % 2)
        out_wait(last, last % 2)


def stock_bq(tokens: int, heads: int = HEADS) -> int:
    """The stock CSA2's row tile for a call over ``tokens`` rows of ``heads``
    heads: the adapter's 6 up to 384 rows, else 16, clamped by the kernel to
    its accumulator bound (8 at 64 heads). Config A runs 64 heads (TP1): pass
    64 for a TP8 shard too."""
    bq = 6 if tokens <= 384 else 16
    return min(bq, tokens, 128 // (-(-heads // 16) * 4))


def tile_count(rows: int, bq: int) -> int:
    """Tiles of a stripe: ``rows / bq`` fixed tiles, or for ``bq`` not
    dividing 16 room for every piece segment's two cut tiles."""
    if 16 % bq == 0:
        return rows // bq
    return -(-rows // bq) + 2 * MAX_SEGMENTS + 2


def tile_info(
    positions: np.ndarray,
    active: np.ndarray,
    minimum: np.ndarray,
    kvw_row_of_position,
    bq: int = BQ,
    starts: np.ndarray | None = None,
) -> np.ndarray:
    """Per-tile scalars [tiles * 9] int32 from the own rows' ``positions``
    [rows], ``active`` [rows] bool (rows of a piece), ``minimum`` [rows] (the
    piece's first visible position: its encoder or decoder window start),
    ``kvw_row_of_position(row, position)`` -> the kvw row holding that
    position for the piece of own row ``row``; tiles of ``bq`` rows. For
    ``bq`` not dividing 16, ``starts`` [rows] the first position of each
    row's piece (where the stock's tiles of that piece start)."""
    rows = positions.shape[0]
    count = tile_count(rows, bq)
    out = np.zeros((count, TILE_FIELDS), np.int32)

    def fields(row0, p_tile, p_read, read, first, last, n):
        """One tile: stock tile at position ``p_tile``, own rows ``[first,
        last)`` of the ``bq`` rows read from ``read`` (position ``p_read``),
        the first ``n`` of its own rows active."""
        left = max(0, p_tile - (WINDOW - 1))
        anchor = left // SWA_PAGE * SWA_PAGE
        left = max(left, int(minimum[row0]))
        right = p_read + first + n if n else left
        whole = int(first == 0 and last == bq)
        row = kvw_row_of_position(row0, anchor) if n else 0
        return (row, anchor, left, right, p_read, read, first, last, whole)

    if 16 % bq == 0:
        # ``fields(r0, p0, p0, r0, 0, bq, n)`` of every tile at once; fixed
        # tiles always go out whole.
        r0 = np.arange(count) * bq
        n = np.asarray(active[: count * bq]).reshape(count, bq).sum(1)
        p0 = np.asarray(positions)[r0].astype(np.int64)
        left = np.maximum(0, p0 - (WINDOW - 1))
        anchor = left // SWA_PAGE * SWA_PAGE
        left = np.maximum(left, np.asarray(minimum)[r0])
        row = [
            kvw_row_of_position(int(r), int(a)) if c else 0
            for r, a, c in zip(r0, anchor, n)
        ]
        out[:] = np.stack(
            [row, anchor, left, np.where(n > 0, p0 + n, left), p0, r0,
             np.zeros(count), np.full(count, bq), np.ones(count)],
            axis=1,
        )  # fmt: skip
        return out.reshape(-1)
    assert starts is not None, "a bq not dividing 16 needs the pieces' starts"
    # Runs of rows in one stock tile (active rows by piece and stock tile;
    # padding rows in runs of up to bq, written as zeros).
    runs = []
    t = 0
    while t < rows:
        if active[t]:
            key = (int(starts[t]), (int(positions[t]) - int(starts[t])) // bq)
            end = t + 1
            while (
                end < rows
                and active[end]
                and (int(starts[end]), (int(positions[end]) - int(starts[end])) // bq)
                == key
            ):
                end += 1
            runs.append((t, end, key[0] + key[1] * bq, True))
        else:
            end = t + 1
            while end < rows and not active[end] and end - t < bq:
                end += 1
            runs.append((t, end, int(positions[t]), False))
        t = end
    assert len(runs) <= count, (len(runs), count)
    for k, (t0, t1, p_tile, is_active) in enumerate(runs):
        read = min(t0, rows - bq)
        first, last = t0 - read, t1 - read
        p_read = int(positions[t0]) - first
        out[k] = fields(t0, p_tile, p_read, read, first, last, (t1 - t0) * is_active)
    # Unused tiles: inactive, no rows of their own.
    for k in range(len(runs), count):
        out[k] = (0, 0, 0, 0, 0, 0, 0, 0, 0)
    return out.reshape(-1)


# -- standalone wrapper -----------------------------------------------------------


def core_call(spec: CoreSpec, *, interpret=None):
    """``f(steps, tiles, counts, q, words, scales, kvw, rope_rows, sink)`` ->
    ``out`` [rows, 64, 512] BF16 (HBM); ``steps`` int32 [2] = (iterations,
    first layer; unused: the core holds no weights). SWA-only (``has_main`` False):
    ``words`` / ``scales`` are ignored placeholders."""
    scratch = spec.scratch()
    names = list(scratch)

    def kernel(count_ref, tiles, counts, q, words, scales, kvw, rope, sink, out, *rest):
        refs = dict(zip(names, rest))
        core = PrefillCore(spec, refs, tiles, counts)

        @pl.loop(0, count_ref[0])
        def _(i):
            core(q, words, scales, kvw, rope, sink, out)

    smem, vmem, hbm = pltpu.SMEM, pltpu.MemorySpace.VMEM, pltpu.HBM
    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((spec.rows, spec.heads, HEAD_DIM), BF16),
        in_specs=[pl.BlockSpec(memory_space=smem)] * 3
        + [pl.BlockSpec(memory_space=hbm)] * 5
        + [pl.BlockSpec(memory_space=vmem)],
        out_specs=pl.BlockSpec(memory_space=hbm),
        scratch_shapes=[scratch[n] for n in names],
        compiler_params=prefill_build.compiler_params(
            vmem_limit_bytes=VMEM_LIMIT,
            disable_bounds_checks=True,
            disable_semaphore_checks=True,
        ),
        interpret=interpret if interpret is not None else False,
        name=f"dsv41_prefill_core_{'main' if spec.has_main else 'swa'}",
    )
    return prefill_build.jit(call)
