# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SWA rows the prefill attention core reads, and those the commit
writes, for one rank's stripe of the window.

The core (``prefill_core``) reads each tile's 256-key window from ``kvw``
[n, 512] FP32 (BF16 values): per piece segment of the stripe (the rows of
one piece on this rank) a region where position ``p`` sits at row ``R + p``,
``R`` a multiple of 8 (so every 64-aligned anchor is a whole row tile).
Before the core, per layer:

* own rows: the segment's SWA rows (``kv``, from the Q-A|KV phase) go to
  their positions (one row DMA each: positions start anywhere in a tile);
* halo: a segment that continues a piece of the previous rank takes the
  previous rank's last 128 rows of that piece; every rank sends its last 128
  rows to the next rank's ``halo`` inbox (one remote copy) and the receiver
  copies those of its piece to their positions;
* pool rows: positions before the piece's first window row (an earlier
  chunk) down to the visible minimum come from the layer's SWA pool pages
  (64 tokens per page, two tokens per int32 word, the stock layout): the
  piece's three history pages ``swa_pages[layer, slot, c]`` (pool units of
  logical pages ``max(first - 127, 0) // 64 + c``, the planner's
  ``swa_read`` table; the pool is one ``[units, 128, 128]`` ref or the
  bound banks, ``layered.Banked``), unpacked once per segment.

The rows a later reader sees (positions ``[max(a, e - 127), e)`` of each
piece ending in the window) are written to ``win_swa[k]`` [128,
512] BF16 at row ``p % 128`` (zeros elsewhere) by the rank holding the
piece's last row, from its region (own and halo rows), and copied from there
into every other rank's ``win_swa[k]`` (the commit runs on every rank).

Every position-dependent number is a scalar from the host plan
(:func:`plan`), SMEM ``meta`` [META] int32:

* ``kvw_row[t]`` own row ``t``'s region row (-1: padding row);
* ``halo_row[h]`` the region row of halo row ``h`` (the previous rank's row
  ``Ro - 128 + h``; -1: not this rank's piece);
* per segment ``j``: pool rows ``[pool_lo, pool_hi)`` (positions), the
  position of the piece's first history page, its piece slot, ``R``;
* per piece ``k`` ending on this rank: the region row of position ``e - 128``,
  the positions ``[lo, e)`` to keep;
* the window's piece count and the count of those ending on this rank (the
  blocks this rank receives from the others: their difference).
"""

from __future__ import annotations

import dataclasses
import math

import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from .common import round_up

BF16, F32, I32 = jnp.bfloat16, jnp.float32, jnp.int32
HEAD_DIM = 512
LANES = 128
WINDOW = 128
SWA_PAGE = 64
PAGE_ROWS = 2 * SWA_PAGE  # 128-word rows of one SWA page
HALO = 128
SEGMENTS = 16
PIECES = 16
POOL_PAGES = 3  # pages covering the 127 positions before a piece start
SEG_FIELDS = 8  # pool_lo, pool_hi, first history page position, slot, -, -, R, -
OUT_FIELDS = 4  # piece, region row of e - 128, lo, e
PREFIX = 192  # region rows before a segment's first position
LEAD = 128  # kvw rows before the first region (reads below a region stay in bounds)


@dataclasses.dataclass(frozen=True)
class SwaSpec:
    """``rows`` own rows (Ro); ``kvw_rows`` the region buffer's rows."""

    rows: int

    @property
    def kvw_rows(self) -> int:
        # A 128-row lead, then per segment: up to 192 + 63 rows before its
        # first position, its rows, a window's overhang (256 + 63).
        return round_up(LEAD + self.rows + SEGMENTS * (PREFIX + 64 + 256 + 64), 64)

    @property
    def hops(self) -> int:
        """Previous ranks whose rows the halo spans (2 when a stripe holds
        fewer than 128 rows)."""
        return -(-HALO // self.rows)

    @property
    def meta_size(self) -> int:
        return self.rows + HALO + SEGMENTS * SEG_FIELDS + PIECES * OUT_FIELDS + 2

    def scratch(self) -> dict:
        return {
            "pages": pltpu.VMEM((POOL_PAGES, PAGE_ROWS, LANES), I32),
            "page_sem": pltpu.SemaphoreType.DMA((1,)),
            "pool_rows": pltpu.VMEM((POOL_PAGES * SWA_PAGE, HEAD_DIM), F32),
            # A block's 128 region rows from an 8-aligned row: 136 rows.
            "block": pltpu.VMEM((WINDOW + 8, HEAD_DIM), F32),
            "block_bf16": pltpu.VMEM((WINDOW, HEAD_DIM), BF16),
            "row_sem": pltpu.SemaphoreType.DMA((3,)),
            "halo": pltpu.VMEM((HALO, HEAD_DIM), F32),
            "halo_send": pltpu.SemaphoreType.DMA((2,)),
            "halo_recv": pltpu.SemaphoreType.DMA((2,)),
            "vis_send": pltpu.SemaphoreType.DMA((1,)),
            "vis_recv": pltpu.SemaphoreType.DMA((1,)),
        }

    def vmem_bytes(self) -> int:
        return sum(
            math.prod(r.shape) * jnp.dtype(r.dtype).itemsize
            for n, r in self.scratch().items()
            if not n.endswith("_sem")
        )


class SwaRows:
    """Per layer: :meth:`send_halo` once the own rows exist,
    :meth:`write_own`, :meth:`write_pool`, :meth:`receive_halo`, then
    :meth:`drain` before the core reads ``kvw``; :meth:`visible` after."""

    def __init__(self, spec: SwaSpec, refs: dict, meta, rank, ranks: int):
        self.spec, self.refs, self.meta = spec, refs, meta
        self.rank, self.ranks = rank, ranks
        self._seg0 = spec.rows + HALO
        self._out0 = self._seg0 + SEGMENTS * SEG_FIELDS
        self._count0 = self._out0 + PIECES * OUT_FIELDS

    def _row_copy(self, src, dst, k: int):
        return pltpu.make_async_copy(src, dst, self.refs["row_sem"].at[k])

    # -- halo -----------------------------------------------------------------

    def _halo_copies(self, kv):
        """Remote copies of this rank's last rows into the halo inboxes of the
        next ``hops`` ranks (inbox row h = window row ``rank' * rows - 128 +
        h`` of the receiver ``rank'``)."""
        spec, refs = self.spec, self.refs
        rows = spec.rows
        copies = []
        for hop in range(1, spec.hops + 1):
            take = min(rows, HALO - (hop - 1) * rows)
            dst0 = HALO - (hop - 1) * rows - take
            copies.append(
                (
                    hop,
                    pltpu.make_async_remote_copy(
                        src_ref=kv.at[pl.ds(rows - take, take)],
                        dst_ref=refs["halo"].at[pl.ds(dst0, take)],
                        send_sem=refs["halo_send"].at[hop - 1],
                        recv_sem=refs["halo_recv"].at[hop - 1],
                        device_id=(jnp.minimum(self.rank + hop, self.ranks - 1),),
                        device_id_type=pl.DeviceIdType.MESH,
                    ),
                )
            )
        return copies

    def send_halo(self, kv) -> None:
        """Start the halo copies (``kv`` [rows, 512] FP32, VMEM: this layer's
        rows). Every rank must be in the call (a barrier before the first)."""
        for hop, copy in self._halo_copies(kv):
            pl.when(self.rank + hop < self.ranks)(copy.start)

    def receive_halo(self, kv, kvw) -> None:
        """Wait for the halo rows from the previous ranks, then copy those of
        this rank's piece into ``kvw``; also retire this rank's sends."""
        for hop, copy in self._halo_copies(kv):
            pl.when(self.rank >= hop)(copy.wait_recv)
            pl.when(self.rank + hop < self.ranks)(copy.wait_send)
        self.write_halo(self.refs["halo"], kvw)

    # -- region rows ----------------------------------------------------------

    def write_own(self, kv, kvw) -> None:
        """Own row ``t`` to region row ``kvw_row[t]`` (row DMAs, waited in
        :meth:`drain`; padding rows go to the unread row 0, so one wait of
        every row's bytes retires them)."""
        meta, rows = self.meta, self.spec.rows

        @pl.loop(0, rows, unroll=8)
        def _(t):
            dst = jnp.maximum(meta[t], 0)
            self._row_copy(kv.at[pl.ds(t, 1)], kvw.at[pl.ds(dst, 1)], 0).start()

    def write_halo(self, inbox, kvw) -> None:
        meta, base = self.meta, self.spec.rows

        @pl.loop(0, HALO, unroll=8)
        def _(h):
            dst = jnp.maximum(meta[base + h], 0)
            self._row_copy(inbox.at[pl.ds(h, 1)], kvw.at[pl.ds(dst, 1)], 1).start()

    def write_pool(self, pool, swa_pages, layer, kvw) -> None:
        """Each segment's pool rows: its piece's history pages (``pool`` a
        ``[units, 128, 128]`` ref or ``layered.Banked`` banks, units from
        SMEM ``swa_pages`` [layers, 16, 3] at ``layer``) unpacked to FP32
        token rows, then one row DMA per position."""
        from vllm_torchtpu.megakernel.deepseek_v41.kernels import layered

        meta, refs = self.meta, self.refs

        @pl.loop(0, SEGMENTS)
        def _(j):
            f = self._seg0 + j * SEG_FIELDS
            lo, hi, first = meta[f], meta[f + 1], meta[f + 2]
            slot = meta[f + 3]
            region = meta[f + 6]

            @pl.when(hi > lo)
            def _():
                copies = [
                    layered.copy(
                        pool,
                        swa_pages[layer, slot, i],
                        (),
                        refs["pages"].at[i],
                        refs["page_sem"].at[0],
                    )
                    for i in range(POOL_PAGES)
                ]
                for copy in copies:
                    copy.start()
                for copy in copies:
                    copy.wait()
                pages = refs["pages"]
                # Word row 32p + i, lanes 128c.. = page p, page row 4i + c (the
                # stock [pages, 128, 128] -> [pairs, 512] view).
                words = jnp.concatenate(
                    [
                        jnp.concatenate(
                            [
                                pages[p, pl.ds(c, PAGE_ROWS // 4, stride=4), :]
                                for c in range(4)
                            ],
                            axis=1,
                        )
                        for p in range(POOL_PAGES)
                    ],
                    axis=0,
                )
                refs["pool_rows"][...] = pltpu.bitcast(words, BF16).astype(F32)

                @pl.loop(lo, hi)
                def _(p):
                    self._row_copy(
                        refs["pool_rows"].at[pl.ds(p - first, 1)],
                        kvw.at[pl.ds(region + p, 1)],
                        2,
                    ).start()

                # Waited here: the next segment restages the pages.
                @pl.loop(lo, hi)
                def _(p):
                    self._row_copy(
                        refs["pool_rows"].at[pl.ds(0, 1)], kvw.at[pl.ds(0, 1)], 2
                    ).wait()

    def drain(self, kv, kvw, *, halo: bool = True) -> None:
        """Wait for the own and halo row DMAs (byte-counted: one wait each;
        ``halo`` False: own rows only, no :meth:`write_halo` this layer)."""
        rows = self.spec.rows
        self._row_copy(kv, kvw.at[pl.ds(0, rows)], 0).wait()
        if halo:
            self._row_copy(self.refs["halo"], kvw.at[pl.ds(0, HALO)], 1).wait()

    # -- the commit's rows ------------------------------------------------------

    def _remote(self, win_swa, first, size: int, peer):
        """Slots ``[first, first + size)`` of ``win_swa`` (HBM) into
        ``peer``'s."""
        return pltpu.make_async_remote_copy(
            src_ref=win_swa.at[pl.ds(first, size)],
            dst_ref=win_swa.at[pl.ds(first, size)],
            send_sem=self.refs["vis_send"].at[0],
            recv_sem=self.refs["vis_recv"].at[0],
            device_id=(peer,),
            device_id_type=pl.DeviceIdType.MESH,
        )

    def visible(self, kvw, win_swa) -> None:
        """``win_swa[k]`` [128, 512] BF16 of each piece ending on this rank:
        row ``p % 128`` holds position ``p`` for ``p`` in ``[lo, e)``, zero
        elsewhere (one DMA of the region's rows per piece, rotated in VMEM).
        :meth:`send_blocks` / :meth:`wait_blocks` copy them to the other
        ranks (a decoder block, every rank holding every piece, needs
        neither)."""
        meta, refs = self.meta, self.refs

        @pl.loop(0, PIECES)
        def _(i):
            f = self._out0 + i * OUT_FIELDS
            piece, start, lo, end = meta[f], meta[f + 1], meta[f + 2], meta[f + 3]

            @pl.when(piece >= 0)
            def _():
                # Region rows of positions e - 128 .. e - 1 (from an aligned
                # row: F32 HBM rows move in 8-row tiles) into block rows
                # (e - 128 + r) % 128.
                skew = lax.rem(start, 8)
                copy = pltpu.make_async_copy(
                    kvw.at[pl.ds(pl.multiple_of(start - skew, 8), WINDOW + 8)],
                    refs["block"],
                    refs["row_sem"].at[0],
                )
                copy.start()
                copy.wait()
                shift = lax.rem(end, WINDOW)
                # Block row s <- loaded row skew + (s - shift) % 128: a one-hot
                # BF16 product (exact: one term per output, BF16 values).
                s_idx = lax.broadcasted_iota(I32, (WINDOW, WINDOW + 8), 0)
                j_idx = lax.broadcasted_iota(I32, (WINDOW, WINDOW + 8), 1)
                source = skew + lax.rem(s_idx - shift + WINDOW, WINDOW)
                perm = (j_idx == source).astype(BF16)
                rows = jnp.dot(
                    perm, refs["block"][...].astype(BF16), preferred_element_type=F32
                )
                slot = lax.broadcasted_iota(I32, (WINDOW, 1), 0)
                # Block row s holds position p with p % 128 == s, p in [e - 128, e).
                position = end - WINDOW + lax.rem(slot - shift + WINDOW, WINDOW)
                keep = (position >= lo) & (position < end)
                refs["block_bf16"][...] = jnp.where(keep, rows, 0.0).astype(BF16)
                out = pltpu.make_async_copy(
                    refs["block_bf16"], win_swa.at[piece], refs["row_sem"].at[1]
                )
                out.start()
                out.wait()

    def send_blocks(self, win_swa) -> None:
        """This rank's pieces' blocks (a contiguous run of slots: pieces end
        in window order) to every other rank: per peer one copy per set bit
        of the run's length (at most 5). Every rank must be in the call."""
        meta, ranks = self.meta, self.ranks
        mine = meta[self._count0 + 1]
        first = meta[self._out0]  # the first piece ending here
        for size in (16, 8, 4, 2, 1):
            # The run's slots before this size's chunk: its higher bits.
            at = first + (mine & ~(2 * size - 1) & 31)

            @pl.when((mine & size) != 0)
            def _(size=size, at=at):
                for offset in range(1, ranks):
                    self._remote(win_swa, at, size, self.rank ^ offset).start()

    def wait_blocks(self, win_swa) -> None:
        """Wait for the blocks of the pieces ending elsewhere and for this
        rank's sends (byte-counted: one block per wait)."""
        meta, ranks = self.meta, self.ranks
        pieces, mine = meta[self._count0], meta[self._count0 + 1]

        @pl.loop(0, pieces - mine)
        def _(i):
            self._remote(win_swa, 0, 1, self.rank).wait_recv()

        @pl.loop(0, mine * (ranks - 1))
        def _(i):
            self._remote(win_swa, 0, 1, self.rank).wait_send()


# -- host plan ---------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Piece:
    """A piece of the window: window rows ``[offset, offset + length)``,
    first position ``first``, the SWA visibility floor ``minimum`` (rows of
    an earlier chunk at or past it come from the pool), its ``slot`` in the
    window (the page tables' and ``win_swa``'s index; -1: its index in the
    piece list)."""

    offset: int
    length: int
    first: int
    minimum: int = 0
    slot: int = -1


def _slot(piece: Piece, index: int) -> int:
    return piece.slot if piece.slot >= 0 else index


def swa_read_page(first: int) -> int:
    """The piece's first SWA history page (logical): the ``swa_read`` table's
    column 0 (the planner's ``max(start - 127, 0) // 64``)."""
    return max(first - (WINDOW - 1), 0) // SWA_PAGE


def plan(pieces: list[Piece], rank: int, rows: int, bq: int | None = None):
    """``(meta, tiles, layout)`` for rank ``rank`` of a window of 8 stripes of
    ``rows`` rows: ``meta`` the SMEM scalars of :class:`SwaRows`, ``tiles``
    the core's per-tile scalars (tiles of ``bq`` rows, default the core's
    8), ``layout`` a dict (per own row: position, piece, region row; per
    segment: region base). A decoder block is rank 0 of ``rows`` = its rows
    (every rank holds them all), each piece's ``minimum`` its first row."""
    from vllm_torchtpu.megakernel.deepseek_v41.kernels import prefill_core as pc

    spec = SwaSpec(rows)
    lo_row, hi_row = rank * rows, (rank + 1) * rows
    positions = np.zeros((rows,), np.int64)
    piece_of = np.full((rows,), -1)
    minimum = np.zeros((rows,), np.int64)
    for k, pc_ in enumerate(pieces):
        w0, w1 = max(pc_.offset, lo_row), min(pc_.offset + pc_.length, hi_row)
        if w0 < w1:
            own = slice(w0 - lo_row, w1 - lo_row)
            positions[own] = pc_.first - pc_.offset + np.arange(w0, w1)
            piece_of[own] = k
            minimum[own] = pc_.minimum
    # Padding rows repeat the previous position (the last piece row before
    # them; row 0's if none).
    last = np.maximum.accumulate(np.where(piece_of >= 0, np.arange(rows), 0))
    positions = positions[last]
    kvw_row = np.full((rows,), -1, np.int64)
    halo_row = np.full((HALO,), -1, np.int64)
    seg = np.zeros((SEGMENTS, SEG_FIELDS), np.int64)
    outs = np.full((PIECES, OUT_FIELDS), -1, np.int64)
    outs[:, 1:] = 0
    region_of_piece: dict[int, int] = {}
    at = LEAD
    # Runs of rows of one piece, in row order.
    cuts = np.flatnonzero(np.diff(piece_of, prepend=-2, append=-2)) if rows else []
    segments = [
        (int(piece_of[a]), int(a), int(b))
        for a, b in zip(cuts[:-1], cuts[1:])
        if piece_of[a] >= 0
    ]
    assert len(segments) <= SEGMENTS
    for j, (k, t0, t1) in enumerate(segments):
        pc_ = pieces[k]
        p0 = int(positions[t0])
        base = max(0, p0 - PREFIX) // SWA_PAGE * SWA_PAGE  # first region position
        region = at - base  # row of position p = region + p; at multiple of 64
        assert region % 8 == 0
        region_of_piece[k] = region
        kvw_row[t0:t1] = region + positions[t0:t1]
        span = int(positions[t1 - 1]) + 1 + 256 - base
        at += round_up(span, SWA_PAGE)
        # Halo rows of the previous rank (this segment continues its piece).
        if t0 == 0 and pc_.offset < lo_row:
            for h in range(HALO):
                w = lo_row - HALO + h
                if w >= pc_.offset:
                    halo_row[h] = region + pc_.first + w - pc_.offset
        # Pool rows: positions before the piece's first row down to the
        # visible minimum, within the window of the segment's first row.
        pool_lo = max(pc_.minimum, p0 - (WINDOW - 1), 0)
        pool_hi = pc_.first
        if pool_hi > pool_lo:
            first_pos = swa_read_page(pc_.first) * SWA_PAGE
            assert pool_lo >= first_pos and pool_hi - first_pos <= POOL_PAGES * SWA_PAGE
            seg[j] = (pool_lo, pool_hi, first_pos, _slot(pc_, k), 0, 0, region, 0)
        else:
            seg[j] = (0, 0, 0, 0, 0, 0, region, 0)
    assert at <= spec.kvw_rows, (at, spec.kvw_rows)
    # Pieces whose last row is on this rank.
    n_out = 0
    for k, pc_ in enumerate(pieces):
        last = pc_.offset + pc_.length - 1
        if lo_row <= last < hi_row:
            end = pc_.first + pc_.length
            lo = max(pc_.first, end - (WINDOW - 1))
            outs[n_out] = (_slot(pc_, k), region_of_piece[k] + end - WINDOW, lo, end)
            n_out += 1
    counts = np.array([len(pieces), n_out], np.int64)
    meta = np.concatenate(
        [kvw_row, halo_row, seg.reshape(-1), outs.reshape(-1), counts]
    )
    assert meta.size == spec.meta_size

    bq = bq or pc.BQ
    firsts = np.array([pc_.first for pc_ in pieces] + [0], np.int64)
    starts = firsts[piece_of]  # padding rows (-1): the trailing 0

    def row_of(row, position):
        k = piece_of[row]
        return 0 if k < 0 else region_of_piece[int(k)] + position

    tiles = pc.tile_info(positions, piece_of >= 0, minimum, row_of, bq, starts)
    layout = {
        "positions": positions,
        "piece": piece_of,
        "kvw_row": kvw_row,
        "segments": segments,
    }
    return meta.astype(np.int32), tiles, layout
