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
"""Kimi-K3.1's gathered sparse fold: each sparse row's selection as a list of
pool sublane rows (``KernelConfig.dsa_gather``).

An FP8 pool block is ``[128, 4, 640]``: sublane row ``r`` holds the block's
tokens ``4 r .. 4 r + 3``. After a select pass (``dsa_select.TopkSelect``),
:func:`compact` lists, per virtual row (one part a row), the distinct sublane
rows of its local tokens that hold a selected token, in local token order,
one word each: ``local page << 7 | sublane row`` in bits 0..15 and the row's
selected tokens of that sublane row from bit 16 (bit ``16 + k``: token
``4 r + k``), at most ``CAPACITY`` a row, and the row's count (all of them,
also past ``CAPACITY``). ``mla_dcp.DcpAttention``
folds a listed row over "virtual pages" of ``PAGE_ROWS`` listed sublane rows
(one page's bytes) instead of its pages.

One pass over a block's planes (128 local tokens of 8 virtual rows): one MXU
dot of the plane's 0/1 mask counts each sublane row's tokens and packs the
plane's token bits, a second packs its sublane-row flags; each list position
takes the fields of the plane whose running count range holds it, and a
rank-select over the plane's 32 flags gives its sublane row. At
``PAGE_LISTS``' shapes the same lists are built a local page at a time instead
(:func:`_compact_by_pages`), whose loop trips hold independent pages.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.kimi_k3.config import active as _config

LANES = 128
SUBLANES = 8
PAGE_ROWS = 128  # an FP8 page's sublane rows: one virtual page of listed rows
PLANE_ROWS = LANES // 4  # sublane rows of a 128-token plane
TRIP = 8  # planes a loop trip of compact: one MXU dot for all of them
CAPACITY = _config().dsa_gather_capacity
SCOPED_NAMES = ("dsa gather codes", "dsa gather counts", "dsa gather smem codes", "dsa gather smem counts",
                "dsa gather semaphores", "dsa gather smem rows staging")
CODE_BITS = 16  # a list word's code field; its token bits above
# Resolved lists (:func:`resolved`): a word's pool row, ``block << 7 | sublane row`` (blocks below 2**17), then
# the token bits.
ROW_BITS = 24


def resolved(batch: int, sequence_rows: int) -> bool:
    """Whether a call of ``batch`` (group) rows lists pool rows instead of local pages
    (``KernelConfig.dsa_gather_resolved_shapes``, attention DP2)."""
    dp = _config().attention_dp
    return dp == 2 and (batch * dp // sequence_rows, sequence_rows) in _config().dsa_gather_resolved_shapes


def flat_rows(batch: int, sequence_rows: int) -> bool:
    """Whether a call's SMEM list copy holds each resolved word's pool row alone, slot after slot
    (``KernelConfig.dsa_gather_flat_rows_shapes``): the DMA issue then masks no token bits off a word, and a
    trip's words sit at one flat offset."""
    dp = _config().attention_dp
    return (resolved(batch, sequence_rows)
            and (batch * dp // sequence_rows, sequence_rows) in _config().dsa_gather_flat_rows_shapes)


def deferred(batch: int, sequence_rows: int) -> bool:
    """Whether a chunked call of ``batch`` (group) rows counts its lists after the select and builds them group by
    group in the DCP chunk loop (``KernelConfig.dsa_gather_deferred_shapes``; four-row sequences' resolved lists
    built by pages)."""
    dp = _config().attention_dp
    return (dp == 2 and sequence_rows == 4 and resolved(batch, sequence_rows) and page_lists(batch, sequence_rows) > 0
            and (batch * dp // sequence_rows, sequence_rows) in _config().dsa_gather_deferred_shapes)


# Attention DP2's shapes (requests, rows per sequence) whose lists are compacted by pages: pages a loop trip.
PAGE_LISTS = {(16, 1): 16, (32, 1): 16, (48, 1): 16, (64, 1): 16, (80, 1): 16, (96, 1): 16, (128, 1): 16,
              (4, 4): 32, (8, 4): 32, (16, 4): 16, (24, 4): 16, (32, 4): 16, (48, 4): 16, (64, 4): 16}
# A block's pages past its last full trip, when there are at most LAST_TRIP_PAGES of them, go in that trip (a body
# of LAST_TRIP_PAGES more pages) rather than in a trip of their own: a trip's time is mostly its serial chain of
# MXU dots and lane gathers, which a trip of one page pays as a full one does.
LAST_TRIP_PAGES = 4
# Table entries a trip of fill_block_tile's loop takes: their block-table reads overlap.
BLOCK_TILE_UNROLL = 8
# 8-row blocks a trip compacts together (the call's blocks' greatest common divisor with it): they share the trip's
# dots, and each block's searches and gathers fill the others' latencies.
GROUP_BLOCKS = 2
# 8-row blocks a trip of count_lists counts (with the call's blocks' greatest common divisor): each block's words are
# chains of rolls, which the trip's other blocks' chains overlap.
COUNT_BLOCKS = 8
# Mask words count_lists counts with one set of rolls, one bit of each byte apiece (at most 8).
COUNT_WORDS = 8


def page_lists(batch: int, sequence_rows: int) -> int:
    """The pages a loop trip of :func:`compact` by pages for a call of ``batch`` (group) rows (``PAGE_LISTS``);
    0: not by pages."""
    dp = _config().attention_dp
    return PAGE_LISTS.get((batch * dp // sequence_rows, sequence_rows), 0) if dp == 2 else 0


def capacity(sequence_rows: int = 1) -> int:
    """A list's most sublane rows: a row's, or a verify sequence's union."""
    return _config().dsa_gather_verify_capacity if sequence_rows > 1 else CAPACITY


def scoped_scratch(slots: int, sequence_rows: int = 1) -> tuple:
    """The lists of ``slots`` virtual rows (whole 8-row tiles): VMEM words
    ``[slots, capacity]``, counts ``[slots, 128]`` (lane-broadcast), their
    SMEM copies for the DMA issue, the copies' semaphore, and the VMEM staging
    of :func:`flat_rows`' pool rows (one tile elsewhere, unused)."""
    flat = flat_rows(slots, sequence_rows)
    slots = -(-slots // SUBLANES) * SUBLANES
    size = capacity(sequence_rows)
    return (pltpu.VMEM((slots, size), jnp.int32),
            pltpu.VMEM((slots, LANES), jnp.int32),
            pltpu.SMEM((slots * size,) if flat else (slots, size), jnp.int32),
            pltpu.SMEM((slots, LANES), jnp.int32), pltpu.SemaphoreType.DMA((1,)),
            pltpu.VMEM((slots * size // LANES if flat else SUBLANES, LANES), jnp.int32))


@dataclasses.dataclass(frozen=True)
class GatherScratch:
    codes: Any
    counts: Any
    smem_codes: Any
    smem_counts: Any
    semaphores: Any
    staging: Any

    @classmethod
    def of(cls, refs):
        return cls(*refs)

    @property
    def flat(self) -> bool:
        """Whether ``smem_codes`` holds resolved words' pool rows alone, slot after slot (:func:`flat_rows`)."""
        return len(self.smem_codes.shape) == 1

    def row_words(self, slot, start, size: int):
        """Resolved lists: slot ``slot``'s SMEM words ``start .. start + size - 1`` (``start`` a multiple of
        ``size``) as a window, and the pool row of one of its words."""
        if self.flat:
            at = pl.multiple_of(slot * self.codes.shape[1] + start, size)
            return self.smem_codes.at[pl.ds(at, size)], lambda word: word
        return (self.smem_codes.at[slot, pl.ds(pl.multiple_of(start, size), size)],
                lambda word: word & ((1 << ROW_BITS) - 1))

    def pool_row(self, slot, entry):
        """Resolved lists: the pool row slot ``slot``'s word ``entry`` names."""
        words, row = self.row_words(slot, entry, 1)
        return row(words[0])


@dataclasses.dataclass(frozen=True)
class PoolBlocks:
    """Resolved lists' pool blocks for :func:`compact` by pages: row ``row``'s local page ``page`` is pool block
    ``table[row_base(row) + entry(page)]``; a block's eight row bases are read once. ``tile``: a VMEM int32 ``[rows,
    128]`` that :func:`fill_block_tile` filled with each row's blocks by table entry on lanes, read in place of the
    table."""
    table: Any
    row_base: Any
    entry: Any
    tile: Any = None


def fill_block_tile(blocks: PoolBlocks, rows: int, pages: int) -> None:
    """``blocks.tile``'s lane ``e`` of row ``row`` (``rows`` of them, whole 8-row blocks): pool block
    ``table[row_base(row) + e]``, for the table entries ``e < pages`` (a row's local pages, entries in order: every
    ``entry(page)`` :func:`compact` by pages reads)."""
    if pages > LANES or rows % SUBLANES:
        raise ValueError(f"a block tile holds 8-row blocks of at most {LANES} table entries, not {rows} rows of "
                         f"{pages}")
    sub = jax.lax.broadcasted_iota(jnp.int32, (SUBLANES, LANES), 0)
    lane = jax.lax.broadcasted_iota(jnp.int32, (SUBLANES, LANES), 1)

    def block(b, _):
        bases = [blocks.row_base(SUBLANES * b + r) for r in range(SUBLANES)]

        def entry(e, tile):
            column = functools.reduce(lambda out, r: jnp.where(sub == r, blocks.table[bases[r] + e], out),
                                      range(SUBLANES - 1), jnp.broadcast_to(blocks.table[bases[-1] + e], sub.shape))
            return jnp.where(lane == e, column, tile)

        tile = jax.lax.fori_loop(0, pages, entry, jnp.zeros((SUBLANES, LANES), jnp.int32), unroll=BLOCK_TILE_UNROLL)
        blocks.tile[pl.ds(pl.multiple_of(SUBLANES * b, SUBLANES), SUBLANES), :] = tile

    jax.lax.fori_loop(0, rows // SUBLANES, block, None)


def _selectors():
    """``units`` [128, 128]: a plane's 0/1 mask times it counts sublane row
    ``k``'s tokens in lane ``k`` (k < 32) and packs tokens ``16 h ..`` as a
    16-bit half in lane ``32 + h`` (h < 8); ``flags`` [128, 128]: the 0/1
    sublane-row flags (lanes 0..31) times it pack as 16-bit halves in lanes 0
    and 1. Exact in BF16 operands and an FP32 accumulator."""
    row = jax.lax.broadcasted_iota(jnp.int32, (LANES, LANES), 0)
    col = jax.lax.broadcasted_iota(jnp.int32, (LANES, LANES), 1)
    power = jnp.left_shift(1, row & 15).astype(jnp.float32)
    units = jnp.where((col < PLANE_ROWS) & (row // 4 == col), 1.0, 0.0)
    units = jnp.where((col >= PLANE_ROWS) & (col < PLANE_ROWS + 8) & (row // 16 == col - PLANE_ROWS), power, units)
    flags = jnp.where((row < PLANE_ROWS) & (col == row // 16), power, 0.0)
    return units.astype(jnp.bfloat16), flags.astype(jnp.bfloat16)


def _popcount(x):
    srl = jax.lax.shift_right_logical
    x = x - (srl(x, 1) & 0x55555555)
    x = (x & 0x33333333) + (srl(x, 2) & 0x33333333)
    x = (x + srl(x, 4)) & 0x0F0F0F0F
    x = x + srl(x, 8)
    x = x + srl(x, 16)
    return x & 0x3F


def _rank_select(word, k):
    """The index of the ``k``-th set bit (from 0) of the 32-bit ``word``."""
    srl = jax.lax.shift_right_logical
    index = jnp.zeros_like(word)
    for width in (16, 8, 4, 2, 1):
        low = word & ((1 << width) - 1)
        ones = _popcount(low)
        high = k >= ones
        k = jnp.where(high, k - ones, k)
        index = jnp.where(high, index + width, index)
        word = jnp.where(high, srl(word, width), low)
    return index


def _halves(y, lane):
    """The 32-bit word of the 16-bit halves in lanes ``lane`` and ``lane + 1``."""
    return y[:, lane:lane + 1] | jnp.left_shift(y[:, lane + 1:lane + 2], 16)


def _page_selectors():
    """``tokens`` [512, 128]: a page's four planes' 0/1 masks side by side times
    it give each of the page's 128 sublane rows its 4-bit token mask in its lane
    (plane ``u``'s sublane row ``j`` in lane ``32 u + j``); ``held`` [128, 256]:
    0/1 flags times it count the flags at or below each lane, then all of them
    in every lane. Exact in BF16 operands and an FP32 accumulator."""
    row = jax.lax.broadcasted_iota(jnp.int32, (4 * LANES, LANES), 0)
    col = jax.lax.broadcasted_iota(jnp.int32, (4 * LANES, LANES), 1)
    tokens = jnp.where(col == row // LANES * PLANE_ROWS + row % LANES // 4,
                       jnp.left_shift(1, row & 3).astype(jnp.float32), 0.0)
    row = jax.lax.broadcasted_iota(jnp.int32, (LANES, 2 * LANES), 0)
    col = jax.lax.broadcasted_iota(jnp.int32, (LANES, 2 * LANES), 1)
    held = jnp.where((row <= col) | (col >= LANES), 1.0, 0.0)
    return tokens.astype(jnp.bfloat16), held.astype(jnp.bfloat16)


def _lanes_at(x, index):
    """``x[r, index[r, l]]`` per lane (``index`` in ``0 .. 127``)."""
    return jnp.take_along_axis(x, index, axis=1, mode="promise_in_bounds", wrap_negative_indices=False)


def _trip_planes(selection, first, count: int, bound, block):
    """Int32 ``[8, 128]`` 0/1 masks of the ``count`` planes ``first ..`` (traced ``first``, a multiple of 4 and, with
    bit words, of 32 unless the planes sit in one word; ``count`` a multiple of 4) of the virtual rows ``block``, zero
    from plane ``bound`` on: one tile read a word or a page, the planes at or past the bound cleared in it."""
    srl = jax.lax.shift_right_logical
    last = jnp.maximum(bound - 1, 0)  # a block of no planes (beside a longer one in its trip) reads tile 0
    masks = []
    if selection.word_mode:
        for w in range(-(-count // 32)):
            at = first + 32 * w
            left = bound - at
            keep = jnp.where(left >= 32, -1, jnp.left_shift(1, jnp.clip(left, 0, 31)) - 1)
            word = srl(selection.plane_tile(srl(jnp.minimum(at, last), 5), block), at & 31) & keep
            masks += [srl(word, u) & 1 for u in range(min(count - 32 * w, 32))]
        return masks
    for k in range(count // 4):
        at = first + 4 * k
        left = bound - at
        keep = jnp.where(left >= 4, -1, jnp.left_shift(1, 8 * jnp.clip(left, 0, 3)) - 1)
        tile = selection.plane_tile(srl(jnp.minimum(at, last), 2), block) & keep
        masks += [srl(tile, 8 * v) & 255 for v in range(4)]
    return masks


def _compact_by_pages(selection, scratch: GatherScratch, offset: int, blocks: PoolBlocks | None, pages: int,
                      sequence_rows: int, groups=None, after_group=None) -> None:
    """:func:`compact` of one part a row, a local page at a time, ``pages`` pages
    a loop trip: a page's sublane rows' token masks (one MXU dot of its four
    planes) and their running flag counts (a second; with ``sequence_rows`` 4,
    of the flags' union over the sequence's rows, summed on the MXU between);
    each list place's sublane row by a radix-4 search over the counts (lane
    gathers), then the page's words gathered into the row's list from its
    running count on; a block's last pages past its full trips in its last
    trip when there are at most ``LAST_TRIP_PAGES`` of them; ``GROUP_BLOCKS``
    blocks' pages a trip, as many trips as the longest of them takes (the
    others' planes past their bounds are clear: no places). Four-row sequences
    whose trips hold whole tiles of sequence pages sum their rows' flags into
    one row a sequence and page, and search each tile of those once: a
    sequence's rows share their places and counts. ``groups``: only the trips' groups ``lo .. hi`` (traced; default
    all), each followed by ``after_group(g)``."""
    tiles = scratch.codes.shape[1] // LANES
    planes = 4 * pages
    if selection.word_mode and planes % 32:
        raise ValueError(f"lists by pages of bit words take trips of whole words, not {pages} pages")
    tokens_of, held_of = _page_selectors()

    def sequences_of(pages):  # a sequence's rows: 4 aligned sublanes of a page's tile
        chunk = min(pages, 8) * SUBLANES  # the page tiles one union dot sums over (the last one may take fewer)
        row = jax.lax.broadcasted_iota(jnp.int32, (chunk, chunk), 0)
        col = jax.lax.broadcasted_iota(jnp.int32, (chunk, chunk), 1)
        return jnp.where(row // sequence_rows == col // sequence_rows, 1.0, 0.0).astype(jnp.bfloat16)

    def sequence_sums(rows):  # [rows / 4, rows]: each aligned four-row sequence's sum on one row
        row = jax.lax.broadcasted_iota(jnp.int32, (rows // 4, rows), 0)
        col = jax.lax.broadcasted_iota(jnp.int32, (rows // 4, rows), 1)
        return jnp.where(col // 4 == row, 1.0, 0.0).astype(jnp.bfloat16)

    def search(page_held):
        # Place l's sublane row: the lanes whose running count is at most l (a prefix: the counts rise).
        source = jnp.zeros((SUBLANES, LANES), jnp.int32)
        for unit in (32, 8, 2):
            step = jnp.zeros((SUBLANES, LANES), jnp.int32)
            for m in (1, 2, 3):
                step = jnp.where(_lanes_at(page_held, source + (m * unit - 1)) <= lane, m * unit, step)
            source = source + step
        return jnp.where(_lanes_at(page_held, source) <= lane, source + 1, source)

    def spread(tile, k):  # page k's two sequence rows of a summed tile, each on its sequence's four rows
        return jnp.concatenate([jnp.broadcast_to(tile[2 * k + s:2 * k + s + 1], (4, LANES)) for s in range(2)],
                               axis=0)
    field_bits = CODE_BITS if blocks is None else ROW_BITS
    lane = jax.lax.broadcasted_iota(jnp.int32, (SUBLANES, LANES), 1)
    sub = jax.lax.broadcasted_iota(jnp.int32, (SUBLANES, LANES), 0)
    position = [t * LANES + lane for t in range(tiles)]
    srl = jax.lax.shift_right_logical
    group = math.gcd(GROUP_BLOCKS, selection.blocks)

    def per_group(g, _):
        members = [group * g + j for j in range(group)]
        block = [pl.ds(pl.multiple_of(SUBLANES * b, SUBLANES), SUBLANES) for b in members]
        out = [pl.ds(pl.multiple_of(offset + SUBLANES * b, SUBLANES), SUBLANES) for b in members]
        bounds = [selection._block_planes(b) for b in members]
        bound = functools.reduce(jnp.maximum, bounds)
        bases = None if blocks is None or blocks.tile is not None else [
            [blocks.row_base(offset + SUBLANES * b + r) for r in range(SUBLANES)] for b in members]
        # With a block tile: each block's rows' blocks by table entry, read once a group.
        entry_tiles = None if bases is not None or blocks is None else [blocks.tile[o, :] for o in out]

        def trip(i, carry, pages=pages, base=0):
            first = base + 4 * pages * i
            masks = [_trip_planes(selection, first, 4 * pages, bounds[j], block[j]) for j in range(group)]
            stacked = jnp.concatenate([jnp.concatenate(masks[j][4 * k:4 * k + 4], axis=1)
                                       for j in range(group) for k in range(pages)], axis=0)
            tokens = jax.lax.dot(stacked.astype(jnp.bfloat16), tokens_of,
                                 preferred_element_type=jnp.float32).astype(jnp.int32)
            flags = jnp.where(tokens > 0, 1.0, 0.0).astype(jnp.bfloat16)
            total = SUBLANES * pages * group
            summed = sequence_rows == 4 and total % (4 * SUBLANES) == 0
            if summed:
                flags = jax.lax.dot(sequence_sums(total), flags, preferred_element_type=jnp.float32)
                flags = jnp.where(flags > 0, 1.0, 0.0).astype(jnp.bfloat16)
            elif sequence_rows > 1:
                sequences = sequences_of(pages)
                chunk = sequences.shape[0]
                flags = jnp.concatenate([jax.lax.dot(sequences[:min(chunk, total - c), :min(chunk, total - c)],
                                                     flags[c:c + chunk], preferred_element_type=jnp.float32)
                                         for c in range(0, total, chunk)], axis=0)
                flags = jnp.where(flags > 0, 1.0, 0.0).astype(jnp.bfloat16)
            held = jax.lax.dot(flags, held_of, preferred_element_type=jnp.float32).astype(jnp.int32)
            if summed:  # tile q: pages 4 q .. 4 q + 3, two sequence rows each
                tiles_of = [held[SUBLANES * q:SUBLANES * (q + 1)] for q in range(total // (4 * SUBLANES))]
                places = [search(tile[:, :LANES]) for tile in tiles_of]
            carried = []
            for j, (run, lists) in enumerate(carry):
                for k in range(pages):
                    rows = slice(SUBLANES * (j * pages + k), SUBLANES * (j * pages + k + 1))
                    if summed:
                        p = j * pages + k
                        source, count = spread(places[p // 4], p % 4), spread(tiles_of[p // 4][:, LANES:], p % 4)
                    else:
                        source = search(held[rows, :LANES])
                        count = held[rows, LANES:]
                    page = srl(first, 2) + k
                    if blocks is None:
                        high = page
                    elif entry_tiles is not None:  # the rows' blocks at the page's table entry, on every lane
                        high = _lanes_at(entry_tiles[j], jnp.full((SUBLANES, LANES), blocks.entry(page), jnp.int32))
                    else:
                        entry = blocks.entry(page)
                        high = jnp.zeros((SUBLANES, LANES), jnp.int32)
                        for r in range(SUBLANES):
                            high = jnp.where(sub == r, blocks.table[bases[j][r] + entry], high)
                    word = (jnp.left_shift(high, 7) | source
                            | jnp.left_shift(_lanes_at(tokens[rows], source), field_bits))
                    # Every tile's place l takes the page's word (l - run) mod 128: one lane gather for all.
                    shifted = _lanes_at(word, (lane - run) & (LANES - 1))
                    new = []
                    for t in range(tiles):
                        inside = (position[t] - run).astype(jnp.uint32) < count.astype(jnp.uint32)
                        new.append(jnp.where(inside, shifted, lists[t]))
                    run, lists = run + count, new
                carried.append((run, lists))
            return carried

        zero = jnp.zeros((SUBLANES, LANES), jnp.int32)
        full = bound // planes
        rest = bound - full * planes
        fold = (rest > 0) & (rest <= 4 * LAST_TRIP_PAGES)
        regular = jnp.where(fold, jnp.maximum(full - 1, 0), (bound + planes - 1) // planes)
        carry = jax.lax.fori_loop(0, regular, trip, [(zero, [zero] * tiles)] * group)
        last = functools.partial(trip, 0, pages=pages + LAST_TRIP_PAGES, base=regular * planes)
        carry = jax.lax.cond(fold, last, lambda carry: carry, carry)
        for j, (run, lists) in enumerate(carry):
            for t in range(tiles):
                scratch.codes[out[j], pl.ds(t * LANES, LANES)] = lists[t]
            scratch.counts[out[j], :] = run
        if after_group is not None:
            after_group(g)

    lo, hi = groups if groups is not None else (0, selection.blocks // group)
    jax.lax.fori_loop(lo, hi, per_group, None)


def list_group_rows(selection) -> int:
    """The rows of one group of :func:`compact` by pages (the blocks a trip compacts together)."""
    return math.gcd(GROUP_BLOCKS, selection.blocks) * SUBLANES


def count_lists(selection, scratch: GatherScratch, offset: int, sequence_rows: int) -> None:
    """The counts :func:`compact` by pages leaves for four-row sequences (each sequence's distinct sublane rows that
    hold a token selected for any of its rows, on each of its rows), from the selection's mask words alone, into
    virtual rows ``offset ..`` of ``scratch``'s counts and their SMEM copy; the lists follow (:func:`compact_groups`).
    A word's planes at or past its block's plane bound are cleared as :func:`_trip_planes` clears them."""
    if selection.word_mode or selection.parts != 1 or sequence_rows != 4:
        raise ValueError("list counts from the mask take byte masks of four-row sequences, one part a row")
    srl = jax.lax.shift_right_logical
    tile = (SUBLANES, LANES)
    lane = jax.lax.broadcasted_iota(jnp.int32, tile, 1)
    sub = jax.lax.broadcasted_iota(jnp.int32, tile, 0)

    def block_counts(b):
        # Every word of the block in straight-line code: each word's rolls are a chain of their own.
        block = pl.ds(pl.multiple_of(SUBLANES * b, SUBLANES), SUBLANES)
        bound = selection._block_planes(b)
        # The bound's whole words and the bytes kept of the next (a plane bound is never negative).
        whole, part = jax.lax.shift_right_logical(bound, 2), jnp.left_shift(1, 8 * (bound & 3)) - 1
        acc = jnp.zeros(tile, jnp.int32)
        for first in range(0, selection.words, COUNT_WORDS):
            # COUNT_WORDS words' 0/1 plane bytes on bits 0 .. COUNT_WORDS - 1 of each byte: one set of rolls
            # serves 4 COUNT_WORDS planes.
            x = jnp.zeros(tile, jnp.int32)
            for k, w in enumerate(range(first, min(first + COUNT_WORDS, selection.words))):
                keep = jnp.where(w < whole, -1, jnp.where(w == whole, part, 0))
                x = x | jnp.left_shift(selection.plane_tile(w, block) & keep, k)
            x = x | pltpu.roll(x, 1, 0)  # sublane 4 q + 3: the or of the sequence's four rows
            x = x | pltpu.roll(x, 2, 0)
            x = x | pltpu.roll(x, 1, 1)  # lane 4 k + 3: the or of the sublane row's four tokens (lanes 4 k ..)
            x = x | pltpu.roll(x, 2, 1)
            x = x - (srl(x, 1) & 0x55555555)  # each byte's plane bits, counted
            x = (x & 0x33333333) + (srl(x, 2) & 0x33333333)
            x = (x + srl(x, 4)) & 0x0F0F0F0F
            x = x + srl(x, 8)
            acc = acc + jnp.where(lane % 4 == 3, (x + srl(x, 16)) & 0xFF, 0)
        total = jnp.sum(acc, axis=1, keepdims=True)
        out = pl.ds(pl.multiple_of(offset + SUBLANES * b, SUBLANES), SUBLANES)
        scratch.counts[out, :] = jnp.where(sub < 4, jnp.broadcast_to(total[3:4], tile),
                                           jnp.broadcast_to(total[7:8], tile))

    group = math.gcd(COUNT_BLOCKS, selection.blocks)

    def per_group(g, _):
        for j in range(group):
            block_counts(group * g + j)

    jax.lax.fori_loop(0, selection.blocks // group, per_group, None)
    rows = pl.ds(offset, selection.vrows)
    copy = pltpu.make_async_copy(scratch.counts.at[rows], scratch.smem_counts.at[rows], scratch.semaphores.at[0])
    copy.start()
    copy.wait()


def compact_groups(selection, scratch: GatherScratch, offset: int, sequence_rows: int, block_of, pages: int,
                   lo, hi, wait: bool = True) -> None:
    """:func:`compact` by pages of the groups ``lo .. hi`` (traced; :func:`list_group_rows` rows each) after
    :func:`count_lists` left every count: each group's lists and their SMEM copy, not the counts again. With
    ``wait`` False the copies are only started, and :func:`wait_groups` waits for them."""
    rows = list_group_rows(selection)

    def copy_group(g):
        copy = _codes_copy(scratch, offset + g * rows, rows)
        copy.start()
        if wait:
            copy.wait()

    _compact_by_pages(selection, scratch, offset, block_of, pages, sequence_rows, groups=(lo, hi),
                      after_group=copy_group)


def wait_groups(selection, scratch: GatherScratch, offset: int, lo, hi) -> None:
    """Waits for the SMEM copies of groups ``lo .. hi`` that :func:`compact_groups` started without waiting: equal
    copies on one semaphore, so only the total is waited for, not each group's own copy."""
    rows = list_group_rows(selection)

    def wait_group(g, _):
        _codes_copy(scratch, offset + g * rows, rows, stage=False).wait()

    jax.lax.fori_loop(lo, hi, wait_group, None)


def compact(selection, scratch: GatherScratch, offset: int, sequence_rows: int = 1, block_of=None,
            pages: int = 0) -> None:
    """``selection``'s lists into virtual rows ``offset ..`` of ``scratch``
    (``offset`` a multiple of 8; one part a row, or two in one 8-row block:
    row ``r``'s list on slot ``r``, its first half then its second). With ``sequence_rows`` 4
    (a verify sequence's rows on 4 aligned slots) every row of a sequence
    lists the union of their selections, with its own token masks. ``block_of(row, page)``
    (a traced scalar): resolved lists, each word naming the pool row ``block_of(row, local page) << 7 |
    sublane row`` below its token bits at ``ROW_BITS`` (one part a row). ``pages`` (one part a row):
    the same lists a page at a time, ``pages`` pages a loop trip (:func:`_compact_by_pages`),
    resolved through ``block_of`` a :class:`PoolBlocks`."""
    if pages:
        if selection.parts != 1 or sequence_rows not in (1, 4):
            raise ValueError("lists by pages take one part a row, single rows or four-row verify sequences")
        _compact_by_pages(selection, scratch, offset, block_of, pages, sequence_rows)
        _copy_to_smem(selection, scratch, offset)
        return
    if selection.parts not in (1, 2) or (selection.parts == 2 and (sequence_rows != 1 or selection.blocks != 1)):
        raise ValueError("gather lists take one part a row, or two in one 8-row block of single rows")
    if block_of is not None and selection.parts != 1:
        raise ValueError("resolved gather lists take one part a row")
    if sequence_rows not in (1, 4):
        raise ValueError("gather lists take single rows or four-row verify sequences")
    units, flag_bits = _selectors()
    parts = selection.parts
    if parts == 2:  # row r <- virtual row 2 r + p, rows 4..7 empty
        row = jax.lax.broadcasted_iota(jnp.int32, (SUBLANES, SUBLANES), 0)
        col = jax.lax.broadcasted_iota(jnp.int32, (SUBLANES, SUBLANES), 1)
        pick = [jnp.where((row < SUBLANES // 2) & (col == 2 * row + p), 1.0, 0.0).astype(jnp.bfloat16)
                for p in range(2)]
    tiles = scratch.codes.shape[1] // LANES
    if sequence_rows > 1:
        row = jax.lax.broadcasted_iota(jnp.int32, (TRIP * SUBLANES, TRIP * SUBLANES), 0)
        col = jax.lax.broadcasted_iota(jnp.int32, (TRIP * SUBLANES, TRIP * SUBLANES), 1)
        sequences = jnp.where(row // sequence_rows == col // sequence_rows, 1.0, 0.0).astype(jnp.bfloat16)
    srl = jax.lax.shift_right_logical

    def per_block(b, _):
        block = pl.ds(pl.multiple_of(SUBLANES * b, SUBLANES), SUBLANES)
        out = pl.ds(pl.multiple_of(offset + SUBLANES * b, SUBLANES), SUBLANES)
        zero = jnp.zeros((SUBLANES, LANES), jnp.int32)
        position = [t * LANES + jax.lax.broadcasted_iota(jnp.int32, (SUBLANES, LANES), 1) for t in range(tiles)]

        def page_blocks(page):  # [8, 1]: the block's rows' pool blocks of local page ``page``
            assert block_of is not None
            row_of = jax.lax.broadcasted_iota(jnp.int32, (SUBLANES, 1), 0)
            column = jnp.zeros((SUBLANES, 1), jnp.int32)
            for k in range(SUBLANES):
                column = jnp.where(row_of == k, block_of(offset + SUBLANES * b + k, page), column)
            return column

        def plane_mask(s):
            if parts == 1:
                return jnp.where(s < bound, selection.plane_bits(jnp.minimum(s, bound - 1), block), 0)
            # Two parts a row (rows of the call's single block): row r's plane s is plane s of virtual row 2 r
            # (its first half of the local tokens), then plane s - P of virtual row 2 r + 1.
            second = s >= selection.planes
            q = s - jnp.where(second, selection.planes, 0)
            bits = jnp.where(q < bound, selection.plane_bits(jnp.minimum(q, bound - 1), block), 0)
            picker = jnp.where(second, pick[1], pick[0])
            return jax.lax.dot(picker, bits.astype(jnp.bfloat16), preferred_element_type=jnp.float32).astype(jnp.int32)

        def trip(i, carry):
            run, fields = carry
            # TRIP planes' masks in one MXU dot (an 8-row tile each), then their running counts in order.
            planes = [TRIP * i + u for u in range(TRIP)]
            masks = [plane_mask(s) for s in planes]
            stacked = jnp.concatenate(masks, axis=0).astype(jnp.bfloat16)
            y = jax.lax.dot(stacked, units, preferred_element_type=jnp.float32).astype(jnp.int32)
            if sequence_rows > 1:  # a sequence's union: its rows' masks summed on the MXU, then the sum's units
                union = jax.lax.dot(sequences, stacked, preferred_element_type=jnp.float32)
                held = jax.lax.dot(jnp.where(union > 0, 1.0, 0.0).astype(jnp.bfloat16), units,
                                   preferred_element_type=jnp.float32).astype(jnp.int32)
            else:
                held = y
            lane = jax.lax.broadcasted_iota(jnp.int32, y.shape, 1)
            flags = jnp.where((lane < PLANE_ROWS) & (held > 0), 1, 0)
            counts = jnp.sum(flags, axis=1, keepdims=True)
            packed = jax.lax.dot(flags.astype(jnp.bfloat16), flag_bits,
                                 preferred_element_type=jnp.float32).astype(jnp.int32)
            words = [_halves(packed, 0)] + [_halves(y, PLANE_ROWS + 2 * j) for j in range(4)]
            # A trip's planes cover two local pages (four planes a page).
            blocks = [] if block_of is None else [page_blocks(TRIP * i // 4 + k) for k in range(TRIP // 4)]
            for u, s in enumerate(planes):
                rows = slice(SUBLANES * u, SUBLANES * (u + 1))
                count = counts[rows]
                values = [jnp.broadcast_to(s, (SUBLANES, 1)), run] + [w[rows] for w in words]
                if block_of is not None:
                    values.append(blocks[u // 4])
                new = []
                for t in range(tiles):
                    inside = (run <= position[t]) & (position[t] < run + count)
                    new.append([jnp.where(inside, v, f) for v, f in zip(values, fields[t])])
                run, fields = run + count, new
            return run, fields

        bound = selection._block_planes(b)
        # Two parts: a row has second-half planes only when its first half is full.
        span = bound if parts == 1 else jnp.where(bound >= selection.planes, selection.planes + bound, bound)
        fields = [[zero] * (7 if block_of is None else 8) for _ in range(tiles)]
        run, fields = jax.lax.fori_loop(0, (span + TRIP - 1) // TRIP, trip,
                                        (jnp.zeros((SUBLANES, 1), jnp.int32), fields))
        for t in range(tiles):
            plane_index, base, flag_word, *token_words = fields[t][:7]
            unit = _rank_select(flag_word, position[t] - base)
            page, field_bits = (srl(plane_index, 2), CODE_BITS) if block_of is None else (fields[t][7], ROW_BITS)
            code = jnp.left_shift(page, 7) | ((plane_index & 3) * PLANE_ROWS + unit)
            word = token_words[0]
            for j in range(1, 4):
                word = jnp.where(srl(unit, 3) == j, token_words[j], word)
            bits = srl(word, 4 * (unit & 7)) & 15
            valid = position[t] < run
            scratch.codes[out, pl.ds(t * LANES, LANES)] = jnp.where(valid, code | jnp.left_shift(bits, field_bits), 0)
        scratch.counts[out, :] = jnp.broadcast_to(run, (SUBLANES, LANES))

    jax.lax.fori_loop(0, selection.blocks, per_block, None)
    _copy_to_smem(selection, scratch, offset)


def _copy_to_smem(selection, scratch: GatherScratch, offset: int) -> None:
    rows = pl.ds(offset, selection.vrows)
    copies = [_codes_copy(scratch, offset, selection.vrows),
              pltpu.make_async_copy(scratch.counts.at[rows], scratch.smem_counts.at[rows], scratch.semaphores.at[0])]
    for copy in copies:
        copy.start()
    for copy in copies:
        copy.wait()


def _codes_copy(scratch: GatherScratch, offset, rows: int, stage: bool = True):
    """The copy of rows ``offset .. offset + rows - 1``'s list words (``offset`` may be traced) into their SMEM
    list, staged first when it is flat (:func:`_stage_flat_rows`; ``stage`` False: the copy alone, to wait for)."""
    if scratch.flat:
        return _stage_flat_rows(scratch, offset, rows, stage)
    at = pl.ds(offset, rows)
    return pltpu.make_async_copy(scratch.codes.at[at], scratch.smem_codes.at[at], scratch.semaphores.at[0])


def _stage_flat_rows(scratch: GatherScratch, offset, rows: int, stage: bool = True):
    """The copy of rows ``offset ..``'s pool rows (their words below ``ROW_BITS``) into the flat SMEM list: staged
    (unless ``stage`` is False) as ``[slots * capacity / 128, 128]`` VMEM, whose tiles lay the words out slot after
    slot. ``offset`` (a multiple of 8) may be traced."""
    size = scratch.codes.shape[1]
    halves = size // LANES  # staging rows a slot
    if (isinstance(offset, int) and offset % SUBLANES) or rows % SUBLANES or size % LANES:
        raise ValueError("flat pool rows take whole 8-slot tiles of whole 128-word rows")
    for k in range(rows // SUBLANES if stage else 0):
        first = offset + k * SUBLANES
        for half in range(halves):
            at = first if isinstance(first, int) else pl.multiple_of(first, SUBLANES)
            words = scratch.codes[pl.ds(at, SUBLANES), pl.ds(half * LANES, LANES)]
            scratch.staging[pl.ds(first * halves + half, SUBLANES, stride=halves), :] = (
                words & ((1 << ROW_BITS) - 1))
    flat = pl.ds(offset * size, rows * size)
    staged = scratch.staging.reshape(scratch.staging.shape[0] * LANES)
    return pltpu.make_async_copy(staged.at[flat], scratch.smem_codes.at[flat], scratch.semaphores.at[0])


def token_lanes(bits):
    """``[1, 4 n]`` 0/1 int32 of the ``[1, n]`` 4-bit token masks ``bits``
    (``n = 128``; lane ``4 i + k``: bit ``k`` of ``bits[i]``): sublane ``u``
    of one lane gather takes word ``32 u + l // 4`` to lane ``l``, which keeps
    its bit ``l % 4``; the four sublanes are the four 128-lane tiles."""
    if bits.shape != (1, LANES):
        raise ValueError(f"token_lanes takes [1, {LANES}] masks, not {bits.shape}")
    sub = jax.lax.broadcasted_iota(jnp.int32, (SUBLANES, LANES), 0)
    lane = jax.lax.broadcasted_iota(jnp.int32, (SUBLANES, LANES), 1)
    words = _lanes_at(jnp.broadcast_to(bits, (SUBLANES, LANES)), sub % 4 * (LANES // 4) + lane // 4)
    tiles = jax.lax.shift_right_logical(words, lane & 3) & 1
    return jnp.concatenate([tiles[u:u + 1] for u in range(4)], axis=1)


def token_lanes_rows(bits):
    """:func:`token_lanes` of each row of ``bits`` (``[rows, 128]``), ``[rows, 512]``: each 128-lane tile of
    tokens a lane gather of the words holding them, every row at once (no MXU spread or roll)."""
    if bits.shape[1] != LANES:
        raise ValueError(f"token bits of {LANES} words a row, not {bits.shape[1]}")
    lane = jax.lax.broadcasted_iota(jnp.int32, bits.shape, 1)
    return jnp.concatenate([jax.lax.shift_right_logical(_lanes_at(bits, lane // 4 + LANES // 4 * j), lane % 4) & 1
                            for j in range(4)], axis=1)
