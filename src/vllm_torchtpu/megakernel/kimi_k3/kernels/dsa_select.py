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
"""Kimi-K3.1's exact DSA top-k select inside the K3 decode megakernel (DCP).

Each row's candidates are its tokens ``0 .. position`` (the new token
included), spread over the DCP group's members page by page (local page ``j``
of the member with page owner ``o`` is global page ``j group + o``). A row of
more than ``INDEX_TOPK`` tokens selects its ``INDEX_TOPK`` highest scores
over the whole group, ties to the lower global token index; every member
marks the selected tokens it holds. The scores never leave their member: a
radix select over order-preserving int32 keys exchanges only digit counts.

Layout and bounds. :meth:`TopkSelect.run` reads the scorer's FP32 buffer
``[planes, V, 128]`` (``dsa_decode.score_shape``) in place and turns it into
keys. Below eight rows a row splits into ``g`` parts of ``P = planes x 128``
local tokens (``dsa_decode.virtual_rows``); virtual row ``r g + p`` is bounded
by ``clip(L - p P, 0, P)``, ``L = dsa_decode.local_length`` of the row on
this member, and ``L = 0`` for a row of at most ``INDEX_TOPK`` tokens (its
"early" flag set, its mask empty: its fold is dense). Entries at or past a
bound become the lowest key, so the scorer's padding and unwritten entries
never count. Every plane loop runs to the call's largest bound, not the
table width.

Rounds. ``32 / bits`` rounds, each a count of the keys' next digit
below the prefix found so far (``histogram``: one compare per key and
threshold, or four 8-bit counters per lane), the counts' sum over the group
(``exchange``: one flat all-to-all, or a host's lanes then the lane's hosts)
and the digit decision. Below eight rows, ``row_sum="before"`` sums a row's
virtual rows before the exchange, into one tile. :data:`SELECT_FORMS` gives
the form per batch class.

First round over a window (``SelectForm.window``). The first round counts one
pass of bins monotonic in the key: below the window, then scores from -2^-7 away
from zero to a negative limit, then every score nearer zero than 2^-7, then from
2^-7 up. With 8-bit digits 64 bins, two an exponent, so a row's threshold in a bin
has 10 bits resolved, then digit widths 8, 8, 6; with 4-bit digits 16 bins, one per
two exponents, so 8 bits, then six 4-bit digits. A row whose threshold falls in the
lowest bin, the bin around zero or the highest bin (which also takes every higher
score) starts over with a full radix, so the selection is the same. A row with
every bit resolved keeps its threshold while such a row runs its later rounds.
Plain decode in 16-rank DCP groups counts the 64-bin window with 4-bit digits
after it, over each row's candidates, or with 6-bit digits (the window's 64
counts a row: the same packets), so widths 6, 6, 6, 4.
Verifies in 16-rank DCP groups and Kimi-K3.1's DCP32 verifies of :data:`mla_dcp.SEEDED_SELECT_SHAPES` take
the 6-bit digits.

Seeded window (``SelectForm.seeded``). The caller keeps each row's threshold key from the step
before, for the same MLA layer (its seed, the same on every member: the counts are the group's
sums), and the first round's 64 bins follow it: below, ``SEED_COARSE`` window blocks of 2^22 key
units, ``SEED_FINE_BLOCKS`` blocks centred on the seed's in bins of 2^``SEED_FINE_SHIFT``, again
``SEED_COARSE`` blocks, above. A row whose threshold falls in a fine bin has its
``SEED_FINE_SHIFT`` lowest bits unresolved, few enough to gather (one offset a lane); in a block,
22 as with the fixed window; below or above, it starts over.
When every row's threshold is in a fine bin, the gathered keys go alone right after round 0, and
round 1's counts follow only when they leave a row open (a member overflowed it): the stop is then
checked after round 1. Round 2 sends the gathered keys (again, from round 1's narrower bin) before
its counts, which likewise run only for the rows they leave open. The seed only places the bins:
any seed, stale or another request's, gives the same selection, provided every member of the group
holds the same one (each member bins its own keys around its own seed while the counts are summed:
a member with another seed would silently corrupt the selection, not slow it).

Tile parts (``SelectForm.tile_parts``). Packet row ``i`` holds the counts of virtual rows ``i + f R`` (``R``
the packet's rows), so each 8-row packet tile holds whole 8-row blocks. The first round counts, packs and sends
``TILE_PARTS`` runs of tiles one after another; then, run by run, each member waits for that run's counts, decides its
rows, compacts their candidates and sends their gathered keys; then waits for every run's gathered keys and takes them
together. Each run's packets have their own receive semaphores, so the later runs' counting and deciding cover the
earlier runs' flights. The gathered keys always go after round 0, as when every row's threshold is in a fine bin: a
row they leave open goes on through round 1, and before round 2 they go again. A run's gathered keys mark overflow
from the full-count flag of the runs compacted so far. The same selection.

Candidates (``SelectForm.compact``). After the first round over the window, the keys
in each row's bin move to ``compact`` planes, per lane, and the later rounds count
those planes: every later round's prefix lies in the bin, so its counts are the same.
A member with more than ``compact`` such keys in one lane of one row, or with a row
that starts over, counts every plane as before.

Gather (``SelectForm.gather``). With the counts of the first round whose bin leaves at
most ``GATHER_BITS`` bits unresolved (with seeds, before them), each member sends every row's candidates in its
bin (their offsets in the bin, as many as ``gather``; past that, or counting every
plane, an overflow mark). A row that no member marked takes from the gathered offsets
the threshold its last digit round would leave (the ``k - upper``-th highest, the
counts above and at it) and is resolved: the later rounds have nothing left to count.

Stop. A row is decided once the count at or above the lower edge of its
current bin is exactly ``INDEX_TOPK``: every key in the bin is selected, so
the edge serves as ``tau`` with every tie taken, and no later round changes
the row's mark. With ``stop`` set, the rounds end after the first round
(from the one that has resolved ``STOP_BITS`` bits) after which every row is
decided; the counts are the group's sums, so every member stops at the same
round.

No barrier. The first call relies on every member having entered the kernel
(the decode megakernel's entry barrier). Every member of the group calls
:meth:`TopkSelect.run` the same number of times in the same order. A peer
sends round ``j``'s packet only after receiving this member's round ``j - 1``
packet, which this member sent after reading its round ``j - 2`` slots (the
same parity), so slots never mix. Every call starts at parity 0: after a
call of an even number of rounds by the same argument, after an odd number
(``stop="any"``) because a member enters its next call only after every
member finished this one (the decode megakernel's DCP combine between MLA
layers needs every member's partials, sent after its select; a caller with
no such exchange between two calls uses ``stop="even"``, which stops only
after an even number of rounds; a call that runs every one of an odd number
of rounds, as the window's 4-bit form can, then sends its parity-1 slot
once more and waits for its peers'). Passes of one layer's rows with
``SelectForm.carry`` instead continue the parity the pass before ended on, as one
call's rounds would, so each stops after any round. The tie inbox is written only
after every member finished the previous call. With seeds the gathered keys can go twice in a
call (after round 0, then before round 2): a peer resends them only after receiving
this member's round 1 packet, which this member sends after taking the first ones.

Ties. The last round leaves the threshold key ``tau``, the count above it
and the count at or above it, the same on every member. When some row's ties
at ``tau`` overflow its quota, one tie round sends each member's per-page tie
counts into slot ``owner`` (its page owner) of every peer's tie inbox, so the
sum over lower slots counts the ties on the same local page at lower global
indices under any owner table; a tie is taken when the ties ahead of it in
global token order are under the quota. Without the round every tie is taken.

The new token. It is never in a mask: its owner clears its bit after the
marking (every fold excludes local tokens at or past ``position``).
:meth:`TopkSelect.new_selected` decides its flag from its score on every
member: above ``tau``, or equal and every tie taken (ties go to the lower
global indices and the new token has the highest). A row of at most
``INDEX_TOPK`` tokens selects it; the caller decides that from the live
position, since the select's state is valid only after :meth:`TopkSelect.run`
in the same step and layer.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.kimi_k3.config import active as _config
from vllm_torchtpu.megakernel.kimi_k3.dsa import INDEX_TOPK
from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_decode, mla_dcp

SORT = _config().dsa_select_sort
PACK16 = _config().dsa_select_pack16
STOP = _config().dsa_select_stop
COUNT_UNROLL = _config().dsa_select_count_unroll
PACKED_UNROLL = _config().dsa_select_packed_unroll
WORDS_UNROLL = _config().dsa_select_words_unroll


def sorted_rows(batch: int) -> bool:
    """Whether a call of ``batch`` rows sorts them (KernelConfig.dsa_select_sort;
    one virtual row a row, more than one 8-row block)."""
    return SORT and batch >= 16


LANES = 128
SUBLANES = 8
HOST_LANES = mla_dcp.HOST_LANES
INT32_MIN = -(2**31)
INT32_MAX = 2**31 - 1
BIN_CHUNK = 16  # digit values counted per pass over the keys
FIELD_PLANES = 255  # planes an 8-bit packed counter may count before widening
NIBBLE_PLANES = 12  # planes a 4-bit packed counter counts before it is added to the 8-bit ones (at most 15)
STATE_PLANES = 5  # early, base (tau ^ INT32_MIN), upper (count > tau), offset (tie ranks), at (count >= tau)
EARLY, BASE, UPPER, OFFSET, AT = range(STATE_PLANES)
MAX_PAGES = 128  # a tie packet's lanes: tables over this many local pages are refused
SCOPED_NAMES = ("dsa select scalars",)
# The select scalars: 0 the call's plane bound, 1 the tie flag, 10-15 the *_SLOT flags, then each 8-row block's bound.
BLOCK_PLANES = 16  # the select scalars' entry of the first 8-row block's plane bound
MAX_BLOCKS = LANES // SUBLANES  # the 8-row blocks' bounds the scalars hold: a seeded call's rows fill the seeds' lanes
# bounds_table: each 8-row block's plane bound, then the call's, then each row's bound with its early flags above it.
BOUND_ROWS = MAX_BLOCKS + 1
BOUND_FLAG_SHIFT = 24  # a row's bound is at most its 2^17 local tokens (tie_pages' 128 pages of 512 at most)
COMPACT_SLOT = 13  # the select scalars' entry of the full-count flag (SelectForm.compact)
STOP_SLOT = 15  # the select scalars' entry of the stop flag (every row decided)
DECIDED_SLOT = 14  # with rounds_cap (timing only), where the decided flag goes instead
STOP_BITS = 20  # bits resolved before the first stop check: below it no row was ever decided on real text
# SelectForm.window's first round by digit bits: the bins, those over negative scores and
# a bin's key units; every bin edge is a multiple of the units from the FP32 bits of 2^-7.
WINDOW_BINS = {8: 64, 4: 16}
WINDOW_NEGATIVE = {8: 20, 4: 5}
WINDOW_SHIFT = {8: 22, 4: 24}
WINDOW_LOW = 120 << 23
COMPACT_SLOTS = 16  # the planes of SelectForm.compact in the forms select_form gives
CANDIDATE_PLANES_SLOT = 12  # the select scalars' entry of the largest candidate count a lane (SelectForm.compact)
GATHER_BITS = 16  # SelectForm.gather: the unresolved bits of a gathered bin (a key's offset in it, half a lane)
# 8-row blocks a trip of the gathered keys' packet build (TopkSelect._send_gather; with the call's blocks' greatest
# common divisor): each block's MXU and row-sum latencies fill the others'.
SEND_GATHER_BLOCKS = 2
# Mask words a loop trip of the marking without a tie round (TopkSelect._mark) writes (a power of two):
# independent words, whose loads, compares and stores fill each other's latencies.
MARK_TRIP_WORDS = 8
if MARK_TRIP_WORDS & (MARK_TRIP_WORDS - 1):
    raise ValueError(f"select: {MARK_TRIP_WORDS} mask words a marking trip, not a power of two")
TAKE_DIGIT_BITS = 3  # the gathered keys' threshold bits resolved a step (TopkSelect._take_gather)
GATHER_SLOT = 11  # SelectForm.seeded: the select scalars' entry of the flag that the gathered keys go after round 0
GATHERED_ALONE = 2  # GATHER_SLOT once those keys decided every row: round 1's counts never went
GATHERED_EARLY = 3  # GATHER_SLOT once SelectForm.tile_parts' gathered keys after round 0 left a row open
# SelectForm.tile_parts: the runs of packet tiles round 0's counts and the gathered keys after it go in.
TILE_PARTS = 2
PARITY_SLOT = 10  # SelectForm.carry: the select scalars' entry of the exchange parity the next pass starts on
# SelectForm.seeded's first round over the window, around each row's seed (its threshold key in the
# step before, the same MLA layer): SEED_FINE_BLOCKS window blocks (2^22 key units, an odd count
# centred on the seed's) in bins of 2^SEED_FINE_SHIFT units, SEED_COARSE whole blocks on each side, then
# one bin below and one above, in which a row starts over (the module docstring).
SEED_FINE_SHIFT = 18
SEED_FINE_BLOCKS = 3
SEED_FINE_BINS = SEED_FINE_BLOCKS << (WINDOW_SHIFT[8] - SEED_FINE_SHIFT)
SEED_COARSE = (WINDOW_BINS[8] - 2 - SEED_FINE_BINS) // 2
if SEED_FINE_BLOCKS % 2 == 0 or SEED_COARSE < 0 or WINDOW_BINS[8] != 2 + 2 * SEED_COARSE + SEED_FINE_BINS:
    raise ValueError("the seeded window's bins must fill the window's 64 around the seed's block")
# Attention DP2 verifies (requests, rows per sequence) whose gathered keys go to the farthest peers first, as the
# window round's counts do (SelectForm.far_gather).
GATHER_FAR_FIRST_SHAPES = ((2, 8), (4, 4), (8, 4), (16, 4), (24, 4), (32, 4))


@dataclasses.dataclass(frozen=True)
class SelectForm:
    """A select's trace-time form: ``bits`` the digit width, 4 or 8, or 6 after
    the window over candidates (``ceil(32 / bits)`` rounds), ``exchange`` the histogram rounds' exchange (``flat`` or
    ``host``), ``histogram`` the count pass (``cumulative`` or ``packed``),
    ``row_sum`` whether below eight rows a row's virtual rows are summed
    ``before`` the exchange or ``after``, ``wire`` the counts' exchange words
    (``int32``, or ``pack16``: two 16-bit counts a lane, for a flat exchange of
    packed counts per virtual row only), ``stop`` whether the rounds end
    once every row is decided (``off``, ``any`` round, or only after an
    ``even`` number of rounds; the module docstring) and ``unroll`` the packed
    count pass's key planes a loop trip (2 or 4:
    ``TopkSelect._packed_pass_unrolled``) and ``window`` whether the first round
    is over the window (the module docstring), ``compact`` its candidate planes and
    ``gather`` the in-bin candidates a member sends a row (the module docstring); ``seeded`` whether
    the first round's window is around each row's seed (the module docstring); ``carry`` whether a call's
    rounds continue the exchange parity the previous pass of the layer's rows ended on (the module docstring);
    ``tile_parts`` whether the first round's counts and the gathered keys after it go a packet tile's rows at a time
    (the module docstring);
    ``far_gather`` whether the gathered keys go to the farthest peers first (``_inbox_exchange``'s ``far_first``);
    ``gather_prefix`` whether the gathered keys' packet build takes every candidate plane's lane prefix of a trip's
    blocks in one dot (``TopkSelect._send_gather``)."""

    bits: int
    exchange: str
    histogram: str
    row_sum: str
    wire: str = "int32"
    stop: str = "off"
    unroll: int = 1
    window: bool = False
    compact: int = 0
    gather: int = 0
    mark_bound: bool = False
    seeded: bool = False
    carry: bool = False
    tile_parts: bool = False
    far_gather: bool = False
    gather_prefix: bool = False

    def __post_init__(self):
        if self.bits not in ((4, 6, 8) if self.compact else (4, 8)) or self.exchange not in ("flat", "host", "chip") or (
                self.histogram not in ("cumulative", "packed")) or self.row_sum not in ("after", "before") or (
                self.wire not in ("int32", "pack16")) or self.stop not in ("off", "any", "even") or (
                self.unroll not in (1, 2, 4)) or (self.unroll > 1 and self.histogram != "packed"):
            raise ValueError(f"unknown select form {self}")
        if self.wire == "pack16" and (self.exchange in ("flat", "chip"), self.histogram, self.row_sum) != (True, "packed", "after") or (
                self.wire == "pack16" and self.bits != 8 and not self.window):
            raise ValueError(f"16-bit counts need a flat exchange of 8-bit (or window) packed counts per virtual row, "
                             f"not {self}")
        if self.compact and not self.window:
            raise ValueError(f"candidates need the first round's window, not {self}")
        if self.window and (self.histogram != "packed" or self.unroll == 1 or self.stop == "off"):
            raise ValueError(f"the first round's window needs an unrolled packed pass and the stop, not {self}")
        if self.gather and not (self.compact and self.gather % 2 == 0 and self.gather_width <= LANES
                                and self.gather_round <= self.first_stop < self.rounds - 1):
            raise ValueError(f"gathered keys need the candidates, an even count of them and a round that "
                             f"always runs, not {self}")
        if self.mark_bound and not (self.window and self.exchange == "flat"):
            raise ValueError(f"a mark bound needs the window's flat exchange, not {self}")
        if self.seeded and not (self.gather and self.window_bits == 8 and self.gather_round == 2):
            raise ValueError(f"a seeded window needs the candidates' gathered keys before round 2 (or 1), not {self}")
        if self.carry and not (self.window and self.stop == "any"):
            raise ValueError(f"a carried parity needs the window and the stop after any round, not {self}")
        if self.tile_parts and not (self.seeded and self.wire == "pack16" and not self.carry):
            raise ValueError(f"tile parts need a seeded one-pass window with 16-bit counts, not {self}")
        if self.far_gather and not self.gather:
            raise ValueError(f"a far-first gather needs the gathered keys, not {self}")
        if self.gather_prefix and not self.gather:
            raise ValueError(f"a gathered-key prefix needs gathered keys, not {self}")

    @property
    def window_bits(self) -> int:
        """The digit bits whose window (``WINDOW_BINS``) the first round counts: 8 with the
        candidates, else the digits' own."""
        return 8 if self.compact else self.bits

    @property
    def rounds(self) -> int:
        """With the window, a row that starts over takes a full radix after it."""
        return -(-32 // self.bits) + (1 if self.window else 0)

    @property
    def first_stop(self) -> int:
        """The first round after which the stop is checked: the one that has
        resolved ``STOP_BITS`` bits (its index rounded up to odd for
        ``even``)."""
        if self.window:
            first = -(-(STOP_BITS - 32 + WINDOW_SHIFT[self.window_bits]) // self.bits)
            return first + (first % 2 == 0) if self.stop == "even" else first
        first = -(-STOP_BITS // self.bits) - 1
        return first + (first % 2 == 0) if self.stop == "even" else first

    @property
    def sure_rounds(self) -> int:
        """The exchange steps every call runs: rounds through the first stop check's (with ``seeded``, round 1's,
        or for step 1 the gathered keys sent alone before it, :meth:`TopkSelect._gather_alone`)."""
        if self.stop == "off":
            return self.rounds
        return min(self.first_stop, 1 if self.seeded else self.first_stop, self.rounds - 1) + 1

    @property
    def gather_bits(self) -> int:
        """The unresolved bits of a gathered bin: ``GATHER_BITS``, or with ``seeded`` the fine bins'."""
        return max(GATHER_BITS, SEED_FINE_SHIFT) if self.seeded else GATHER_BITS

    @property
    def gather_keys(self) -> int:
        """The gathered keys' offsets a lane: two 16-bit halves, or one wider."""
        return 2 if self.gather_bits <= 16 else 1

    @property
    def gather_round(self) -> int:
        """The round that sends the gathered keys: the first whose bin, in a row that
        does not start over, leaves at most ``gather_bits`` bits unresolved (with ``seeded``,
        before its counts, and before round 1's too when every row's threshold is in a fine bin)."""
        return 1 + max(0, -(-(WINDOW_SHIFT[self.window_bits] - self.gather_bits) // self.bits))

    @property
    def gather_width(self) -> int:
        """A row's lanes in the gather packet: its keys' offsets ``gather_keys`` a lane, then their count."""
        return 1 << (self.gather // self.gather_keys).bit_length()


SELECT_FORMS: dict[int, SelectForm] = {
    1: SelectForm(8, "flat", "packed", "before"),
    2: SelectForm(8, "flat", "packed", "before"),
    4: SelectForm(8, "flat", "packed", "before"),
    8: SelectForm(8, "host", "packed", "after"),
    16: SelectForm(4, "flat", "cumulative", "after"),
    24: SelectForm(4, "flat", "cumulative", "after"),
    32: SelectForm(4, "flat", "cumulative", "after"),
    48: SelectForm(4, "flat", "cumulative", "after"),
    64: SelectForm(4, "flat", "cumulative", "after"),
}
# 16-rank DCP groups (attention DP2): 4-bit digits at four and eight rows. DCP32 keeps SELECT_FORMS'.
DCP16_FORMS: dict[int, SelectForm] = {
    4: SelectForm(4, "flat", "packed", "before"),
    8: SelectForm(4, "flat", "packed", "after"),
}


def select_form(rows: int, local_tokens: int, passes: int = 1, sequence_rows: int = 1,
                seeded: bool = False) -> SelectForm:
    """The form of a call of ``rows`` rows of at most ``local_tokens`` local
    tokens of sequences of ``sequence_rows``, one of ``passes`` back-to-back calls a layer:
    ``SELECT_FORMS[rows]`` (``DCP16_FORMS[rows]`` in 16-rank DCP groups), or
    with ``KernelConfig.dsa_select_pack16`` at eight rows (one virtual row a
    row) the flat exchange of 16-bit counts while the local tokens, and so
    every member's count, stay below 2^16; with
    ``KernelConfig.dsa_select_stop`` the stop once every row is decided
    (``even`` when passes follow each other with no exchange between them);
    ``KernelConfig.dsa_select_packed_unroll`` packed counts at 16 and 32 rows, and at 64 with the window,
    and ``KernelConfig.dsa_select_count_unroll`` the unroll of the forms of
    eight rows and below; one sequence of eight rows (:func:`mla_dcp.one_sequence_of_eight`), and with
    ``KernelConfig.dsa_select_window_rows`` 0 the DCP32 B2x8 and B4x4 verifies, the
    8-row pack16 form with the first round's window and the exchange through the chip's other rank; at
    Kimi-K3.1's other DCP32 verify shapes (:func:`mla_dcp.verify_shape`) and at plain B32 with no
    attention DP the first round's window; calls of ``KernelConfig.dsa_select_window_rows`` rows and
    more in 16-rank DCP groups (plain decode and verifies; also attention DP2's
    ``KernelConfig.dsa_select_window_shapes``, 6-bit) and at :data:`mla_dcp.SEEDED_SELECT_SHAPES`
    the first round's window, then 4-bit digits over the candidates (6-bit from
    ``KernelConfig.dsa_select_window_wide_rows`` rows), and ``KernelConfig.dsa_select_window_gather``
    gathered keys, their counts 16-bit with ``KernelConfig.dsa_select_pack16`` below 2^16 local tokens;
    in passes at ``KernelConfig.dsa_select_carry_parity_shapes`` the stop after any round, each pass
    continuing the parity the one before ended on (``SelectForm.carry``); in one seeded pass with 16-bit counts at
    ``KernelConfig.dsa_select_tile_parts_shapes`` the first round and the gathered keys by packet tile
    (``SelectForm.tile_parts``); at ``KernelConfig.dsa_select_gather_prefix_shapes`` the gathered keys' lane
    prefixes a dot a trip (``SelectForm.gather_prefix``).
    ``seeded`` (the caller holds each row's seed, :class:`TopkSelect`): that form's first round around
    the seeds at its one-pass calls (plain decode and verifies) and carried passes of at most 128 rows with
    6-bit digits and gathered keys."""
    stop = "off" if not STOP else "any" if passes == 1 else "even"
    two_eights = (mla_dcp.two_sequences_of_eight(rows, sequence_rows)
                  or mla_dcp.verify_shape(rows, sequence_rows) == (4, 4))
    window = stop == "any" and (mla_dcp.one_sequence_of_eight(rows, sequence_rows) or two_eights
                                or mla_dcp.verify_shape(rows, sequence_rows) in mla_dcp.VERIFY_SHAPES
                                or (rows, sequence_rows) == (32, 1) and _config().attention_dp == 1)
    window_rows, wide_rows = _config().dsa_select_window_rows, _config().dsa_select_window_wide_rows
    seeded_dcp32 = (mla_dcp.GROUP == 32 and _config().attention_dp == 1 and passes == 1
                    and mla_dcp.verify_shape(rows, sequence_rows) in mla_dcp.SEEDED_SELECT_SHAPES)
    shape = (rows * passes * _config().attention_dp // sequence_rows, sequence_rows)
    listed = _config().attention_dp == 2 and shape in _config().dsa_select_window_shapes
    if (window_rows and (mla_dcp.GROUP == 16 or seeded_dcp32) and (rows >= window_rows or listed)
            and stop != "off"):
        bits = 6 if wide_rows and (rows >= wide_rows or listed) else 4
        wire = "pack16" if PACK16 and local_tokens < 2**16 else "int32"
        gather = _config().dsa_select_window_gather
        carry = (passes > 1 and _config().attention_dp == 2
                 and shape in _config().dsa_select_carry_parity_shapes)
        seeded = seeded and (passes == 1 or carry) and bits == 6 and gather > 0 and rows <= SUBLANES * MAX_BLOCKS
        tile_parts = (seeded and passes == 1 and wire == "pack16" and _config().attention_dp == 2
                      and shape in _config().dsa_select_tile_parts_shapes)
        gather_prefix = gather > 0 and _config().attention_dp == 2 and shape in _config().dsa_select_gather_prefix_shapes
        return SelectForm(bits, "flat", "packed", "after", wire, "any" if carry else stop, PACKED_UNROLL or 4,
                          window=True, compact=_config().dsa_select_window_slots, gather=gather,
                          mark_bound=_config().attention_dp == 2 and shape in _config().dsa_select_mark_bound_shapes,
                          seeded=seeded, carry=carry, tile_parts=tile_parts,
                          far_gather=gather > 0 and _config().attention_dp == 2 and shape in GATHER_FAR_FIRST_SHAPES,
                          gather_prefix=gather_prefix)
    if mla_dcp.GROUP == 16 and rows in DCP16_FORMS:
        return dataclasses.replace(DCP16_FORMS[rows], stop=stop, unroll=COUNT_UNROLL)
    if PACK16 and (rows == 8 or two_eights and window) and local_tokens < 2**16:
        return SelectForm(8, "chip" if window else "flat", "packed", "after", "pack16", stop, COUNT_UNROLL,
                          window=window, compact=COMPACT_SLOTS if window else 0)
    if PACKED_UNROLL and (rows in (16, 24, 32) or (rows == 64 and window)):
        return dataclasses.replace(SELECT_FORMS[rows], histogram="packed", stop=stop, unroll=PACKED_UNROLL,
                                   window=window)
    unroll = COUNT_UNROLL if SELECT_FORMS[rows].histogram == "packed" else 1
    return dataclasses.replace(SELECT_FORMS[rows], stop=stop, unroll=unroll)


def tie_pages(local_tokens: int, page_tokens: int) -> int:
    """The tie packet's lanes per virtual row: the next power of two at or
    above the local pages ``ceil(local_tokens / page_tokens)``; a ValueError
    over ``MAX_PAGES`` pages."""
    pages = -(-local_tokens // page_tokens)
    if pages > MAX_PAGES:
        raise ValueError(f"select: {pages} local pages of {page_tokens} tokens exceed the tie packet's "
                         f"{MAX_PAGES} lanes")
    return 1 << max(pages - 1, 0).bit_length()


def scratch_shapes(batch: int, local_tokens: int, form: SelectForm,
                   words: bool = False) -> dict[str, tuple[tuple[int, ...], Any]]:
    """The select's VMEM views by name, ``(shape, dtype)``: ``mask`` (byte
    ``i`` of word ``w`` is plane ``4 w + i``'s 0/1), or with ``words`` (one
    virtual row a row) ``words`` (lane-major: bit ``s % 32`` of lane ``l`` of
    tile ``s // 32``, ``[s // 32, v, l]``, is plane ``s``'s lane ``l``, local
    token ``128 s + l``), ``summary`` (bit ``w % 32`` of lane ``w // 32``
    whether word ``w`` = ``[w // 128, v, w % 128]`` is nonzero) and ``count``
    (the row's selected local tokens, lane-broadcast); then ``bounds`` (each
    virtual row's local tokens), ``state`` (``STATE_PLANES``, the candidates and
    with ``gather`` the packet's rows) and ``histogram`` (the rounds' digit counts)."""
    planes, vrows, _ = dsa_decode.score_shape(local_tokens, batch)
    shapes: dict[str, tuple[tuple[int, ...], Any]] = {}
    if words:
        tiles = -(-planes // 32)
        if tiles > LANES // 4:
            raise ValueError(f"select: {planes} planes' words exceed the summary's {LANES * 32} words")
        shapes.update(words=((tiles, vrows, LANES), jnp.int32), summary=((1, vrows, LANES), jnp.int32),
                      count=((vrows, LANES), jnp.int32))
    else:
        shapes["mask"] = ((-(-planes // 4), vrows, LANES), jnp.int32)
    state = STATE_PLANES + form.compact + (1 if form.gather else 0)
    shapes.update(bounds=((vrows, LANES), jnp.int32), state=((state, vrows, LANES), jnp.int32),
                  histogram=((vrows, max(2**form.bits, LANES)), jnp.int32))
    return shapes


def scoped_scratch() -> tuple:
    """The select's scoped SMEM (``SCOPED_NAMES``): the call's largest plane
    bound, the tie round's predicate and each 8-row block's largest plane
    bound (from ``BLOCK_PLANES``, at most ``MAX_BLOCKS`` blocks)."""
    return (pltpu.SMEM((BLOCK_PLANES + MAX_BLOCKS,), jnp.int32),)


def bounds_table(batch: int, local_tokens: int, sequence_rows: int, passes: int) -> tuple:
    """The persistent SMEM bounds table (``BOUND_ROWS``' layout) that the step's first MLA layer's select builds
    from the positions and every layer's select reads (``TopkSelect._bounds``) at
    ``KernelConfig.dsa_select_bounds_table_shapes``, in one pass of one virtual row a row; else none."""
    vrows, parts = dsa_decode.virtual_rows(batch)
    shape = (dsa_decode.compile_size(batch * passes, sequence_rows), sequence_rows)
    if not (passes == 1 and parts == 1 and _config().attention_dp == 2
            and shape in _config().dsa_select_bounds_table_shapes):
        return ()
    if vrows > SUBLANES * MAX_BLOCKS or local_tokens >= 1 << BOUND_FLAG_SHIFT:
        raise ValueError(f"select: a bounds table holds {SUBLANES * MAX_BLOCKS} rows below 2^{BOUND_FLAG_SHIFT} local "
                         f"tokens, not {vrows} of {local_tokens}")
    return (pltpu.SMEM((BOUND_ROWS + vrows,), jnp.int32),)


def _packet_shape(vrows: int, width: int) -> tuple[int, int]:
    """The ``[rows, lanes]`` packet of ``[vrows, width]`` counts. Below 128
    lanes, row block ``f`` of ``rows`` rows takes lanes ``[f width, (f + 1)
    width)``, so packets stay dense; ``rows`` is rounded up to whole 8-row
    tiles that divide ``vrows`` while at least two blocks still share the
    lane row (a block that starts mid-tile costs sublane shuffles in every
    pack, unpack and per-run step)."""
    if width >= LANES:
        return vrows, width
    rows = max(8, vrows * width // LANES)
    aligned = [r for r in range(rows, vrows // 2 + 1) if r % SUBLANES == 0 and vrows % r == 0]
    return (aligned[0] if aligned else rows), LANES


def _group_sum(x, groups: int):
    """Sum over each row's ``groups`` virtual rows (aligned runs of sublanes of
    an 8-sublane tile), on each of them."""
    sub = jax.lax.broadcasted_iota(jnp.int32, x.shape, 0)
    step = 1
    while step < groups:
        mate = jnp.where((sub & step) != 0, pltpu.roll(x, step, 0), pltpu.roll(x, 8 - step, 0))
        x, step = x + mate, 2 * step
    return x


def _lane_group_sums(parts, width: int):
    """Each of ``parts`` (int32 ``[rows, 128]``, every entry 0 .. 256) summed over each aligned run of ``width``
    lanes, on each of them, as one MXU product with the block-diagonal ones: BF16 holds each entry exactly and
    FP32 each run's sum."""
    if width > LANES or width & (width - 1):
        raise ValueError(f"select: runs of {width} lanes are not a power-of-two part of a lane row")
    ones = (jax.lax.broadcasted_iota(jnp.int32, (LANES, LANES), 0) // width
            == jax.lax.broadcasted_iota(jnp.int32, (LANES, LANES), 1) // width).astype(jnp.bfloat16)
    rows = parts[0].shape[0]
    stacked = jnp.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
    sums = jnp.dot(stacked.astype(jnp.bfloat16), ones, preferred_element_type=jnp.float32).astype(jnp.int32)
    return [sums[i * rows:(i + 1) * rows] for i in range(len(parts))]


def _group_exclusive(x, groups: int):
    """Sum over each row's earlier virtual rows (:func:`_group_sum`'s runs)."""
    part_of = jax.lax.broadcasted_iota(jnp.int32, x.shape, 0) % groups
    out = jnp.zeros_like(x)
    for offset in range(1, groups):
        out = out + jnp.where(part_of >= offset, pltpu.roll(x, offset, 0), 0)
    return out


def _select_stages(exchange: str, group: int) -> list[tuple[int, int]]:
    """An exchange's stages over a group of ``group`` ranks, ``(slots,
    stride)`` each: ``slots`` ranks ``me ^ (offset * stride)`` swap packets
    (``flat``: the whole group; ``host``: a host's lanes, then the lane's
    hosts, the second stage omitted within one host); none for any other
    name (the microbenchmark's timing-only forms and its merge)."""
    if group & (group - 1):
        raise ValueError(f"select: peers are rank ^ offset, so the group must be a power of two, not {group}")
    if exchange == "flat":
        return [(group, 1)]
    if exchange == "chip":
        return [(2, 1), (group // 2, 2)]
    if exchange == "host":
        if group % HOST_LANES:
            raise ValueError(f"select: the host exchange needs whole hosts of {HOST_LANES} ranks, not {group}")
        return [(HOST_LANES, 1)] + ([(group // HOST_LANES, HOST_LANES)] if group > HOST_LANES else [])
    return []


def _inbox_exchange(me, inbox, sems, packet, parity, slots: int, stride: int, slot, base=None,
                    wait_sent: bool = True, during=None, far_first: bool = False):
    """One exchange stage: ``packet`` goes into ``slot`` (returned) of this
    rank's persistent ``inbox [parity, slots, ...]`` and, by one remote DMA
    each, of its ``slots - 1`` peers', mesh ranks ``base + (me ^ (offset *
    stride))`` (``base`` None: the group starts at mesh rank 0); then one
    byte-counted wait for the peers' packets in and one for this rank's out
    (``sems [2, parity]``: the sends' and the receives' semaphores, the
    remote copies' ``send_sem`` and ``recv_sem``). ``packet`` None: it is in
    the slot already. ``wait_sent`` False leaves the wait for this rank's
    sends to the caller (:func:`_wait_sent`), before it next writes the slot
    or ends. ``during`` runs between the sends and the waits. ``far_first``: the
    sends go in descending offset, the farthest peers first."""
    if packet is not None:
        inbox[parity, slot] = packet
    for offset in (range(slots - 1, 0, -1) if far_first else range(1, slots)):
        peer = me ^ (offset * stride)
        pltpu.make_async_remote_copy(
            inbox.at[parity, slot],
            inbox.at[parity, slot],
            sems.at[0, parity],
            sems.at[1, parity],
            device_id=(peer if base is None else base + peer,),
            device_id_type=pl.DeviceIdType.MESH,
        ).start()
    if during is not None:
        during()
    peers = inbox.at[parity, pl.ds(0, slots - 1)]
    pltpu.make_async_copy(peers, peers, sems.at[1, parity]).wait()
    if wait_sent:
        pltpu.make_async_copy(peers, peers, sems.at[0, parity]).wait()
    return slot


def _wait_sent(stages, stage_wires, parity):
    """Wait for this rank's sends of the exchange with ``parity`` through
    ``stages`` (one byte-counted wait each), left by
    :func:`_exchange_sum` with ``wait_sent`` False."""
    for (slots, _), (inbox, sems) in zip(stages, stage_wires):
        peers = inbox.at[parity, pl.ds(0, slots - 1)]
        pltpu.make_async_copy(peers, peers, sems.at[0, parity]).wait()


def _exchange_sum(me, stages, stage_wires, packet, parity, lower_too: bool, slot, base=None,
                  wait_sent: bool = True, unpack=None, during=None, far_first: bool = False):
    """``(sum over ranks, sum over lower slots)`` of ``packet`` through
    ``stages`` (:func:`_select_stages`) and their ``(inbox, sems)`` wires, one
    :func:`_inbox_exchange` into slot ``slot(slots, stride)`` and a sum of the
    slots each; without stages ``(packet, 0)``. No barrier between rounds (the
    module docstring). ``unpack`` (one stage only): each member's packet is
    summed as ``unpack(packet)`` (the sum only). ``during`` runs while the last stage is in flight."""
    if unpack is not None:
        if lower_too:
            raise ValueError("select: unpacked sums take no lower sums")
        for (slots, stride), (inbox, sems) in zip(stages[:-1], stage_wires[:-1]):
            mine = _inbox_exchange(me, inbox, sems, packet, parity, slots, stride, slot(slots, stride), base, wait_sent,
                                   far_first=far_first)
            packet = inbox[parity, mine] + inbox[parity, slots - 1 - mine]
        (slots, stride), (inbox, sems) = stages[-1], stage_wires[-1]
        _inbox_exchange(me, inbox, sems, packet, parity, slots, stride, slot(slots, stride), base, wait_sent,
                        during, far_first)
        zero = jnp.zeros_like(unpack(packet))
        return jax.lax.fori_loop(0, slots, lambda i, total: total + unpack(inbox[parity, i]), zero), zero
    if not stage_wires:
        return packet, jnp.zeros_like(packet)
    lower = jnp.zeros_like(packet)
    for k, ((slots, stride), (inbox, sems)) in enumerate(zip(stages, stage_wires)):
        mine = _inbox_exchange(me, inbox, sems, packet, parity, slots, stride, slot(slots, stride), base,
                               wait_sent, during if k == len(stages) - 1 else None, far_first)

        def add(i, carry, inbox=inbox, mine=mine):
            total, below = carry
            got = inbox[parity, i]
            if lower_too:
                below = below + got * (i < mine).astype(jnp.int32)
            return total + got, below

        packet, below = jax.lax.fori_loop(0, slots, add, (jnp.zeros_like(packet), jnp.zeros_like(packet)))
        lower = lower + below
    return packet, lower


def _row_pieces(rows: int, bins: int):
    """``row_sum="before"``'s packet layout: per row ``r`` and 128-lane chunk
    ``c`` of its ``bins`` counts, ``(r, c, sublane, lane offset, width)`` of
    the chunk's place in the ``[8, 128]`` packet (flat position ``r bins +
    d``)."""
    if rows * bins > SUBLANES * LANES:
        raise ValueError(f"select: {rows} rows of {bins} counts exceed one packet")
    pieces = []
    for r in range(rows):
        for c in range(max(1, bins // LANES)):
            start = r * bins + c * LANES
            pieces.append((r, c, start // LANES, start % LANES, min(bins, LANES)))
    return pieces


def _histogram_width(form: SelectForm) -> int:
    """The counts a row's histogram packet carries: the digit values, or the first round's window bins."""
    return max(2**form.bits, WINDOW_BINS[form.window_bits]) if form.window else 2**form.bits


def _histogram_packet(vrows: int, parts: int, form: SelectForm) -> tuple[int, int]:
    if form.wire == "pack16":
        return _packet_shape(vrows, _histogram_width(form) // 2)
    if form.row_sum == "before" and parts > 1:
        return SUBLANES, LANES
    return _packet_shape(vrows, _histogram_width(form))


def persistent_scratch(batch: int, local_tokens: int, page_tokens: int, group: int, form: SelectForm,
                       order_rows: int = 0) -> tuple:
    """The select's persistent VMEM, which peers write (:func:`persistent_names`):
    per histogram exchange stage an inbox ``[parity, slots, packet]`` and its
    received / sent DMA semaphores, with ``tile_parts`` the received semaphores of each part of the packet's
    tiles ``[round 0, gathered keys][part]``, with ``gather`` the gather inbox ``[1, group,
    packet]`` and its semaphores, then the tie inbox ``[1, group, packet]`` and
    its semaphores."""
    vrows, parts = dsa_decode.virtual_rows(batch)
    packet = _histogram_packet(vrows, parts, form)
    wires = []
    for slots, _ in _select_stages(form.exchange, group):
        wires += [pltpu.VMEM((2, slots, *packet), jnp.int32), pltpu.SemaphoreType.DMA((2, 2))]
    if form.tile_parts:
        wires += [pltpu.SemaphoreType.DMA((2, min(TILE_PARTS, packet[0] // SUBLANES)))]
    if order_rows and sorted_rows(order_rows):
        wires += [pltpu.SMEM((3, order_rows), jnp.int32)]  # sort_rows's order
    if form.gather:
        wires += [pltpu.VMEM((1, group, *_packet_shape(vrows, form.gather_width)), jnp.int32),
                  pltpu.SemaphoreType.DMA((2, 1))]
    tie_packet = _packet_shape(vrows, tie_pages(local_tokens, page_tokens))
    return (*wires, pltpu.VMEM((1, group, *tie_packet), jnp.int32), pltpu.SemaphoreType.DMA((2, 1)))


def persistent_names(form: SelectForm, group: int = mla_dcp.GROUP, order_rows: int = 0) -> tuple[str, ...]:
    """:func:`persistent_scratch`'s entries by name."""
    count = len(_select_stages(form.exchange, group))
    stages = {"flat": ("histogram",), "host": ("lane", "host"), "chip": ("chip", "chips")}[form.exchange][:count]
    names = []
    for stage in stages:
        names += [f"dsa select {stage} inbox", f"dsa select {stage} semaphores"]
    if form.tile_parts:
        names += ["dsa select tile semaphores"]
    if order_rows and sorted_rows(order_rows):
        names += ["dsa select order"]
    if form.gather:
        names += ["dsa select gather inbox", "dsa select gather semaphores"]
    return (*names, "dsa select tie inbox", "dsa select tie semaphores")


def sort_rows(order, position_ref, batch: int, sequence_rows: int):
    """Into SMEM ``order [3, batch]``: ``order[0, row]`` its slot (virtual
    row), ``order[1, slot]`` its row and ``order[2, slot]`` its position.
    Sequences (``sequence_rows`` consecutive rows) go in descending order of
    their first row's position, ties by row, each sequence's rows in order:
    the same on every member. Once a step, before the first MLA layer."""
    sequences = batch // sequence_rows

    @pl.loop(0, sequences)
    def rank(s):
        key = position_ref[s * sequence_rows]

        def ahead(t, count):
            other = position_ref[t * sequence_rows]
            return count + ((other > key) | ((other == key) & (t < s))).astype(jnp.int32)

        place = jax.lax.fori_loop(0, sequences, ahead, jnp.int32(0))
        for w in range(sequence_rows):
            row, slot = s * sequence_rows + w, place * sequence_rows + w
            order[0, row] = slot
            order[1, slot] = row
            order[2, slot] = position_ref[row]


def _key(raw):
    """The order-preserving int32 key of FP32 bits ``raw`` (signed order)."""
    return raw ^ (jax.lax.shift_right_arithmetic(raw, 31) & 0x7FFFFFFF)


def _score_key(score):
    """The select's int32 key of FP32 ``score``."""
    return _key(pltpu.bitcast(score, jnp.int32))


def _window_bin(key, bits):
    """``key``'s bin in the first round over the window of ``bits``-bit digits (the
    module docstring): monotonic in the key."""
    bins, negative, shift = WINDOW_BINS[bits], WINDOW_NEGATIVE[bits], WINDOW_SHIFT[bits]
    # Every bin edge is a multiple of 2^shift: the bins below the window's positive part, plus those in it.
    unit, low = jax.lax.shift_right_arithmetic(key, shift), WINDOW_LOW >> shift
    return jnp.clip(unit + low + negative + 1, 0, negative + 1) + jnp.clip(unit - low + 1, 0, bins - negative - 2)


def _seed_offsets(seed):
    """The per-row operands of :func:`_seeded_window_bin` from each row's seed key: the window blocks
    whose units give the lower and upper whole-block bins their indices, and the fine bins' first unit."""
    unit, half = WINDOW_SHIFT[8], SEED_FINE_BLOCKS // 2
    block = jax.lax.shift_right_arithmetic(seed, unit)
    return (block - (SEED_COARSE + 1 + half), block + half + 1,
            jnp.left_shift(block - half, unit - SEED_FINE_SHIFT))


def _seeded_window_bin(key, low, high, fine):
    """``key``'s bin in the first round of ``SelectForm.seeded`` (the module docstring), from its row's
    :func:`_seed_offsets`: monotonic in the key, bin edges multiples of 2^22 outside the fine bins. The
    clips run as FP32 min and max (int32 takes a compare and a select each): every operand is an integer
    below 2^15 in magnitude, exact in FP32, so the bin is the int32 one."""
    low, high, fine = (x.astype(jnp.float32) for x in (low, high, fine))
    block = jax.lax.shift_right_arithmetic(key, WINDOW_SHIFT[8]).astype(jnp.float32)
    unit = jax.lax.shift_right_arithmetic(key, SEED_FINE_SHIFT).astype(jnp.float32)
    return (jnp.clip(block - low, 0, SEED_COARSE + 1) + jnp.clip(unit - fine, 0, SEED_FINE_BINS)
            + jnp.clip(block - high, 0, SEED_COARSE)).astype(jnp.int32)


def _new_chosen(score, base, early, at):
    """Int32 ``[rows, 1]`` 0/1: whether each row's new token (FP32 ``score``)
    is selected, from its state planes ``BASE``, ``EARLY`` and ``AT``."""
    tau = base ^ INT32_MIN
    key = _score_key(score)
    chosen = (early != 0) | (key > tau) | ((key == tau) & (at == INDEX_TOPK))
    return jnp.max(chosen.astype(jnp.int32), axis=1, keepdims=True)


def _any_row(x):
    """Int32 0/1: whether any row of the lane-broadcast bools ``x`` is set, from their lane 0 after a fold
    over the rows (no cross-lane reduction)."""
    return jnp.max(x.astype(jnp.int32), axis=0, keepdims=True)[0, 0]


def _row_extreme(reduce, x, exact: bool):
    """``reduce`` (``jnp.max`` or ``jnp.min``) of int32 ``x`` over each row's lanes; ``exact``: every entry
    exact in FP32, reduced as FP32 (one cross-lane pass, where int32 lanes take two dependent ones)."""
    if not exact:
        return reduce(x, axis=1, keepdims=True)
    return reduce(x.astype(jnp.float32), axis=1, keepdims=True).astype(jnp.int32)


def _reaching_count(counts, in_bins, exact: bool):
    """Each row's smallest of its ``in_bins`` cumulative ``counts`` that reach ``INDEX_TOPK`` (``INT32_MAX``
    when none does), with ``exact`` (every count below 2^24) as :func:`_row_extreme`'s."""
    reaching = in_bins & (counts >= INDEX_TOPK)
    if not exact:
        return _row_extreme(jnp.min, jnp.where(reaching, counts, INT32_MAX), False)
    least = _row_extreme(jnp.min, jnp.where(reaching, counts, 2**24), True)
    return jnp.where(least == 2**24, INT32_MAX, least)


def _row_sum(x):
    return jnp.sum(x, axis=1, keepdims=True)


def _strict_lanes():
    """``[128, 128]`` BF16 ``i < j``: a 0/1 row times it counts the ones before
    each lane."""
    return (jax.lax.broadcasted_iota(jnp.int32, (LANES, LANES), 0)
            < jax.lax.broadcasted_iota(jnp.int32, (LANES, LANES), 1)).astype(jnp.bfloat16)


def _lane_exclusive(x):
    lane = jax.lax.broadcasted_iota(jnp.int32, x.shape, 1)
    total, step = x, 1
    while step < LANES:
        total = total + jnp.where(lane >= step, pltpu.roll(total, step, 1), 0)
        step *= 2
    return total - x


def _lane_suffix(x):
    lane = jax.lax.broadcasted_iota(jnp.int32, x.shape, 1)
    width, step = x.shape[1], 1
    while step < width:
        later = pltpu.roll(x, width - step, 1)
        x = x + jnp.where(lane + step < width, later, 0)
        step *= 2
    return x


def _lane_suffix_counts(x):
    """Each lane's sum of the counts (int32, 0 .. 2^24 - 1) in it and every later lane, as one MXU product:
    their three bytes, each exact in BF16 and each byte's sum (at most 255 a lane) exact in FP32, stacked
    against the lower-triangular ones."""
    rows, width = x.shape
    ones = (jax.lax.broadcasted_iota(jnp.int32, (width, width), 0)
            >= jax.lax.broadcasted_iota(jnp.int32, (width, width), 1)).astype(jnp.bfloat16)
    pieces = jnp.concatenate([jax.lax.shift_right_logical(x, 8 * i) & 255 for i in range(3)], axis=0)
    sums = jnp.dot(pieces.astype(jnp.bfloat16), ones, preferred_element_type=jnp.float32).astype(jnp.int32)
    return sum(jnp.left_shift(sums[i * rows:(i + 1) * rows], 8 * i) for i in range(3))


def _roll(x, shift, axis):
    shift %= x.shape[axis]
    return pltpu.roll(x, shift, axis) if shift else x


class _Candidates:
    """The ``SelectForm.compact`` planes of the state, read as keys."""

    def __init__(self, state):
        self.state = state

    def __getitem__(self, index):
        s, *rest = index
        return self.state[(STATE_PLANES + s, *rest)]


class _Keys:
    """The int32 keys held in the scores' FP32 ref, by value bitcasts (Pallas
    interpret mode does not read through a ref bitcast)."""

    def __init__(self, ref):
        self.ref = ref

    def __getitem__(self, index):
        return pltpu.bitcast(self.ref[index], jnp.int32)

    def __setitem__(self, index, value):
        self.ref[index] = pltpu.bitcast(value, jnp.float32)


@dataclasses.dataclass(frozen=True)
class SelectScratch:
    """One MLA layer's select buffers: the :func:`scratch_shapes` views, the
    :func:`scoped_scratch` SMEM and the :func:`persistent_scratch` refs
    (``wires``, in its order)."""

    mask: Any
    bounds: Any
    state: Any
    histogram: Any
    smem: Any
    wires: tuple
    order: Any = None  # sort_rows's order (persistent SMEM) when the call's rows are sorted
    words: Any = None  # with bit words: the words, summary and count views (mask None)
    summary: Any = None
    count: Any = None
    bounds_table: Any = None  # bounds_table's SMEM, persistent over the step's MLA layers


class TopkSelect:
    """The select of one MLA layer on this member, for ``batch`` rows of at
    most ``local_tokens`` local tokens at ``position_ref`` (SMEM).

    The member holds the global pages ``g % group == owner``; it is mesh rank
    ``base + member`` of a group of ``group`` consecutive ranks. ``form``
    (:class:`SelectForm`) is trace-time. ``skip``: the ``KernelConfig.dcp_skip``
    names; with ``index_select`` among them :meth:`run` is compiled, never run
    (timing only). ``scope(name)``: the context ``run`` runs in (default
    none). ``rounds_cap`` (timing only, a ``stop`` form): exactly this many
    rounds, the stop check computed but not obeyed, then every row taken as
    decided (no tie round, as after a real stop). ``seeds`` (``SelectForm.seeded``):
    ``(seeds_in, seeds_out)``, VMEM int32 ``[1, 128]``, lane ``r`` the seed key of row ``r`` of the
    layer's rows (pass ``g``'s rows from lane ``g batch``), and where :meth:`run` leaves each row's
    threshold key (a row of at most ``INDEX_TOPK`` tokens keeps its seed). ``pass_index``: this
    call's pass of the layer's rows (``SelectForm.carry``: pass 0 starts at parity 0, a later one
    where the pass before ended). ``layer``: the MLA layer (traced), with ``SelectScratch.bounds_table`` (layer 0
    builds it for the step). The caller runs :meth:`run`
    only in steps that score (``dsa_decode.scores_needed``), on every member
    alike."""

    def __init__(self, scratch: SelectScratch, *, batch: int, local_tokens: int, position_ref, owner, member, base,
                 group: int, page_tokens: int, form: SelectForm, skip: tuple[str, ...] = (), scope: Any = None,
                 rounds_cap: int = 0, seeds: tuple | None = None, pass_index: int = 0, layer=None):
        self.s, self.batch, self.position_ref, self.form = scratch, batch, position_ref, form
        self.owner, self.member, self.base, self.group, self.page_tokens = owner, member, base, group, page_tokens
        self.vrows, self.parts = dsa_decode.virtual_rows(batch)
        self.planes = dsa_decode.score_shape(local_tokens, batch)[0]
        self.part_tokens = self.planes * LANES
        self.words = -(-self.planes // 4)
        self.blocks = self.vrows // SUBLANES
        if self.blocks > MAX_BLOCKS:
            raise ValueError(f"select: {self.vrows} virtual rows exceed the scalars' block bounds")
        self.pass_index = pass_index
        self.bins = 2**form.bits
        self.width = _histogram_width(form)  # the packet's counts a row (the window round's bins with a window)
        self.bin_lanes = max(self.bins, LANES)
        # Digit values per pass over the keys (packed: four per counter).
        self.chunk = min(self.bins, BIN_CHUNK * (4 if form.histogram == "packed" else 1))
        lane_rows = page_tokens // LANES
        if page_tokens % LANES or lane_rows & (lane_rows - 1):
            raise ValueError(f"select: {page_tokens}-token pages must be a power-of-two number of lane rows")
        self.page_shift = lane_rows.bit_length() - 1
        self.tie_width = tie_pages(local_tokens, page_tokens)
        self.stages = _select_stages(form.exchange, group)
        if scratch.wires:
            # Each stage's inbox, the gather inbox, then the tie inbox, each followed by its semaphores; a sorted
            # call's order is no inbox.
            wires = [wire for wire in scratch.wires if wire is not scratch.order]
            if form.tile_parts:  # the tiles' semaphores follow the stages' wires
                first = 2 * len(self.stages)
                self.tile_sems, wires = wires[first], wires[:first] + wires[first + 1:]
            held = [inbox.shape[1] for inbox in wires[::2]]
            wanted = [slots for slots, _ in self.stages] + ([group] if form.gather else []) + [group]
            if len(wires) != 2 * len(wanted) or held != wanted:
                raise ValueError(f"select: inboxes of {held} members' slots, not {wanted} for a group of {group}")
            self.gather_wires = tuple(wires[-4:-2]) if form.gather else ()
        self.gather_packet = _packet_shape(self.vrows, form.gather_width) if form.gather else None
        if form.gather and self.parts > 1:
            raise ValueError(f"select: gathered keys resolve whole rows, not {self.parts} virtual rows a row")
        if form.gather and max(group * form.gather_keys, form.gather + 1) > 256:
            raise ValueError(f"select: {group} members' gathered counts must stay exact in BF16 (_lane_group_sums)")
        # At eight rows and more a row is one virtual row: there is nothing to sum.
        self.sum_first = form.row_sum == "before" and self.parts > 1
        self.pieces = _row_pieces(self.vrows // self.parts, self.bins) if self.sum_first else []
        self.hist_packet = _histogram_packet(self.vrows, self.parts, form)
        if form.histogram == "packed" and group * self.parts * self.part_tokens >= 2**24:
            raise ValueError(f"select: a row's counts over {group} members must stay below 2^24 (_lane_suffix_counts)")
        self.pack16 = form.wire == "pack16"
        if self.pack16 and self.part_tokens >= 2**16:
            raise ValueError(f"select: 16-bit counts need fewer than 2^16 local tokens a virtual row, not "
                             f"{self.part_tokens} (select_form)")
        self.tie_packet = _packet_shape(self.vrows, self.tie_width)
        self.scope = scope or (lambda name: contextlib.nullcontext())
        self.runs = position_ref[0] < 0 if "index_select" in skip else None
        # Hook k runs once, while step k's first exchange is in flight (k < form.sure_rounds): round k's, or the
        # gathered keys' alone before it (_alone_first).
        self.round_hooks = ()
        if rounds_cap and (form.stop == "off" or not form.first_stop < rounds_cap <= form.rounds):
            raise ValueError(f"select: a rounds cap of {rounds_cap} needs a stop form whose checks reach it, not {form}")
        self.rounds_cap = rounds_cap
        if (seeds is not None) != form.seeded:
            raise ValueError(f"select: seeds go with a seeded form, not {form}")
        if form.seeded and (self.parts != 1 or self.vrows > LANES):
            raise ValueError(f"select: a seeded window takes one virtual row a row, at most {LANES} rows "
                             f"of seeds, not {self.vrows}")
        self.seeds = seeds
        self.seed_lane = pass_index * batch  # lane of this pass's first row's seed
        if form.seeded and self.seed_lane + self.vrows > LANES:
            raise ValueError(f"select: pass {pass_index}'s seeds pass the seeds' {LANES} lanes")
        self.word_mode = scratch.words is not None
        if self.word_mode and self.parts != 1:
            raise ValueError("select: bit words need one virtual row a row")
        if form.mark_bound and self.parts != 1:
            raise ValueError("select: a mark bound needs one virtual row a row")
        if scratch.bounds_table is not None and (self.parts != 1 or pass_index or form.carry or layer is None):
            raise ValueError("select: a bounds table takes one pass of one virtual row a row and its MLA layer")
        self.layer = layer
        if form.tile_parts and not (scratch.wires and self.pack16 and self.width < LANES and len(self.stages) == 1
                                    and not rounds_cap
                                    and self.gather_packet == self.hist_packet
                                    and self.hist_packet[0] % SUBLANES == 0
                                    and all(tiles & (tiles - 1) == 0 for _, _, tiles in self._parts())):
            raise ValueError(f"select: tile parts need the inboxes, one stage's 16-bit counts and gathered keys in "
                             f"packets of whole 8-row tiles, not {self.hist_packet} and {self.gather_packet}")

    def run(self, scores) -> None:
        """Select every row from ``scores`` (the scorer's FP32 ``[planes, V,
        128]`` ref, int32 keys after) into the mask words and the state."""
        if scores.shape != (self.planes, self.vrows, LANES):
            raise ValueError(f"select: scores {scores.shape}, expected {(self.planes, self.vrows, LANES)}")
        with self.scope("index_select"):
            if self.runs is None:
                self._run(scores)
            else:
                pl.when(self.runs)(lambda: self._run(scores))

    def _state(self, plane):
        return self.s.state.at[plane]

    def _parts(self):
        """``SelectForm.tile_parts``' parts, ``(index, first tile, tiles)``: ``TILE_PARTS`` runs of the packet's
        8-row tiles, an earlier one no smaller."""
        tiles = self.hist_packet[0] // SUBLANES
        count = min(TILE_PARTS, tiles)
        edges = [-(-p * tiles // count) for p in range(count + 1)]
        return [(p, edges[p], edges[p + 1] - edges[p]) for p in range(count)]

    def _part_blocks(self, part):
        """The 8-row blocks of ``part``'s tiles in its packet rows' order: row block ``f`` of the packet rows
        (:meth:`_pack`) puts block ``f T + t`` in tile ``t`` of ``T``."""
        _, first, tiles = part
        rows = self.hist_packet[0]
        return [f * (rows // SUBLANES) + first + k for f in range(self.vrows // rows) for k in range(tiles)]

    def _part_block(self, part, i):
        """:meth:`_part_blocks`' ``i``-th (traced ``i``; a part's tiles are a power of two)."""
        _, first, tiles = part
        shift = tiles.bit_length() - 1
        return jax.lax.shift_right_logical(i, shift) * (self.hist_packet[0] // SUBLANES) + first + (i & (tiles - 1))

    def _part_rows(self, part):
        """``part``'s rows of a packet."""
        _, first, tiles = part
        return pl.ds(first * SUBLANES, tiles * SUBLANES)

    @staticmethod
    def _block_rows(b):
        return pl.ds(b * SUBLANES if isinstance(b, int) else pl.multiple_of(b * SUBLANES, SUBLANES), SUBLANES)

    def _get_rows(self, ref, blocks):
        """``ref``'s rows of the 8-row ``blocks``, stacked; every row with ``blocks`` None."""
        if blocks is None:
            return ref[...]
        return jnp.concatenate([ref[self._block_rows(b), :] for b in blocks], axis=0)

    def _set_rows(self, ref, blocks, value):
        if blocks is None:
            ref[...] = value
            return
        for i, b in enumerate(blocks):
            ref[self._block_rows(b), :] = value[i * SUBLANES:(i + 1) * SUBLANES]

    def _seed_rows(self, first, rows):
        """Int32 ``[rows, 128]``: the seeds of virtual rows ``first ..`` (traced ``first``), lane-broadcast."""
        shape = (rows, LANES)
        lane, sub = (jax.lax.broadcasted_iota(jnp.int32, shape, axis) for axis in (1, 0))
        seeds = jnp.broadcast_to(self.seeds[0][...], shape)
        return jnp.broadcast_to(_row_sum(jnp.where(lane == self.seed_lane + first + sub, seeds, 0)), shape)

    def _store_seeds(self):
        """Each row's threshold key into its lane of the seeds out; a row of at most ``INDEX_TOPK``
        tokens keeps its seed, and a later pass every earlier pass's lanes."""
        shape = (self.vrows, LANES)
        lane, sub = (jax.lax.broadcasted_iota(jnp.int32, shape, axis) for axis in (1, 0))
        mine = lane == self.seed_lane + sub
        tau = jnp.sum(jnp.where(mine, self._state(BASE)[...] ^ INT32_MIN, 0), axis=0, keepdims=True)
        late = jnp.sum(jnp.where(mine & (self._early(self._state(EARLY)[...]) == 0), 1, 0), axis=0, keepdims=True)
        seeds_in, seeds_out = self.seeds
        seeds_out[...] = jnp.where(late != 0, tau, (seeds_out if self.pass_index else seeds_in)[...])

    def _bounds(self):
        """Each virtual row's bound and early flag (a rolled loop over 8-row
        blocks, each block's from its rows' positions as one tile) and the
        call's and each block's largest plane bound; with a bounds table, from it."""
        if self.s.bounds_table is not None:
            pl.when(jnp.asarray(self.layer) == 0)(self._build_bounds_table)
            self._bounds_from_table()
            return
        s, g, part = self.s, self.parts, self.part_tokens
        s.smem[0] = 0
        sub = jax.lax.broadcasted_iota(jnp.int32, (SUBLANES, LANES), 0)

        @pl.loop(0, self.blocks)
        def block(b):
            row = b * (SUBLANES // g) + sub // g
            position = jnp.zeros((SUBLANES, LANES), jnp.int32)
            for first in range(0, SUBLANES, g):  # a row's virtual rows first .. first + g
                held = self.position_ref[jnp.minimum(b * (SUBLANES // g) + first // g, self.batch - 1)]
                position = jnp.where(sub // g == first // g, held, position)
            sparse = (row < self.batch) & (position + 1 > INDEX_TOPK)  # padding rows never need ties
            length = jnp.where(sparse, dsa_decode.local_length(position, self.owner, self.page_tokens, self.group), 0)
            tile = pl.ds(pl.multiple_of(SUBLANES * b, SUBLANES), SUBLANES)
            s.bounds[tile, :] = jnp.clip(length - sub % g * part, 0, part)
            flags = jnp.logical_not(sparse).astype(jnp.int32)
            if self.form.mark_bound:
                # Bit 1: this member holds the sparse row's new token (local token L - 1), which its marking leaves out.
                holds = sparse & (position // self.page_tokens % self.group == self.owner)
                flags = flags | (holds.astype(jnp.int32) << 1)
            self._state(EARLY)[tile, :] = flags
            planes = jnp.max((jnp.minimum(length, part) + LANES - 1) // LANES)
            s.smem[BLOCK_PLANES + b] = planes
            s.smem[0] = jnp.maximum(s.smem[0], planes)

    def _build_bounds_table(self):
        """:func:`bounds_table` from the positions, in scalars: each row's bound, flags and plane bound as
        :meth:`_bounds` takes them (one virtual row a row)."""
        table, part = self.s.bounds_table, self.part_tokens
        table[MAX_BLOCKS] = 0

        @pl.loop(0, self.blocks)
        def block(b):
            planes = jnp.int32(0)
            for r in range(SUBLANES):
                row = b * SUBLANES + r
                position = self.position_ref[jnp.minimum(row, self.batch - 1)]
                sparse = (row < self.batch) & (position + 1 > INDEX_TOPK)  # padding rows never need ties
                length = jnp.where(sparse, dsa_decode.local_length(position, self.owner, self.page_tokens,
                                                                   self.group), 0)
                flags = jnp.logical_not(sparse).astype(jnp.int32)
                if self.form.mark_bound:
                    page = mla_dcp.div_mod(position, self.page_tokens)[0]
                    holds = sparse & (mla_dcp.div_mod(page, self.group)[1] == self.owner)
                    flags = flags | (holds.astype(jnp.int32) << 1)
                table[BOUND_ROWS + row] = jnp.clip(length, 0, part) | (flags << BOUND_FLAG_SHIFT)
                planes = jnp.maximum(planes, mla_dcp.div_mod(jnp.minimum(length, part) + LANES - 1, LANES)[0])
            table[b] = planes
            table[MAX_BLOCKS] = jnp.maximum(table[MAX_BLOCKS], planes)

    def _bounds_from_table(self):
        """Each row's bound and early flag tiles from :func:`bounds_table`'s words."""
        table = self.s.bounds_table
        sub = jax.lax.broadcasted_iota(jnp.int32, (SUBLANES, LANES), 0)

        @pl.loop(0, self.blocks)
        def block(b):
            words = [table[BOUND_ROWS + b * SUBLANES + r] for r in range(SUBLANES)]
            word = functools.reduce(lambda out, r: jnp.where(sub == r, words[r], out), range(SUBLANES - 1),
                                    jnp.broadcast_to(words[-1], sub.shape))
            tile = pl.ds(pl.multiple_of(SUBLANES * b, SUBLANES), SUBLANES)
            self.s.bounds[tile, :] = word & ((1 << BOUND_FLAG_SHIFT) - 1)
            self._state(EARLY)[tile, :] = jax.lax.shift_right_logical(word, BOUND_FLAG_SHIFT)

    def _call_planes(self):
        """The call's largest plane bound."""
        return self.s.smem[0] if self.s.bounds_table is None else self.s.bounds_table[MAX_BLOCKS]

    def _pack(self, x, width, shape, blocks=None):
        """``x``'s row blocks of ``shape[0]`` rows side by side in ``width``-lane runs: ``blocks`` of them (default
        every virtual row's)."""
        if width >= LANES:
            return x
        block = shape[0]
        packet = x[:block]
        for f in range(1, blocks or self.vrows // block):
            packet = packet + pltpu.roll(x[f * block:(f + 1) * block], f * width, 1)
        return packet

    def _unpack(self, packet, width, shape):
        if width >= LANES:
            return packet
        block = shape[0]
        keep = jax.lax.broadcasted_iota(jnp.int32, packet.shape, 1) < width
        parts = [jnp.where(keep, pltpu.roll(packet, (LANES - f * width) % LANES, 1), 0)
                 for f in range(self.vrows // block)]
        return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=0)

    def _pack_halves(self, x, half, shape, blocks=None):
        """:meth:`_pack` of each row's counts ``d | d + half << 16`` in lane ``d`` (``d < half``, every count below
        2^16), each row block's two halves rolled straight to their places: one lane roll deep."""
        block = shape[0]
        lane = jax.lax.broadcasted_iota(jnp.int32, shape, 1)
        packet = jnp.zeros(shape, jnp.int32)
        for f in range(blocks or self.vrows // block):
            part = x[f * block:(f + 1) * block]
            words = _roll(part, f * half, 1) | jnp.left_shift(_roll(part, f * half - half, 1), 16)
            packet = jnp.where((lane >= f * half) & (lane < (f + 1) * half), words, packet)
        return packet

    def _unpack_halves(self, low, high, half, shape, blocks=None):
        """:meth:`_pack_halves`' inverse on the summed ``low`` and ``high`` halves: each row's counts ``d`` and
        ``d + half`` in lanes ``d`` and ``d + half``, each row block's rolled straight from the packet: one lane
        roll deep."""
        block = shape[0]
        lane = jax.lax.broadcasted_iota(jnp.int32, shape, 1)
        parts = [jnp.where(lane < half, _roll(low, -f * half, 1), 0)
                 + jnp.where((lane >= half) & (lane < 2 * half), _roll(high, half - f * half, 1), 0)
                 for f in range(blocks or self.vrows // block)]
        return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=0)

    def _to_row_packet(self, local):
        """Each row's counts, summed on all its virtual rows of ``local [8,
        bin_lanes]``, from its first one into its place in the packet."""
        sub = jax.lax.broadcasted_iota(jnp.int32, (SUBLANES, LANES), 0)
        lane = jax.lax.broadcasted_iota(jnp.int32, (SUBLANES, LANES), 1)
        packet = jnp.zeros((SUBLANES, LANES), jnp.int32)
        for r, c, s, offset, width in self.pieces:
            piece = local[:, c * LANES:(c + 1) * LANES]
            if width < LANES:
                piece = jnp.where(lane < width, piece, 0)
            piece = _roll(_roll(piece, s - r * self.parts, 0), offset, 1)
            packet = packet + jnp.where(sub == s, piece, 0)
        return packet

    def _from_row_packet(self, packet):
        """The summed packet's counts of each row, on all its virtual rows."""
        sub = jax.lax.broadcasted_iota(jnp.int32, (SUBLANES, LANES), 0)
        lane = jax.lax.broadcasted_iota(jnp.int32, (SUBLANES, LANES), 1)
        chunks = [jnp.zeros((SUBLANES, LANES), jnp.int32)] * (self.bin_lanes // LANES)
        for r, c, s, offset, width in self.pieces:
            piece = _roll(_roll(packet, r * self.parts - s, 0), -offset, 1)
            if width < LANES:
                piece = jnp.where(lane < width, piece, 0)
            chunks[c] = jnp.where(sub == r * self.parts, piece, chunks[c])
        # Each row's counts sit on its first virtual row: the group sum copies them.
        chunks = [_group_sum(x, self.parts) for x in chunks]
        return chunks[0] if len(chunks) == 1 else jnp.concatenate(chunks, axis=1)

    def plane_bits(self, s, block):
        """Int32 ``[8, 128]`` 0/1: plane ``s``'s selection of the virtual rows
        ``block`` (``s`` below the block's plane bound, traced)."""
        if self.word_mode:
            return jax.lax.shift_right_logical(self.s.words[s // 32, block, :], s % 32) & 1
        return jax.lax.shift_right_logical(self.s.mask[s // 4, block, :], 8 * (s % 4)) & 255

    def plane_tile(self, t, block):
        """The selection tile ``t`` of the virtual rows ``block`` (traced ``t``): planes ``32 t ..`` as bits (bit
        words), else planes ``4 t ..`` as bytes."""
        return (self.s.words if self.word_mode else self.s.mask)[t, block, :]

    def _block_planes(self, b):
        """8-row block ``b``'s largest plane bound (traced ``b``)."""
        return self.s.smem[BLOCK_PLANES + b] if self.s.bounds_table is None else self.s.bounds_table[b]

    def _plane_loop(self, lo, hi, step, carry, unroll=None):
        """``step`` over key planes ``lo .. hi`` (traced): ``form.unroll``
        (or ``unroll``) planes a trip, then a tail of the remaining ones a trip."""
        unroll = unroll or self.form.unroll
        trips = jnp.maximum(hi - lo, 0) // unroll  # a short block's later span has lo > hi: no planes

        def trip(i, carry):
            first = lo + unroll * i
            for u in range(unroll):
                carry = step(first + u, carry)
            return carry

        carry = jax.lax.fori_loop(0, trips, trip, carry)
        return jax.lax.fori_loop(lo + unroll * trips, hi, step, carry)

    def _count_pass(self, keys, shift):
        """Counts at or above each of the round's digit thresholds, per
        virtual row, over its 8-row block's planes of ``keys``."""
        hist, base_ref, chunk = self.s.histogram, self._state(BASE), self.chunk
        bin_lane = jax.lax.broadcasted_iota(jnp.int32, (SUBLANES, self.bin_lanes), 1)

        def per_chunk(c, _):
            def per_block(b, _):
                block = pl.ds(pl.multiple_of(SUBLANES * b, SUBLANES), SUBLANES)
                base = base_ref[block, :]
                thresholds = [(base | ((c * chunk + d) << shift)) ^ INT32_MIN for d in range(chunk)]

                def step(s, acc):
                    x = keys[s, block, :]
                    return tuple(a + (x >= t).astype(jnp.int32) for a, t in zip(acc, thresholds))

                zero = jnp.zeros((SUBLANES, LANES), jnp.int32)
                acc = jax.lax.fori_loop(0, self._block_planes(b), step, (zero,) * chunk)
                h = hist[block, :]
                for d in range(chunk):
                    h = jnp.where(bin_lane == c * chunk + d, _row_sum(acc[d]), h)
                hist[block, :] = h

            jax.lax.fori_loop(0, self.vrows // SUBLANES, per_block, None)

        jax.lax.fori_loop(0, self.bins // chunk, per_chunk, None)

    def _packed_pass(self, keys, shift, window=False, slots=0):
        """Counts of each digit value (not cumulative) among the keys of the
        round's prefix, as four 8-bit counters per int32 lane, one
        compare-and-add per key and four digit values."""
        if self.form.unroll > 1:
            return self._packed_pass_unrolled(keys, shift, window, slots)
        hist, base_ref, chunk = self.s.histogram, self._state(BASE), self.chunk
        bin_lane = jax.lax.broadcasted_iota(jnp.int32, (SUBLANES, self.bin_lanes), 1)
        spans = -(-self.planes // FIELD_PLANES)
        span = -(-self.planes // spans)

        def per_chunk(c, _):
            def per_block(b, _):
                block = pl.ds(pl.multiple_of(SUBLANES * b, SUBLANES), SUBLANES)
                base = base_ref[block, :] ^ INT32_MIN
                planes = self._block_planes(b)
                first = c * chunk // 4
                targets = [first + g for g in range(chunk // 4)]
                mine = (bin_lane >= c * chunk) & (bin_lane < (c + 1) * chunk)

                def per_span(p, h):
                    def step(s, acc):
                        # Keys outside the prefix give digits >= 2^b (or < 0).
                        digit = jax.lax.shift_right_logical(keys[s, block, :] - base, shift)
                        group = jax.lax.shift_right_logical(digit, 2)
                        one = jnp.left_shift(1, (digit & 3) << 3)
                        return tuple(a + jnp.where(group == t, one, 0) for a, t in zip(acc, targets))

                    zero = jnp.zeros((SUBLANES, LANES), jnp.int32)
                    acc = jax.lax.fori_loop(p * span, jnp.minimum((p + 1) * span, planes), step,
                                            (zero,) * (chunk // 4))
                    for g in range(chunk // 4):
                        for f in range(4):
                            field = jax.lax.shift_right_logical(acc[g], 8 * f) & 255
                            h = jnp.where(bin_lane == c * chunk + 4 * g + f, h + _row_sum(field), h)
                    return h

                h = jnp.where(mine, 0, hist[block, :])
                hist[block, :] = jax.lax.fori_loop(0, spans, per_span, h)

            jax.lax.fori_loop(0, self.vrows // SUBLANES, per_block, None)

        jax.lax.fori_loop(0, self.bins // chunk, per_chunk, None)

    def _packed_pass_unrolled(self, keys, shift, window=False, slots=0, part=None):
        """:meth:`_packed_pass` with its targets and shift as vectors made once a
        block (no scalar broadcast a plane), the planes counted in eight 4-bit
        counters a word (half the words, so half the compare-and-adds a plane),
        ``NIBBLE_PLANES`` planes a trip (the rest ``form.unroll`` a trip), whose
        even and odd fields are then added to the 8-bit counters, and each 8-bit
        counter word's four fields folded into two 16-bit lane pairs before the
        row sums (a span's field is at most 255 a lane, so a pair's 128-lane sum
        is at most 32640 in each half: exact). The first round
        over the window is the first pass over the scores: it also turns them into
        keys in place (:meth:`_run`). ``part``: only that part's blocks (:meth:`_part_blocks`), the seeds'
        plane already written."""
        hist, base_ref = self.s.histogram, self._state(BASE)
        chunk = WINDOW_BINS[self.form.window_bits] if window else self.chunk
        bin_lane = jax.lax.broadcasted_iota(jnp.int32, (SUBLANES, self.bin_lanes), 1)
        spans = 1 if slots else -(-self.planes // FIELD_PLANES)
        span = slots or -(-self.planes // spans)
        tile = (SUBLANES, LANES)
        if window and self.form.seeded:
            # Every row's seed, lane-broadcast, in one go (each a cross-lane reduction) rather than a block's at
            # a time inside the block loop: into the gather packet's rows, written only after this round.
            seeds = self._state(STATE_PLANES + self.form.compact)
            if part is None:
                seeds[...] = self._seed_rows(0, self.vrows)

        def per_chunk(c, _):
            def per_block(i, _):
                b = i if part is None else self._part_block(part, i)
                block = pl.ds(pl.multiple_of(SUBLANES * b, SUBLANES), SUBLANES)
                base = base_ref[block, :] ^ INT32_MIN
                planes = self.s.smem[CANDIDATE_PLANES_SLOT] if slots else self._block_planes(b)
                first = c * chunk // 8
                if self.form.window and not window:
                    left = self._state(OFFSET)[block, :]
                    shifts = jnp.maximum(left - self.form.bits, 0)
                    limit = jnp.left_shift(1, left - shifts)
                elif not window:
                    shifts = jnp.full(tile, shift, jnp.int32)
                else:
                    # Plane s's lane l is in bounds while s LANES < bound - l: one compare a plane.
                    limit = self.s.bounds[block, :] - jax.lax.broadcasted_iota(jnp.int32, tile, 1)
                    if self.form.seeded:
                        offsets = tuple(x.astype(jnp.float32) for x in _seed_offsets(seeds[block, :]))
                targets = [jnp.full(tile, first + g, jnp.int32) for g in range(chunk // 8)]
                mine = (bin_lane >= c * chunk) & (bin_lane < (c + 1) * chunk)

                def per_span(p, h):
                    def step(s, acc):
                        # Keys outside the prefix give digits >= 2^b (or < 0).
                        if window:
                            key = jnp.where(s * LANES < limit, _score_key(keys.ref[s, block, :]), INT32_MIN)
                            keys[s, block, :] = key
                            digit = (_seeded_window_bin(key, *offsets) if self.form.seeded
                                     else _window_bin(key, self.form.window_bits))
                        else:
                            digit = jax.lax.shift_right_logical(keys[s, block, :] - base, shifts)
                            if self.form.window and WINDOW_SHIFT[self.form.window_bits] % self.form.bits:
                                digit = jnp.where(digit < limit, digit, self.bins)
                        group = jax.lax.shift_right_logical(digit, 3)
                        one = jnp.left_shift(1, (digit & 7) << 2)
                        return tuple(a + jnp.where(group == t, one, 0) for a, t in zip(acc, targets))

                    zero = jnp.zeros(tile, jnp.int32)
                    lo, hi = p * span, jnp.minimum((p + 1) * span, planes)

                    def widen(acc, nibbles):
                        # Word 2 g's field f counts value 8 g + 2 f of the chunk, word 2 g + 1's 8 g + 2 f + 1.
                        fields = [(word, jax.lax.shift_right_logical(word, 4)) for word in nibbles]
                        return tuple(a + (n & 0x0F0F0F0F) for a, n in zip(acc, sum(fields, ())))

                    def run(q, acc):
                        nibbles = (zero,) * (chunk // 8)
                        for u in range(NIBBLE_PLANES):
                            nibbles = step(lo + q * NIBBLE_PLANES + u, nibbles)
                        return widen(acc, nibbles)

                    runs = jnp.maximum(hi - lo, 0) // NIBBLE_PLANES
                    acc = jax.lax.fori_loop(0, runs, run, (zero,) * (chunk // 4))
                    acc = widen(acc, self._plane_loop(lo + runs * NIBBLE_PLANES, hi, step, (zero,) * (chunk // 8)))
                    for g in range(chunk // 4):
                        even = _row_sum(acc[g] & 0x00FF00FF)
                        odd = _row_sum(jax.lax.shift_right_logical(acc[g], 8) & 0x00FF00FF)
                        fields = (even & 0xFFFF, odd & 0xFFFF, jax.lax.shift_right_logical(even, 16),
                                  jax.lax.shift_right_logical(odd, 16))
                        for f in range(4):
                            value = c * chunk + 8 * (g // 2) + 2 * f + g % 2
                            h = jnp.where(bin_lane == value, h + fields[f], h)
                    return h

                h = jnp.where(mine, 0, hist[block, :])
                hist[block, :] = jax.lax.fori_loop(0, spans, per_span, h)

            jax.lax.fori_loop(0, self.vrows // SUBLANES if part is None else len(self._part_blocks(part)),
                              per_block, None)

        jax.lax.fori_loop(0, 1 if window else self.bins // chunk, per_chunk, None)

    def _round_wires(self):
        return [(self.s.wires[2 * i], self.s.wires[2 * i + 1]) for i in range(len(self.stages))]

    def _round(self, j, keys, start=None):
        """Round ``j``: count, exchange (parity :meth:`_parity` from ``start``) and decide the digit."""
        bits, g = self.form.bits, self.parts
        base_ref, upper_ref, at_ref = self._state(BASE), self._state(UPPER), self._state(AT)
        shift = 32 - bits * (j + 1)
        first_here = not self.form.tile_parts  # else round 0 ran in parts (_first_round_in_parts)
        if self.form.window:
            if first_here:
                pl.when(j == 0)(lambda: self._packed_pass(keys, None, True))
            if self.form.compact:
                full = self.s.smem[COMPACT_SLOT] != 0
                pl.when((j > 0) & full)(lambda: self._packed_pass(keys, None))
                pl.when((j > 0) & jnp.logical_not(full))(
                    lambda: self._packed_pass(_Candidates(self.s.state), None, slots=self.form.compact))
            else:
                pl.when(j > 0)(lambda: self._packed_pass(keys, None))
        elif self.form.histogram == "packed":
            self._packed_pass(keys, shift)
        else:
            self._count_pass(keys, shift)
        hist = self.s.histogram[...]
        if self.form.window and self.bins < self.width:
            # The later rounds count only the digit values' lanes: the window round's other bins are stale.
            lane = jax.lax.broadcasted_iota(jnp.int32, hist.shape, 1)
            hist = jnp.where((lane < self.bins) | (j == 0), hist, 0)
        unpack = None
        half = self.width // 2
        if self.pack16 and self.width < LANES:
            # Every member's count is below 2^16: bins d and d + half share lane d, the words packed as the
            # int32 counts are. The receiver sums the halves apart (a sum over members may pass 2^16).
            packet = self._pack_halves(hist, half, self.hist_packet)

            def unpack(words):
                return jnp.concatenate([words & 0xFFFF, jax.lax.shift_right_logical(words, 16)], axis=0)
        elif self.pack16:
            # Every member's count is below 2^16: digit values d and d + 128 share lane d.
            half = self.bins // 2
            if self.form.exchange == "chip" and self.part_tokens >= 2**15:
                # A pair's sum must stay below 2^16. Clamped counts decide the same: a count at the
                # clamp already reaches the top-k.
                assert INDEX_TOPK <= 2**15 - 1
                hist = jnp.minimum(hist, 2**15 - 1)
            packet = hist[:, :half] | jnp.left_shift(hist[:, half:self.bins], 16)

            def unpack(words):
                return jnp.concatenate([words & 0xFFFF, jax.lax.shift_right_logical(words, 16)], axis=1)
        else:
            packet = self._to_row_packet(_group_sum(hist, g)) if self.sum_first else self._pack(
                hist, self.width, self.hist_packet)
        wires = self._round_wires()
        member = self.member
        # This parity's slot was last sent from two rounds ago: those sends must be done before it is rewritten.
        parity = self._parity(j, start)
        pl.when(j >= 2)(lambda: _wait_sent(self.stages, wires, parity))
        # With seeds the gathered keys go before the round's counts (_gather_alone).
        gather_here = self.form.gather and not self.form.seeded
        hooks, gather = self.round_hooks if first_here else (), (j == self.form.gather_round) if gather_here else None

        def during():
            for k, hook in enumerate(hooks):
                pl.when((j == k) & jnp.logical_not(self._alone_first(j)))(hook)
            if gather is not None:
                pl.when(gather)(self._send_gather)

        total, _ = _exchange_sum(member, self.stages, wires, packet, parity, False,
                                 lambda slots, stride: (member // stride) % slots, self.base, wait_sent=False,
                                 unpack=unpack, during=None if not hooks and gather is None else during,
                                 far_first=self.form.window)
        if gather is not None:
            # The rows it resolves keep their state through this round's digit decision.
            pl.when(gather)(self._take_gather)
        if self.sum_first:
            counts = self._from_row_packet(total)
        elif self.pack16 and self.width < LANES:
            counts = self._unpack_halves(*jnp.split(total, 2, axis=0), half, self.hist_packet)
        elif self.pack16:
            counts = total
        else:
            counts = self._unpack(total, self.width, self.hist_packet)
            if g > 1:
                counts = _group_sum(counts, g)
        in_bins = jax.lax.broadcasted_iota(jnp.int32, counts.shape, 1) < self.width
        if self.form.histogram == "packed":
            # Cumulative from the top, plus the keys above the prefix.
            counts = jnp.where(in_bins, _lane_suffix_counts(counts) + upper_ref[...][:, :1], 0)
        shape = (self.vrows, LANES)
        reach = _row_sum(jnp.where(in_bins & (counts >= INDEX_TOPK), 1, 0))
        # Packed counts stay below 2^24 (checked in __init__): exact in FP32.
        exact = self.form.histogram == "packed"
        below = _row_extreme(jnp.max, jnp.where(in_bins & (counts < INDEX_TOPK), counts, -1), exact)
        below = jnp.broadcast_to(below, shape)
        if self.form.window:
            at = _reaching_count(counts, in_bins, exact)
            self._decide_window(j, jnp.broadcast_to(reach - 1, shape), below, jnp.broadcast_to(at, shape))
            if self.form.compact and first_here:
                pl.when(j == 0)(lambda: self._compact(keys))
            if self.form.seeded and first_here:
                pl.when(j == 0)(self._flag_fine)
            return
        upper_ref[...] = jnp.where(below >= 0, below, upper_ref[...])
        base_ref[...] = base_ref[...] | ((reach - 1) << shift)
        # The chosen digit's count: after the last round, count(>= tau).
        at = _reaching_count(counts, in_bins, exact)
        at_ref[...] = jnp.broadcast_to(at, shape)

    def _first_round_in_parts(self, keys):
        """Round 0 and the gathered keys after it in runs of the packet's tiles (``SelectForm.tile_parts``; the
        module docstring), the round hooks under the two exchanges: the state round 0 then the gathered keys alone
        leave, ``GATHER_SLOT`` ``GATHERED_EARLY``, or ``GATHERED_ALONE`` with the stop when they decide every row."""
        (inbox, sems), = self._round_wires()
        member, half, blocks = self.member, self.width // 2, self.vrows // self.hist_packet[0]
        self._state(STATE_PLANES + self.form.compact)[...] = self._seed_rows(0, self.vrows)
        for part in self._parts():
            self._packed_pass_unrolled(keys, None, True, part=part)
            rows = self._part_rows(part)
            inbox[0, member, rows] = self._pack_halves(self._get_rows(self.s.histogram, self._part_blocks(part)),
                                                       half, (part[2] * SUBLANES, LANES), blocks)
            mine = inbox.at[0, member, rows]
            for offset in range(self.group - 1, 0, -1):  # the farthest peers first, as _round's window
                peer = member ^ offset
                pltpu.make_async_remote_copy(
                    mine, mine, sems.at[0, 0], self.tile_sems.at[0, part[0]],
                    device_id=(peer if self.base is None else self.base + peer,), device_id_type=pl.DeviceIdType.MESH,
                ).start()
        if self.round_hooks:
            self.round_hooks[0]()
        self.s.smem[COMPACT_SLOT] = 0
        self.s.smem[CANDIDATE_PLANES_SLOT] = 0
        for part in self._parts():
            rows, part_blocks = self._part_rows(part), self._part_blocks(part)
            peers = inbox.at[0, pl.ds(0, self.group - 1), rows]
            pltpu.make_async_copy(peers, peers, self.tile_sems.at[0, part[0]]).wait()

            def add(i, total, rows=rows):
                words = inbox[0, i, rows]
                return total + jnp.concatenate([words & 0xFFFF, jax.lax.shift_right_logical(words, 16)], axis=0)

            total = jax.lax.fori_loop(0, self.group, add, jnp.zeros((2 * part[2] * SUBLANES, LANES), jnp.int32))
            counts = self._unpack_halves(*jnp.split(total, 2, axis=0), half, (part[2] * SUBLANES, LANES), blocks)
            # As _round decides round 0, on the part's rows.
            in_bins = jax.lax.broadcasted_iota(jnp.int32, counts.shape, 1) < self.width
            upper = self._get_rows(self._state(UPPER), part_blocks)
            counts = jnp.where(in_bins, _lane_suffix_counts(counts) + upper[:, :1], 0)
            reach = _row_sum(jnp.where(in_bins & (counts >= INDEX_TOPK), 1, 0))
            below = _row_extreme(jnp.max, jnp.where(in_bins & (counts < INDEX_TOPK), counts, -1), True)
            at = _reaching_count(counts, in_bins, True)
            self._decide_window(0, *(jnp.broadcast_to(x, counts.shape) for x in (reach - 1, below, at)), part_blocks)
            self._compact(keys, part=part)
            self._send_gather(part=part)
        if len(self.round_hooks) > 1:
            self.round_hooks[1]()
        gather_inbox, _ = self.gather_wires
        for part in self._parts():
            peers = gather_inbox.at[0, pl.ds(0, self.group - 1), self._part_rows(part)]
            pltpu.make_async_copy(peers, peers, self.tile_sems.at[1, part[0]]).wait()
        self._take_gather(wait=False)
        decided = self._stop_if_decided()
        self.s.smem[GATHER_SLOT] = jnp.where(decided != 0, GATHERED_ALONE, GATHERED_EARLY)

    @staticmethod
    def _parity(j, start=None):
        """Round ``j``'s exchange parity: ``j % 2``, or a later carried pass's from the ``start`` the pass
        before left (:meth:`_run`)."""
        return j % 2 if start is None else (j + start) % 2

    def _compact(self, keys, part=None):
        """The keys in each row's bin into the ``SelectForm.compact`` planes (lane by lane,
        in plane order), or the full-count flag: a row that starts over or a lane with more (early rows
        never count). ``part``: only that part's blocks (:meth:`_part_blocks`), the flags raised to theirs."""
        slots, tile = self.form.compact, (SUBLANES, LANES)

        def per_block(i, carry):
            b = i if part is None else self._part_block(part, i)
            full, most = carry
            block = pl.ds(pl.multiple_of(SUBLANES * b, SUBLANES), SUBLANES)
            base = self._state(BASE)[block, :] ^ INT32_MIN
            left = self._state(OFFSET)[block, :]
            widths = jnp.minimum(left, 31)

            def step(s, carry):
                count, held = carry
                key = keys[s, block, :]
                inside = jax.lax.shift_right_logical(key - base, widths) == 0
                held = tuple(jnp.where(inside, newer, value) for newer, value in zip((key, *held[:-1]), held))
                return count + inside.astype(jnp.int32), held

            count, held = self._plane_loop(0, self._block_planes(b), step, (
                jnp.zeros(tile, jnp.int32), (jnp.full(tile, INT32_MIN, jnp.int32),) * slots))
            for k, value in enumerate(held):
                self._state(STATE_PLANES + k)[block, :] = value
            late = self._early(self._state(EARLY)[block, :]) == 0
            return (jnp.maximum(full, (late & ((count > slots) | (left >= 32))).astype(jnp.int32)),
                    jnp.maximum(most, jnp.where(late, jnp.minimum(count, slots), 0)))

        zero = jnp.zeros(tile, jnp.int32)
        blocks = self.blocks if part is None else len(self._part_blocks(part))
        full, most = jax.lax.fori_loop(0, blocks, per_block, (zero, zero))
        # Both at most ``slots``: exact in FP32, one cross-lane pass each (as in :func:`_row_extreme`).
        for slot, flag in ((COMPACT_SLOT, full), (CANDIDATE_PLANES_SLOT, most)):
            flag = jnp.max(flag.astype(jnp.float32)).astype(jnp.int32)
            self.s.smem[slot] = flag if part is None else jnp.maximum(flag, self.s.smem[slot])

    def _flag_fine(self):
        """After round 0: whether every row the gather would resolve already has at most
        ``gather_bits`` bits unresolved (``GATHER_SLOT``; the same on every member)."""
        left, early = self._state(OFFSET)[...], self._early(self._state(EARLY)[...])
        late = (early == 0) & (left > self.form.gather_bits)
        self.s.smem[GATHER_SLOT] = 1 - _any_row(late)

    def _alone_first(self, j):
        """Whether the gathered keys go alone before round ``j``'s counts (:meth:`_gather_alone`): with
        ``seeded``, round 1 when :meth:`_flag_fine` found every row's threshold in a fine bin, and round 2."""
        if not self.form.seeded:
            return jnp.bool_(False)
        if self.form.tile_parts:  # step 1's went with round 0 (_first_round_in_parts)
            return j == self.form.gather_round
        return ((j == 1) & (self.s.smem[GATHER_SLOT] != 0)) | (j == self.form.gather_round)

    def _gather_alone(self, j):
        """Before round ``j``'s counts (:meth:`_alone_first`): the gathered keys on their own exchange, with step
        ``j``'s round hook, and the stop when they decide every row, so that round ``j`` neither counts nor
        exchanges (before round 1, ``GATHERED_ALONE``). A member's overflow is in every member's gathered counts,
        so all stop alike."""
        fine = self.s.smem[GATHER_SLOT] != 0
        # A resend after round 1: the first's sends leave the slot first.
        pl.when(fine & (j == self.form.gather_round))(lambda: _wait_sent([(self.group, 1)], [self.gather_wires], 0))
        self._send_gather()
        for k, hook in enumerate(self.round_hooks[1:], 1):
            pl.when(j == k)(hook)
        self._take_gather()
        if not self.rounds_cap:
            decided = self._stop_if_decided()
            self.s.smem[GATHER_SLOT] = jnp.where((decided != 0) & (j == 1), GATHERED_ALONE, self.s.smem[GATHER_SLOT])

    def _decided(self, tied):
        """Int32 1 when every row is decided, from :meth:`_tied_rows`: count(>= the current bin's edge) is exactly
        k, so the edge is tau and every tie is taken (padding and early rows never need more); with the window a
        row with every bit resolved has its tau, its ties the tie round's."""
        open_rows = tied
        if self.form.window:
            open_rows = open_rows & (self._state(OFFSET)[...] > 0)
        return 1 - _any_row(open_rows)

    def _stop_if_decided(self):
        """``STOP_SLOT``: :meth:`_decided` (returned). A stop leaves every row's state as it is now: the call's tie
        flag, its reduction alongside the stop's."""
        tied = self._tied_rows()
        decided = self._decided(tied)
        self.s.smem[STOP_SLOT] = decided
        self.s.smem[1] = _any_row(tied)
        return decided

    def _gather_open(self, left, early):
        """The rows the gather resolves: not early, with 1 to ``SelectForm.gather_bits`` bits unresolved."""
        return (early == 0) & (left > 0) & (left <= self.form.gather_bits)

    def _send_gather(self, part=None):
        """Send every row's candidates in its bin (``SelectForm.gather``; the same as the digit count
        counts) to every member: in a row's ``gather_width`` lanes of the packet, the ``i``-th in plane
        and lane order its offset in the bin in lane ``i`` (with two a lane, the low half) or
        ``i - gather / 2`` (the high half), then their count, or ``gather + 1`` when more, or when this
        member counts every plane. ``part``: only that part's rows (:meth:`_part_blocks`), received on its
        semaphore."""
        gather, pairs = self.form.gather, self.form.gather_keys == 2
        keys, half, tile = _Candidates(self.s.state), gather // self.form.gather_keys, (SUBLANES, LANES)
        lane = jax.lax.broadcasted_iota(jnp.int32, tile, 1)
        strict = _strict_lanes()
        full = self.s.smem[COMPACT_SLOT] != 0
        rows = self._state(STATE_PLANES + self.form.compact)

        def block_packet(block, planes=None):
            """``planes`` (``SelectForm.gather_prefix``): each candidate plane's offsets, whether in the bin and lane
            prefix, taken for the trip's blocks at once (:func:`trip_planes`); else each plane's here."""
            if planes is None:
                base = self._state(BASE)[block, :] ^ INT32_MIN
                left = self._state(OFFSET)[block, :]
                open_rows = self._gather_open(left, self._early(self._state(EARLY)[block, :]))
            count = jnp.zeros(tile, jnp.int32)
            words = [jnp.zeros(tile, jnp.int32)] * half
            for p in range(self.form.compact):
                if planes is None:
                    offset = keys[p, block, :] - base
                    inside = open_rows & (jax.lax.shift_right_logical(offset, jnp.minimum(left, 31)) == 0)
                else:
                    offset, inside, prefix = planes[p]
                ones = inside.astype(jnp.int32)
                at = count + (jnp.dot(ones.astype(jnp.bfloat16), strict,
                                      preferred_element_type=jnp.float32).astype(jnp.int32) if planes is None else prefix)
                count = count + _row_sum(ones.astype(jnp.float32)).astype(jnp.int32)
                if pairs:
                    high = at >= half
                    value = jnp.where(high, jnp.left_shift(offset, 16), offset)
                    slot = jnp.where(inside & (at < gather), jnp.where(high, at - half, at), -1)
                else:
                    value, slot = offset, jnp.where(inside & (at < gather), at, -1)
                words = [word + jnp.where(slot == i, value, 0) for i, word in enumerate(words)]
            out = jnp.where(full | (count > gather), gather + 1, count)
            out = jnp.where(lane == half, out, 0)
            for i, word in enumerate(words):
                # A row's word holds one offset (below 2^gather_bits, exact in FP32), or with pairs two halves.
                total = _row_sum(word) if pairs else _row_sum(word.astype(jnp.float32)).astype(jnp.int32)
                out = jnp.where(lane == i, total, out)
            return out

        def trip_planes(blocks):
            """:func:`block_packet`'s planes of ``blocks``: every plane's lane prefix (exact: BF16 0/1 operands, an
            FP32 sum) in one dot, so the strict operand goes into the MXU once a trip, not once a plane."""
            planes = []
            for block in blocks:
                base = self._state(BASE)[block, :] ^ INT32_MIN
                left = self._state(OFFSET)[block, :]
                open_rows = self._gather_open(left, self._early(self._state(EARLY)[block, :]))
                offsets = [keys[p, block, :] - base for p in range(self.form.compact)]
                planes.append([(offset, open_rows & (jax.lax.shift_right_logical(offset, jnp.minimum(left, 31)) == 0))
                               for offset in offsets])
            ones = jnp.concatenate([inside.astype(jnp.float32) for block in planes for _, inside in block], axis=0)
            prefix = jnp.dot(ones.astype(jnp.bfloat16), strict, preferred_element_type=jnp.float32).astype(jnp.int32)
            first = [SUBLANES * self.form.compact * j for j in range(len(blocks))]
            return [[(offset, inside, prefix[at + SUBLANES * p:at + SUBLANES * (p + 1)])
                     for p, (offset, inside) in enumerate(block)] for at, block in zip(first, planes)]

        count = self.blocks if part is None else len(self._part_blocks(part))
        trip_blocks = math.gcd(SEND_GATHER_BLOCKS, count)

        def per_trip(t, _):
            def index(j):
                return trip_blocks * t + j if part is None else self._part_block(part, trip_blocks * t + j)

            # Every block's packet rows before any store: their dot and row-sum chains interleave.
            blocks = [pl.ds(pl.multiple_of(SUBLANES * index(j), SUBLANES), SUBLANES) for j in range(trip_blocks)]
            if self.form.gather_prefix:
                outs = [block_packet(block, planes) for block, planes in zip(blocks, trip_planes(blocks))]
            else:
                outs = [block_packet(block) for block in blocks]
            for block, out in zip(blocks, outs):
                rows[block, :] = out

        jax.lax.fori_loop(0, count // trip_blocks, per_trip, None)
        inbox, sems = self.gather_wires
        if part is None:
            inbox[0, self.member] = self._pack(rows[...], self.form.gather_width, self.gather_packet)
            mine, received = inbox.at[0, self.member], sems.at[1, 0]
        else:
            part_rows = self._part_rows(part)
            inbox[0, self.member, part_rows] = self._pack(
                self._get_rows(rows, self._part_blocks(part)), self.form.gather_width,
                (part[2] * SUBLANES, LANES), self.vrows // self.gather_packet[0])
            mine, received = inbox.at[0, self.member, part_rows], self.tile_sems.at[1, part[0]]
        for offset in range(self.group - 1, 0, -1) if self.form.far_gather else range(1, self.group):
            peer = self.member ^ offset
            pltpu.make_async_remote_copy(
                mine, mine, sems.at[0, 0], received,
                device_id=(peer if self.base is None else self.base + peer,), device_id_type=pl.DeviceIdType.MESH,
            ).start()

    def _take_gather(self, wait: bool = True):
        """Resolve each row that no member overflowed from the gathered offsets: the highest offset
        with at least ``k - upper`` gathered at or above it (bit by bit, from the top), the count
        above the bin plus those above it (``UPPER``) and at or above it (``AT``), every bit resolved.
        ``wait`` False: the gathered keys are in (``SelectForm.tile_parts`` waits for each part's)."""
        inbox, sems = self.gather_wires
        if wait:
            peers = inbox.at[0, pl.ds(0, self.group - 1)]
            pltpu.make_async_copy(peers, peers, sems.at[1, 0]).wait()
        gather, bits = self.form.gather, self.form.gather_bits
        half, width, shape = gather // self.form.gather_keys, self.form.gather_width, self.gather_packet
        at = jax.lax.broadcasted_iota(jnp.int32, shape, 1) % width
        offsets, overflow = [], jnp.zeros(shape, jnp.int32)
        counts = _lane_group_sums([jnp.where(at == half, inbox[0, m], 0) for m in range(self.group)], width)
        for m, count in enumerate(counts):
            words = inbox[0, m]
            if self.form.gather_keys == 2:
                offsets.append(jnp.where((at < half) & (at < count), words & 0xFFFF, -1))
                offsets.append(jnp.where((at < half) & (at + half < count), jax.lax.shift_right_logical(words, 16),
                                         -1))
            else:
                offsets.append(jnp.where((at < half) & (at < count), words, -1))
            overflow = overflow | (count > gather).astype(jnp.int32)

        def at_or_above(values):
            return _lane_group_sums([sum((o >= value).astype(jnp.int32) for o in offsets) for value in values], width)

        rows = (self.vrows, LANES)
        upper = self._state(UPPER)[...]
        lanes = jax.lax.broadcasted_iota(jnp.int32, rows, 1)
        need = self._pack(jnp.where(lanes < width, INDEX_TOPK - upper, 0), width, shape)
        # The highest offset with at least ``need`` at or above it, TAKE_DIGIT_BITS bits a step from the top: the
        # counts fall as the digit grows, so the digit is the number of its values whose count reaches ``need``.
        # Each step's counts carry the gathered offsets at or above the prefix (every valid one, all >= 0, at
        # first) and above its range (none at first), so the last step leaves those at and above ``tau``.
        tau, low = jnp.zeros(shape, jnp.int32), bits
        at_tau, above = sum(jnp.minimum(count, gather) for count in counts), jnp.zeros(shape, jnp.int32)
        while low > 0:
            digit = min(TAKE_DIGIT_BITS, low)
            low -= digit
            reached = at_or_above([tau | (value << low) for value in range(1, 1 << digit)])
            chosen = sum((count >= need).astype(jnp.int32) for count in reached)
            for value, count in enumerate(reached, 1):
                at_tau = jnp.where(chosen == value, count, at_tau)
                above = jnp.where(chosen == value - 1, count, above)
            tau = tau | jnp.left_shift(chosen, low)

        def by_row(x):
            # Every lane of a row's run holds its value: each row block's from its run's first lane.
            block = shape[0]
            parts = [jnp.broadcast_to(x[:, f * width:f * width + 1], (block, LANES))
                     for f in range(self.vrows // block)]
            return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=0)

        tau, above, at_tau, overflow = (by_row(x) for x in (tau, above, at_tau, overflow))
        left = self._state(OFFSET)[...]
        done = self._gather_open(left, self._early(self._state(EARLY)[...])) & (overflow == 0)
        self._state(BASE)[...] = jnp.where(done, self._state(BASE)[...] | tau, self._state(BASE)[...])
        self._state(UPPER)[...] = jnp.where(done, upper + above, upper)
        self._state(AT)[...] = jnp.where(done, upper + at_tau, self._state(AT)[...])
        self._state(OFFSET)[...] = jnp.where(done, 0, left)

    def _decide_window(self, j, chosen, below, at, blocks=None):
        """Each row's digit ``chosen`` with the first round over the window: from
        the first round its bin's lower edge, or a full radix from the start in a
        bin holding keys beyond the window; then the digit under the row's bits
        still unresolved (the ``OFFSET`` plane during the rounds). ``blocks``: only
        those 8-row blocks' rows (:meth:`_get_rows`)."""
        base_ref, upper_ref, at_ref, left_ref = (self._state(p) for p in (BASE, UPPER, AT, OFFSET))
        bits, wide = self.form.bits, self.form.window_bits
        bins, negative, unit = WINDOW_BINS[wide], WINDOW_NEGATIVE[wide], WINDOW_SHIFT[wide]
        left = self._get_rows(left_ref, blocks)
        first, shifts = j == 0, jnp.maximum(left - bits, 0)
        width = unit
        if self.form.seeded:
            seeds = (self._seed_rows(0, self.vrows) if blocks is None
                     else jnp.concatenate([self._seed_rows(b * SUBLANES, SUBLANES) for b in blocks], axis=0))
            low, high, fine = _seed_offsets(seeds)
            in_fine = (chosen > SEED_COARSE) & (chosen <= SEED_COARSE + SEED_FINE_BINS)
            block = jnp.where(chosen <= SEED_COARSE, low + chosen, high + chosen - SEED_COARSE - 1 - SEED_FINE_BINS)
            edge = jnp.where(in_fine, jnp.left_shift(fine + chosen - SEED_COARSE - 1, SEED_FINE_SHIFT),
                             jnp.left_shift(block, unit)) ^ INT32_MIN
            wide = (chosen <= 0) | (chosen >= bins - 1)
            width = jnp.where(in_fine, SEED_FINE_SHIFT, unit)
        else:
            edge = jnp.where(chosen >= negative + 2, WINDOW_LOW + ((chosen - negative - 2) << unit),
                             ((chosen - 1) << unit) - WINDOW_LOW - (negative << unit)) ^ INT32_MIN
            wide = (chosen <= 0) | (chosen == negative + 1) | (chosen >= bins - 1)
        resolved = jnp.logical_not(first) & (left == 0)
        upper = jnp.where(resolved | (below < 0), self._get_rows(upper_ref, blocks), below)
        self._set_rows(upper_ref, blocks, jnp.where(first & wide, 0, upper))
        base = jnp.where(resolved, self._get_rows(base_ref, blocks),
                         self._get_rows(base_ref, blocks) | (chosen << shifts))
        self._set_rows(base_ref, blocks, jnp.where(first, jnp.where(wide, 0, edge), base))
        self._set_rows(at_ref, blocks, jnp.where(first & wide, INT32_MAX,
                                                 jnp.where(resolved, self._get_rows(at_ref, blocks), at)))
        self._set_rows(left_ref, blocks, jnp.where(first, jnp.where(wide, 32, width), shifts))

    def _page_of(self, s, shape=None):
        part_of = jax.lax.broadcasted_iota(jnp.int32, shape or (self.vrows, LANES), 0) % self.parts
        return jax.lax.shift_right_logical(part_of * self.planes + s, self.page_shift)

    def _tie_round(self, keys, planes):
        """Each tie's rank offset in global token order, per local page: the
        ties of the other members on earlier local pages and of the lower page
        owners on the same one (a flat exchange into slot ``owner``)."""
        shape = (self.vrows, LANES)
        lane = jax.lax.broadcasted_iota(jnp.int32, shape, 1)
        tau = self._state(BASE)[...] ^ INT32_MIN
        bound = self.s.bounds[...]

        def page_ties(s, counts):
            tie = ((keys[s] == tau) & (s * LANES + lane < bound)).astype(jnp.int32)
            return counts + jnp.where(lane == self._page_of(s), _row_sum(tie), 0)

        own = jax.lax.fori_loop(0, planes, page_ties, jnp.zeros(shape, jnp.int32))
        owner = self.owner
        total, lower = _exchange_sum(self.member, [(self.group, 1)], [self.s.wires[-2:]],
                                     self._pack(own, self.tie_width, self.tie_packet), 0, True,
                                     lambda slots, stride: owner, self.base)
        total, lower = (self._unpack(x, self.tie_width, self.tie_packet) for x in (total, lower))
        if self.parts > 1:
            total, lower, own = (_group_sum(x, self.parts) for x in (total, lower, own))
        self._state(OFFSET)[...] = _lane_exclusive(total - own) + lower

    def _mark(self, keys, with_ties):
        """The mask words below each 8-row block's largest bound: keys above
        ``tau``, and ties at ``tau`` (``with_ties``: those whose rank in global
        token order is under the quota); with bit words :meth:`_mark_words`."""
        if self.word_mode:
            return self._mark_words(keys, with_ties)
        shape = (SUBLANES, LANES)
        lane = jax.lax.broadcasted_iota(jnp.int32, shape, 1)
        strict = _strict_lanes()

        def per_block(b, _):
            block = pl.ds(pl.multiple_of(SUBLANES * b, SUBLANES), SUBLANES)
            planes = self._block_planes(b)
            tau = self._state(BASE)[block, :] ^ INT32_MIN
            quota = INDEX_TOPK - self._state(UPPER)[block, :]
            bound = self._mark_bound(block)
            before = jnp.zeros(shape, jnp.int32)
            if with_ties and self.parts > 1:
                row_ties = jax.lax.fori_loop(
                    0, planes, lambda s, acc: acc + _row_sum(
                        ((keys[s, block, :] == tau) & (s * LANES + lane < bound)).astype(jnp.int32)), before)
                before = _group_exclusive(row_ties, self.parts)

            def word_bits(w, before):
                out = jnp.zeros(shape, jnp.int32)
                for i in range(4):
                    s = 4 * w + i
                    x = keys[jnp.minimum(s, self.planes - 1) if 4 * self.words > self.planes else s, block, :]
                    valid = s * LANES + lane < bound
                    if with_ties:
                        tie = (x == tau) & valid
                        count = tie.astype(jnp.int32)
                        inner = jnp.dot(count.astype(jnp.bfloat16), strict,
                                        preferred_element_type=jnp.float32).astype(jnp.int32)
                        offset = self._state(OFFSET)[block, :]
                        ahead = _row_sum(jnp.where(lane == self._page_of(s, shape), offset, 0))
                        chosen = (x > tau) | (tie & (ahead + before + inner < quota))
                        before = before + _row_sum(count)
                    else:
                        chosen = x >= tau
                    out = out | ((chosen & valid).astype(jnp.int32) << (8 * i))
                return out, before

            def word(w, before):
                out, before = word_bits(w, before)
                self.s.mask[w, block, :] = out
                return before

            words = jax.lax.shift_right_logical(planes + 3, 2)  # a plane bound is never negative: no sign fixups
            if with_ties:  # each word's tie ranks follow the words before it
                jax.lax.fori_loop(0, words, word, before)
                return
            trips = jax.lax.shift_right_logical(words, MARK_TRIP_WORDS.bit_length() - 1)

            def trip(i, _):
                first = MARK_TRIP_WORDS * i
                outs = [word_bits(first + u, before)[0] for u in range(MARK_TRIP_WORDS)]
                for u, out in enumerate(outs):  # after every load: the mask may share the keys' buffer
                    self.s.mask[first + u, block, :] = out

            jax.lax.fori_loop(0, trips, trip, None)
            jax.lax.fori_loop(MARK_TRIP_WORDS * trips, words, word, before)

        jax.lax.fori_loop(0, self.blocks, per_block, None)

    def _chosen_plane(self, keys, s, block, tau, quota, bound, with_ties, before, strict):
        """Plane ``s`` of a block's chosen keys (and the ties counted so far), as :meth:`_mark` chooses them."""
        shape = (SUBLANES, LANES)
        lane = jax.lax.broadcasted_iota(jnp.int32, shape, 1)
        x = keys[jnp.minimum(s, self.planes - 1), block, :]
        valid = s * LANES + lane < bound
        if not with_ties:
            return (x >= tau) & valid, before
        tie = (x == tau) & valid
        count = tie.astype(jnp.int32)
        inner = jnp.dot(count.astype(jnp.bfloat16), strict, preferred_element_type=jnp.float32).astype(jnp.int32)
        ahead = _row_sum(jnp.where(lane == self._page_of(s, shape), self._state(OFFSET)[block, :], 0))
        chosen = (x > tau) | (tie & (ahead + before + inner < quota))
        return chosen & valid, before + _row_sum(count)

    def _mark_words(self, keys, with_ties):
        """The selection as lane-major bit words (``scratch_shapes``'
        ``words``) below each 8-row block's largest bound, 32 planes a words
        tile (plane ``s``'s chosen lanes on bit ``s % 32``: lane-wise shifts
        and ors, no cross-lane work), then each row's ``summary`` bits of its
        nonzero words and its ``count``; both loops ``KernelConfig.dsa_select_words_unroll``
        planes or tiles a trip. Words past a row's bound are not written in a step."""
        shape = (SUBLANES, LANES)
        lane = jax.lax.broadcasted_iota(jnp.int32, shape, 1)
        in_word = lane % 32
        strict = _strict_lanes()
        unroll = WORDS_UNROLL
        loop = jax.lax.fori_loop if unroll == 1 else functools.partial(self._plane_loop, unroll=unroll)

        def pack(bits):
            for step in (1, 2, 4, 8, 16):  # lane 32 k + 31: the or of lanes 32 k ..
                bits = bits | jnp.where(in_word >= step, pltpu.roll(bits, step, 1), 0)
            return bits

        def place(bits, i, acc):
            # Lane 32 k + 31's word into lane 4 i + k.
            source = jnp.clip(32 * (lane - 4 * i) + 31, 0, LANES - 1)
            placed = jnp.take_along_axis(bits, source, axis=1, mode="promise_in_bounds")
            return jnp.where((lane >= 4 * i) & (lane < 4 * i + 4), placed, acc)

        def per_block(b, _):
            block = pl.ds(pl.multiple_of(SUBLANES * b, SUBLANES), SUBLANES)
            planes = self._block_planes(b)
            tau = self._state(BASE)[block, :] ^ INT32_MIN
            quota = INDEX_TOPK - self._state(UPPER)[block, :]
            bound = self._mark_bound(block)
            zero = jnp.zeros(shape, jnp.int32)

            def tile(g, carry):
                before, total = carry

                def plane(i, inner):
                    acc, before, total = inner
                    chosen, before = self._chosen_plane(keys, 32 * g + i, block, tau, quota, bound, with_ties, before,
                                                        strict)
                    chosen = chosen.astype(jnp.int32)
                    return acc | jnp.left_shift(chosen, i), before, total + chosen

                acc, before, total = loop(0, jnp.minimum(32, planes - 32 * g), plane, (zero, before, total))
                self.s.words[g, block, :] = acc
                return before, total

            tiles = (planes + 31) // 32
            _, total = jax.lax.fori_loop(0, tiles, tile, (zero, zero))
            self.s.count[block, :] = jnp.broadcast_to(_row_sum(total), shape)

            def summarize(g, summary):
                nonzero = jnp.left_shift((self.s.words[g, block, :] != 0).astype(jnp.int32), in_word)
                return place(pack(nonzero), g, summary)

            self.s.summary[0, block, :] = loop(0, tiles, summarize, zero)

        jax.lax.fori_loop(0, self.blocks, per_block, None)

    def _early(self, plane):
        """The early flags of ``EARLY`` plane values (with ``SelectForm.mark_bound`` bit 0; bit 1 the new token's)."""
        return plane & 1 if self.form.mark_bound else plane

    def _mark_bound(self, block):
        """The marking's bound of the virtual rows ``block``: the local tokens, but with ``SelectForm.mark_bound``
        those before the new token's on its owner (it is never marked; the last local token of its row)."""
        bound = self.s.bounds[block, :]
        if not self.form.mark_bound:
            return bound
        return bound - jax.lax.shift_right_logical(self._state(EARLY)[block, :], 1)

    def _clear_new_tokens(self):
        """On the owner of each sparse row's new token, its bit (local token
        ``L - 1``)."""
        sub = jax.lax.broadcasted_iota(jnp.int32, (SUBLANES, LANES), 0)
        lane = jax.lax.broadcasted_iota(jnp.int32, (SUBLANES, LANES), 1)

        @pl.loop(0, self.batch)
        def row(r):
            position = self.position_ref[r]

            @pl.when((position + 1 > INDEX_TOPK) & (position // self.page_tokens % self.group == self.owner))
            def _():
                token = dsa_decode.local_length(position, self.owner, self.page_tokens, self.group) - 1
                vrow = r * self.parts + token // self.part_tokens
                plane = token % self.part_tokens // LANES
                tile = pl.ds(pl.multiple_of(vrow // SUBLANES * SUBLANES, SUBLANES), SUBLANES)
                if self.word_mode:
                    words = self.s.words.at[token // LANES // 32]
                    hit = (sub == vrow % SUBLANES) & (lane == token % LANES)
                    bit = jnp.left_shift(1, token // LANES % 32)
                    held = jnp.max(jnp.where(hit & ((words[tile, :] & bit) != 0), 1, 0))
                    words[tile, :] = jnp.where(hit, words[tile, :] & ~bit, words[tile, :])
                    self.s.count[tile, :] = self.s.count[tile, :] - jnp.where(sub == vrow % SUBLANES, held, 0)
                    # Its word now empty: the summary's bit too.
                    empty = jnp.max(jnp.where(hit & (words[tile, :] == 0), 1, 0))
                    word = token // LANES // 32 * LANES + token % LANES
                    marks = self.s.summary.at[0]
                    spot = (sub == vrow % SUBLANES) & (lane == word // 32)
                    marks[tile, :] = jnp.where(spot & (empty != 0), marks[tile, :] & ~jnp.left_shift(1, word % 32),
                                               marks[tile, :])
                    return
                words = self.s.mask.at[plane // 4]
                hit = (sub == vrow % SUBLANES) & (lane == token % LANES)
                words[tile, :] = jnp.where(hit, words[tile, :] & ~jnp.left_shift(1, 8 * (plane % 4)),
                                           words[tile, :])

    def _run(self, scores):
        keys = _Keys(scores)
        start = self.s.smem[PARITY_SLOT] if self.form.carry and self.pass_index else None
        self._state(BASE)[...] = jnp.zeros((self.vrows, LANES), jnp.int32)
        self._state(UPPER)[...] = jnp.zeros((self.vrows, LANES), jnp.int32)
        self.s.histogram[...] = jnp.zeros(self.s.histogram.shape, jnp.int32)
        self._bounds()
        planes = self._call_planes()
        lane = jax.lax.broadcasted_iota(jnp.int32, (SUBLANES, LANES), 1)

        def convert(b, _):
            block = pl.ds(pl.multiple_of(SUBLANES * b, SUBLANES), SUBLANES)
            bound = self.s.bounds[block, :]

            @pl.loop(0, self._block_planes(b))
            def to_keys(s):
                keys[s, block, :] = jnp.where(s * LANES + lane < bound, _score_key(keys.ref[s, block, :]), INT32_MIN)

        form = self.form
        if not form.window:  # else the window round converts
            jax.lax.fori_loop(0, self.blocks, convert, None)
        if form.stop == "off":
            jax.lax.fori_loop(0, form.rounds, lambda j, _: self._round(j, keys), None)
        else:
            self.s.smem[STOP_SLOT] = 0
            if form.tile_parts:
                self._first_round_in_parts(keys)

            def stopping_round(j, _):
                if form.seeded:
                    pl.when((self.s.smem[STOP_SLOT] == 0) & self._alone_first(j))(lambda: self._gather_alone(j))

                @pl.when(self.s.smem[STOP_SLOT] == 0)
                def _():
                    self._round(j, keys, start)
                    if form.carry:
                        self.s.smem[PARITY_SLOT] = 1 - self._parity(j, start)
                    first_stop = j >= form.first_stop
                    if form.seeded:  # round 1 may decide the rows the gathered keys alone left open
                        first_stop = first_stop | ((j == 1) & (self.s.smem[GATHER_SLOT] != 0))
                    check = first_stop & (j < form.rounds - 1)
                    if form.stop == "even":
                        check = check & (j % 2 == 1)

                    @pl.when(check)
                    def _():
                        if self.rounds_cap:
                            self.s.smem[DECIDED_SLOT] = self._decided(self._tied_rows())
                            self.s.smem[STOP_SLOT] = (j >= self.rounds_cap - 1).astype(jnp.int32)
                        else:
                            self._stop_if_decided()

                if form.compact:
                    @pl.when((self.s.smem[STOP_SLOT] == 0) & (j > 0) & (j < form.rounds - 1)
                             & (self.s.smem[COMPACT_SLOT] != 0))
                    def _():
                        self._compact(keys)

            jax.lax.fori_loop(1 if form.tile_parts else 0, form.rounds, stopping_round, None)
            if form.stop == "even" and form.rounds % 2:
                # Every round run (an odd number) ends on parity 0, the next call's first: one more exchange on
                # parity 1, whose slots no one reads, ends the call after an even number (the module docstring).
                @pl.when(self.s.smem[STOP_SLOT] == 0)
                def _():
                    wires = self._round_wires()
                    _wait_sent(self.stages, wires, 1)
                    for (slots, stride), (inbox, sems) in zip(self.stages, wires):
                        _inbox_exchange(self.member, inbox, sems, None, 1, slots, stride,
                                        (self.member // stride) % slots, self.base, wait_sent=False)
        # The last two rounds' sends (one of each parity; the first stop check follows the third round), or round 0's
        # alone when the gathered keys alone decided every row.
        _wait_sent(self.stages, self._round_wires(), self._parity(0, start))
        if form.seeded:
            pl.when(self.s.smem[GATHER_SLOT] != GATHERED_ALONE)(
                lambda: _wait_sent(self.stages, self._round_wires(), self._parity(1, start)))
        else:
            _wait_sent(self.stages, self._round_wires(), self._parity(1, start))
        if form.gather:  # sent before the first stop check, so in every call (a resend waited for the first's sends)
            _wait_sent([(self.group, 1)], [self.gather_wires], 0)
        if form.seeded:
            self._store_seeds()
        if self.rounds_cap:
            # Timing only: a capped stop goes on as a real one does (every row decided, no tie round).
            self._state(AT)[...] = jnp.full((self.vrows, LANES), INDEX_TOPK, jnp.int32)

        def tie_flag():
            self.s.smem[1] = _any_row(self._tied_rows())

        if form.stop == "off" or self.rounds_cap:
            tie_flag()
        else:  # a stop's check left it
            pl.when(self.s.smem[STOP_SLOT] == 0)(tie_flag)
        ties = self.s.smem[1] != 0
        pl.when(ties)(lambda: self._tie_round(keys, planes))
        # Without the round every tie is taken: exactly the quota.
        pl.when(ties)(lambda: self._mark(keys, True))
        pl.when(jnp.logical_not(ties))(lambda: self._mark(keys, False))
        if not form.mark_bound:
            self._clear_new_tokens()

    def _tied_rows(self):
        """Rows whose threshold ties overflow the quota: the same on every member (summed counts)."""
        return (self._state(AT)[...] != INDEX_TOPK) & (self._early(self._state(EARLY)[...]) == 0)

    def _pick(self, plane, vrow):
        """``[1, 128]``: state plane ``plane`` of virtual row ``vrow`` (traced)."""
        sub = jax.lax.broadcasted_iota(jnp.int32, (SUBLANES, LANES), 0)
        tile = self._state(plane)[pl.ds(pl.multiple_of(vrow // SUBLANES * SUBLANES, SUBLANES), SUBLANES), :]
        return jnp.sum(jnp.where(sub == vrow % SUBLANES, tile, 0), axis=0, keepdims=True)

    def new_selected(self, row, score):
        """Whether row ``row``'s new token (FP32 ``score``, lane-broadcast
        ``[1, 128]``) is selected: a bool scalar, valid only after :meth:`run`
        in the same step and layer (True on an early row)."""
        return jnp.max(self.new_selected_lanes(row, score)) > 0

    def new_selected_lanes(self, row, score):
        """:meth:`new_selected` as int32 ``[1, 1]`` 0/1, with no scalar."""
        vrow = row * self.parts
        return _new_chosen(score, self._pick(BASE, vrow), self._early(self._pick(EARLY, vrow)), self._pick(AT, vrow))

    def new_selected_tile(self, first, score):
        """:meth:`new_selected` of rows ``first .. first + 8`` (one part a row;
        ``first`` a multiple of 8, may be traced) from their scores ``score``
        ``[8, 128]``: int32 ``[8, 1]`` 0/1."""
        tile = pl.ds(first if isinstance(first, int) else pl.multiple_of(first, SUBLANES), SUBLANES)
        return _new_chosen(score, self._state(BASE)[tile, :], self._early(self._state(EARLY)[tile, :]),
                           self._state(AT)[tile, :])

    def lanes(self, row, first, tokens: int, *, whole_tiles: bool = False):
        """Int32 ``[1, tokens]`` 0/1: row ``row``'s selection of local tokens
        ``first .. first + tokens`` (both traced; ``first`` and the static
        ``tokens`` multiples of 128, ``tokens`` at most 1024); ones on an early
        row. Chunks past the row's last part read its last plane: those tokens
        are past the row's limit, which every fold masks. ``whole_tiles``: a
        1024-token step on one part, ``first`` a multiple of 512, read as its
        two mask tiles."""
        if tokens % LANES or not 0 < tokens <= 8 * LANES:
            raise ValueError(f"select: {tokens} tokens a call, a multiple of {LANES} up to {8 * LANES}")
        sub = jax.lax.broadcasted_iota(jnp.int32, (SUBLANES, LANES), 0)
        if self.word_mode:
            return self._word_lanes(row, first, tokens)
        if whole_tiles and tokens == 8 * LANES and self.parts == 1:
            rows = pl.ds(pl.multiple_of(row // SUBLANES * SUBLANES, SUBLANES), SUBLANES)
            words = [jnp.sum(jnp.where(sub == row % SUBLANES,
                                       self.s.mask[jnp.minimum(first // (4 * LANES) + t, self.s.mask.shape[0] - 1), rows, :],
                                       0), axis=0, keepdims=True) for t in range(2)]
            selected = jnp.concatenate([jax.lax.shift_right_logical(word, 8 * b) & 255 for word in words for b in range(4)],
                                       axis=1)
            return jnp.where(self.position_ref[row] + 1 <= INDEX_TOPK, 1, selected)
        pieces = []
        for c in range(tokens // LANES):
            token = first + LANES * c
            part = token // self.part_tokens
            plane = jnp.where(part < self.parts, token % self.part_tokens // LANES, self.planes - 1)
            vrow = row * self.parts + jnp.minimum(part, self.parts - 1)
            tile = self.s.mask[plane // 4, pl.ds(pl.multiple_of(vrow // SUBLANES * SUBLANES, SUBLANES), SUBLANES), :]
            word = jnp.sum(jnp.where(sub == vrow % SUBLANES, tile, 0), axis=0, keepdims=True)
            pieces.append(jax.lax.shift_right_logical(word, 8 * (plane % 4)) & 255)
        selected = pieces[0] if len(pieces) == 1 else jnp.concatenate(pieces, axis=1)
        return jnp.where(self.position_ref[row] + 1 <= INDEX_TOPK, 1, selected)


    def step_lanes(self, first):
        """Int32 ``[8, 1024]`` 0/1: the selections of all eight rows (one virtual row a
        row, byte masks) of local tokens ``first .. first + 1024``, ``first`` a multiple
        of 1024: :meth:`lanes` of each row but its early flag, from two word tiles."""
        if self.vrows != SUBLANES or self.parts != 1 or self.word_mode:
            raise ValueError("select: a step's lanes of eight rows take one byte-mask block")
        word = first // LANES // 4
        last = self.words - 1
        tiles = [self.s.mask[jnp.minimum(word + i, last), :, :] for i in range(2)]
        return jnp.concatenate([jax.lax.shift_right_logical(tile, 8 * b) & 255 for tile in tiles for b in range(4)],
                               axis=1)

    def _word_lanes(self, row, first, tokens: int):
        """:meth:`lanes` from the lane-major bit words: one word tile load
        (``first`` a multiple of 128 whose ``tokens // 128`` planes stay in one
        32-plane tile, as a fold step's tokens do), each 128-token chunk its
        plane's bit of the row's lanes (lane-wise shifts, no cross-lane
        work)."""
        sub = jax.lax.broadcasted_iota(jnp.int32, (SUBLANES, LANES), 0)
        plane = first // LANES
        tile = jnp.minimum(plane // 32, self.s.words.shape[0] - 1)
        block = self.s.words[tile, pl.ds(pl.multiple_of(row // SUBLANES * SUBLANES, SUBLANES), SUBLANES), :]
        words = jnp.sum(jnp.where(sub == row % SUBLANES, block, 0), axis=0, keepdims=True)
        pieces = [jax.lax.shift_right_logical(words, (plane + c) % 32) & 1 for c in range(tokens // LANES)]
        selected = pieces[0] if len(pieces) == 1 else jnp.concatenate(pieces, axis=1)
        return jnp.where(self.position_ref[row] + 1 <= INDEX_TOPK, 1, selected)


def unpack_words(words, rows: int, local_tokens: int):
    """numpy: the lane-major bit words (int32 ``[tiles, V, 128]``,
    ``scratch_shapes``' ``words``) -> the bool mask ``[rows, local_tokens]``."""
    words = np.ascontiguousarray(words, np.int32).view(np.uint32)
    bits = (words[:, None] >> np.arange(32, dtype=np.uint32)[None, :, None, None]) & 1  # [tiles, 32, V, 128]
    by_row = bits.transpose(2, 0, 1, 3).reshape(words.shape[1], -1)
    return by_row[:rows, :local_tokens] != 0


def select_rows(scores, positions, new_scores, *, page_tokens: int, group: int, form: SelectForm, owners=None,
                words: bool = False, interpret=None, stats: bool = False, seeds=None, passes: int = 1,
                bounds_table: bool = False):
    """The select as a standalone call (tests), inside a ``shard_map`` over
    ``"tp"`` whose groups of ``group`` ranks start at mesh rank 0, member =
    the rank, page owner ``owners[member]`` (an int32 ``[group]`` permutation;
    default the member): this rank's ``scores`` ``[planes, V, 128]`` FP32
    (:func:`dsa_decode.score_shape`), the rows' ``positions`` ``[rows]`` and
    their new tokens' scores ``new_scores`` ``[rows]`` FP32 (every rank's
    copy). Returns ``(selection, new_selected [rows] int32)``: the mask words
    ``[words, V, 128]`` int32 (past the call's largest bound zero), or with
    ``words`` (one virtual row a row) ``(bit words, summary, count)``
    (:func:`scratch_shapes`), and with ``stats`` whether the rounds stopped
    early (``stop``, ``[1]``), and with ``seeds`` (``SelectForm.seeded``: int32 ``[128]``, lane ``r``
    row ``r``'s seed key) the seeds the select leaves last. ``passes``: the rows' equal parts selected one
    after another, as a layer's passes are (one virtual row a row; their own state, the other views and the
    scalars shared). ``bounds_table``: the rows' bounds from a :func:`bounds_table` the call builds (one pass, as
    an MLA layer 0's select). Interpret mode only (``interpret``: its parameters): the call has no entry barrier."""
    planes, vrows, _ = scores.shape
    rows = positions.shape[0]
    local_tokens = planes * dsa_decode.virtual_rows(rows)[1] * LANES
    pass_rows = rows // passes
    if passes > 1 and (rows % passes or pass_rows % SUBLANES):
        raise ValueError(f"select: {rows} rows do not split into {passes} passes of whole 8-row blocks")
    shapes = scratch_shapes(rows, local_tokens, form, words=words)
    pass_shapes = scratch_shapes(pass_rows, local_tokens, form, words=words)
    selection_names = ("words", "summary", "count") if words else ("mask",)

    seeded = seeds is not None

    def kernel(position_ref, owner_ref, scores_ref, new_ref, *refs):
        seeds_in, refs = (refs[0], refs[1:]) if seeded else (None, refs)
        outs, refs = refs[:len(selection_names)], refs[len(selection_names):]
        flags_ref, _, *refs = refs
        seeds_out, refs = (refs[0], refs[1:]) if seeded else (None, refs)
        bounds, histogram, smem, *refs = refs
        table, refs = (refs[-1], refs[:-1]) if bounds_table else (None, refs)
        states, wires = refs[:passes], refs[passes:]
        member = jax.lax.axis_index("tp")

        def of_pass(ref, g):
            """Pass ``g``'s rows of a ``[.., V, 128]`` or ``[V, 128]`` view."""
            if passes == 1:
                return ref
            rows_of = pl.ds(g * pass_rows, pass_rows)
            return ref.at[rows_of] if len(ref.shape) == 2 else ref.at[:, rows_of]

        views = dict(zip(selection_names, outs))
        selects = [TopkSelect(SelectScratch(
            of_pass(views["mask"], g) if "mask" in views else None, of_pass(bounds, g), state, of_pass(histogram, g),
            smem, tuple(wires), words=of_pass(views["words"], g) if words else None,
            summary=of_pass(views["summary"], g) if words else None,
            count=of_pass(views["count"], g) if words else None, bounds_table=table),
            batch=pass_rows, local_tokens=local_tokens,
            position_ref=position_ref if passes == 1 else position_ref.at[pl.ds(g * pass_rows, pass_rows)],
            owner=owner_ref[member], member=member, base=0, group=group, page_tokens=page_tokens, form=form,
            seeds=(seeds_in, seeds_out) if seeded else None, pass_index=g, layer=0 if bounds_table else None)
            for g, state in enumerate(states)]
        for out in outs:
            out[...] = jnp.zeros(out.shape, jnp.int32)
        if seeded:
            seeds_out[...] = seeds_in[...]
        smem[STOP_SLOT] = 0
        for g, select in enumerate(selects):
            pl.when(dsa_decode.scores_needed(position_ref, rows))(
                lambda select=select, g=g: select.run(of_pass(scores_ref, g)))
        flags_ref[rows] = smem[STOP_SLOT]

        for g, select in enumerate(selects):
            @pl.loop(0, pass_rows)
            def flag(r, select=select, g=g):
                chosen = select.new_selected(r, new_ref[pl.ds(g * pass_rows + r, 1), :])
                flags_ref[g * pass_rows + r] = jnp.where(position_ref[g * pass_rows + r] + 1 <= INDEX_TOPK, 1,
                                                         chosen.astype(jnp.int32))

    vmem, smem = pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.SMEM)
    seed_shape = jax.ShapeDtypeStruct((1, LANES), jnp.int32)
    outputs = pl.pallas_call(
        kernel,
        out_shape=(*(jax.ShapeDtypeStruct(*shapes[name]) for name in selection_names),
                   jax.ShapeDtypeStruct((rows + 1,), jnp.int32), jax.ShapeDtypeStruct(scores.shape, jnp.float32),
                   *((seed_shape,) if seeded else ())),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[vmem, vmem] + [vmem] * seeded,
            out_specs=[*(vmem for _ in selection_names), smem, vmem] + [vmem] * seeded,
            scratch_shapes=(*(pltpu.VMEM(*shapes[name]) for name in ("bounds", "histogram")), *scoped_scratch(),
                            *(pltpu.VMEM(*pass_shapes["state"]) for _ in range(passes)),
                            *persistent_scratch(pass_rows, local_tokens, page_tokens, group, form),
                            *((pltpu.SMEM((BOUND_ROWS + vrows,), jnp.int32),) if bounds_table else ())),
        ),
        input_output_aliases={2: len(selection_names) + 1},
        interpret=interpret,
        name="k31_dsa_select",
    )(jnp.asarray(positions, jnp.int32), jnp.arange(group, dtype=jnp.int32) if owners is None
      else jnp.asarray(owners, jnp.int32), scores,
      jnp.broadcast_to(jnp.asarray(new_scores, jnp.float32)[:, None], (rows, LANES)),
      *((jnp.asarray(seeds, jnp.int32).reshape(1, LANES),) if seeded else ()))
    count = len(selection_names)
    selection, flags, seeds_out = outputs[:count], outputs[count], outputs[count + 2:]
    selection = selection[0] if len(selection) == 1 else tuple(selection)
    out = (selection, flags[:rows], flags[rows:]) if stats else (selection, flags[:rows])
    return (*out, seeds_out[0][0]) if seeded else out


def unpack_mask(words, rows: int, local_tokens: int):
    """numpy: the mask words (int32 ``[words, V, 128]``; byte ``i`` of word
    ``w`` is plane ``4 w + i``'s 0/1) -> the bool mask ``[rows, local_tokens]``."""
    planes = dsa_decode.score_shape(local_tokens, rows)[0]
    words = np.ascontiguousarray(words, np.int32)
    by_plane = words.view(np.uint8).reshape(*words.shape, 4).transpose(0, 3, 1, 2)
    by_plane = by_plane.reshape(-1, *words.shape[1:])[:planes]
    return dsa_decode.scores_by_row(by_plane, rows)[:, :local_tokens] != 0
