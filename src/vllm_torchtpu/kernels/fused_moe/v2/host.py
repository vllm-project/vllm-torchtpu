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
"""Host-side halves of the fused expert-parallel MoE kernel: the layout
constants the two halves share, the routing tables a call builds before it
enters the kernel, and the VMEM accounting that answers whether a build
fits. Nothing here runs inside the Pallas body."""

import enum
import math
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental.pallas import tpu as pltpu

FP8_MAX = 448.0
FP8 = jnp.float8_e4m3fn
# Storage only: there is no four-bit MXU, so each block is widened to e4m3.
FP4 = jnp.float4_e2m1fn
# Default scale block along the contraction axis for a block-scaled weight.
QB4 = 512
# Four-bit values packed per uint32 word along K. The packing is a property
# of the width, not of the element type: any four-bit form packs eight to a
# word the same way.
PACK4 = 8
BF16 = jnp.bfloat16
# Storage only, the same way four-bit weights are: TPU v7, the generation
# this kernel is validated on, takes no integer input on the matrix unit
# (earlier generations do), so an integer weight is widened to
# bf16 one contraction chunk at a time before it is contracted. The format
# buys weight bytes and weight bandwidth, not matmul work.
INT8 = jnp.int8
# The contraction chunk integer weights widen in. It has to divide both
# matmuls' contractions, and the acceptance check says so.
WIDEN_KCHUNK = 512
# How far ahead of the expert being computed the next weight refill goes
# out: at expert e's head the kernel issues the refill for expert e + 2.
# Two is a schedule choice -- one refill in flight per weight buffer, one
# expert of slack -- not a hardware fact, which is why it is tunable.
#
# It is the CEILING a build starts from, not the distance a build runs at.
# Every slot of runway is a whole expert's weights held in VMEM, so whether
# a shape can afford the distance is a property of THAT SHAPE and not of the
# schedule: `fit_weight_slots` starts here and steps the distance down one
# at a time until the build's buffers fit under the budget.
#
# Zero is the useful other end: no runway at all, one weight slot, an expert
# starting its own weights at its head and waiting on them.
MAX_WEIGHT_PREFETCH_DISTANCE = 2


def nbuf_for(distance):
    """Weight buffer slots a prefetch distance needs.

    A refill writes its slot while the readers of the prefetch distance's
    worth of earlier experts are still live, so the slot count has to exceed
    the distance for all of them to stay distinct. At distance zero there are
    no earlier readers to stay clear of and the one slot is the expert's own.

    This relation IS what a distance costs, and it is written once here
    rather than at each build, because the two numbers travel together
    everywhere: a build that lowered one and kept the other would either
    overwrite a slab a live reader is still contracting against or pay VMEM
    for a slot nothing addresses.
    """
    return distance + 1


MAX_NBUF = nbuf_for(MAX_WEIGHT_PREFETCH_DISTANCE)
# Every transport moves whole blocks of this many rows; dynamic DMA offsets
# are block-aligned. It is also the padding each (expert, dest) run rounds up
# to, so it sets how many rows the gather fetches, the FFN computes and the
# transport moves that no token asked for -- half the arrival buffer at the
# decode bucket is this padding. It has to stay a power of two (ROWBLK_SHIFT)
# and small enough for the routing tables' alignment slot field (the check in
# refuse_bad_plan_args, which is an upper bound only).
ROWBLK = 2
# A token row is a whole number of 128-lane blocks: the lane count of the
# vector unit this kernel is built for.
HIDDEN_LANE_BLOCK = 128
# The token-gather table stays in HBM and is streamed through two scalar-memory
# windows. One window covers this many activation tiles. Grouping amortizes the
# metadata DMA, but the DMA is latency and not bandwidth: a window per tile is
# a smaller round trip at an expert's head, and every window after the first is
# started a tile ahead by the group-boundary path rather than waited for.
TOKEN_GATHER_TILES_PER_WINDOW = 1
# HBM int32 rows are tiled in 128-element units. Expert slabs are only
# ROWBLK-aligned, so a window may start up to 120 rows before its logical base
# and needs one extra HBM tile of overfetch.
TOKEN_GATHER_DMA_ALIGNMENT = HIDDEN_LANE_BLOCK
# The most of those blocks the kernel's row staging holds.
HIDDEN_MAX_BLOCKS = 64
# The share of the chip's VMEM the kernel may claim.
VMEM_FRACTION = 0.98
# The routing tables pack an arrival position and an alignment slot into
# one word as position * this + slot, so the slot field is this wide and
# the alignment slots a mesh needs have to fit under it.
ALIGNMENT_SLOT_FIELD = 64
# The widest block the routing tables bin routed pairs over. A rank pass
# inside a block is quadratic in it and the per-block tables it sizes scale
# the other way, which is why the value sits at the flat bottom of a U
# rather than at either end.
MAX_ROUTING_BLOCK = 256
# The window the SHARDED plan's rank pass self-compares over. A pair's rank
# inside its routing block is its rank inside a `window`-wide sub-block plus
# the same-expert pairs in earlier sub-blocks, and that second term is a
# prefix of the sub-block histogram which every consumer already folds into
# its per-block table. So the quadratic term costs `pairs * window` rather
# than `pairs * block` while the tables keep the block width. It changes no
# table the kernel reads.
ROUTING_WINDOW = 32
# Below this many routed pairs per shard the plan's cost is its operation
# COUNT, not its element count -- at the decode buckets it is ~35 small
# operations with no hot spot -- so the window's extra prefix tables cost
# more than its quadratic term saves and the block-wide pass is kept. A cost
# model put the crossover between 2560 pairs (4.9 model us for five more
# entry operations) and 10240 (67 for five); on device it pays from 2048 on
# MiniMax-M3.1's SP prefill steps (the only model this value was measured
# on): the block-wide passes take 5.2 us a layer at 2048 pairs and 29 us at
# 3072 (three passes with the pre-sum lists), against ~1 us windowed at
# 4096.
ROUTING_WINDOW_MIN_PAIRS = 2048


def pow2_shift(m, what):
    """The shift a division by `m` is, refusing anything else by name.

    The plan divides and takes remainders by these widths often enough
    that the arithmetic is worth writing as what it is. That rewrite is
    only an identity while the width is a power of two, so the condition
    is checked here, once, at import: a width that stopped being one
    would otherwise turn every rewritten site into silent wrong
    arithmetic rather than an error.
    """
    if m <= 0 or (m & (m - 1)):
        raise ValueError(
            f"{what} is {m}, which is not a power of two. The routing "
            "plan writes its divisions and remainders by this width as a "
            "shift and a mask, which is an identity only for a power of "
            "two, so this width cannot be changed without restoring the "
            "division at every site that reads these constants."
        )
    return m.bit_length() - 1


# A floor division by a power of two IS an arithmetic right shift and a
# remainder by one IS a bitwise and, for every int32 including negatives:
# both round toward negative infinity and both give the non-negative
# residue. So these are spellings of the same integer, not an assumption
# about the sign of anything the plan computes. Written out, they cost a
# shift or a mask; left as a division, they cost that plus the fixup a
# signed division owes, which this compiler emits and cannot fold away.
ROWBLK_SHIFT = pow2_shift(ROWBLK, "ROWBLK")
SLOT_FIELD_SHIFT = pow2_shift(ALIGNMENT_SLOT_FIELD, "ALIGNMENT_SLOT_FIELD")
SLOT_FIELD_MASK = ALIGNMENT_SLOT_FIELD - 1
# out_vm and its scale mirror are double-buffered: one tile computes into
# one parity while the previous tile's commit drains out of the other.
OUT_PARITIES = 2
# The widened view of a weight chunk a format has to widen -- a four-bit
# k-block to fp8, an integer contraction chunk to bf16 -- is double-
# buffered, so the next chunk widens while the current one feeds the MXU.
WIDENED_BLOCK_BUFFERS = 2
# The wire's scale mirror carries one f32 per row and is indexed by the
# TILE the row was computed in: one 128-lane SUBLANE of the mirror holds a
# whole tile's scales, and a run's scales are the sublanes of the tiles it
# spans. Mosaic refuses a DMA slice whose offset is not tile-aligned, so a
# transport can only address a mirror one sublane at a time however the
# array is shaped or typed -- 512 bytes either way. The only question is how
# many scales share those bytes: `tile_m` of them here, ROWBLK of them for a
# [blocks, ROWBLK] mirror.


def align_up(v, m):
    return -(-v // m) * m


def token_gather_window_rows(tile_m):
    """Int32 rows in one aligned HBM-to-SMEM token-gather window."""
    return TOKEN_GATHER_TILES_PER_WINDOW * tile_m + TOKEN_GATHER_DMA_ALIGNMENT


def token_gather_smem_bytes(tile_m):
    """Fixed scalar-memory footprint of the two token-gather windows."""
    return 2 * token_gather_window_rows(tile_m) * jnp.dtype(jnp.int32).itemsize


def mirror_run_tiles(run_start, run_rows, tile_m):
    """Mirror sublanes a run owns: the source tiles its rows fall in."""
    shift = pow2_shift(tile_m, "tile_m")
    last = run_start + jnp.maximum(run_rows, 1) - 1
    return jnp.where(
        run_rows > 0,
        jnp.right_shift(last, shift) - jnp.right_shift(run_start, shift) + 1,
        0,
    )


def contrib_mirror_rows(rows_alloc, g_local, tile_m):
    """Sublanes the contribution mirror needs.

    An expert's tiles start at the tile its slab rows start in, plus two
    sublanes of slack per expert: that is what makes the base a shift of the
    expert's slab base rather than a table, and two is enough because
    ceil(rows / tile_m) never exceeds (rows >> shift) + 1 while the next
    expert's base moves on by at least that much plus two.
    """
    return rows_alloc // tile_m + 2 * g_local + 2


def arrival_mirror_rows(recv_rows, e_total, tile_m):
    """Sublanes the arrival mirror needs, on the same slack rule."""
    return recv_rows // tile_m + 2 * e_total + 2


def row_lane_blocks(hidden):
    """Lane blocks one token row is staged as: a row is (this many, 128)."""
    return hidden // HIDDEN_LANE_BLOCK


# A 32-bit word holds this many eight-bit elements.
BYTES_PER_WORD = 4


def lhs_word_rows(hidden, act_dtype):
    """(word rows, word-row stride) of one staged token row where the rows
    are eight-bit and staged as 32-bit words, else None.

    An eight-bit token row [lane blocks, 128] packs four consecutive lane
    blocks per word, so it is [lane blocks / 4, 128] words. Staged at a
    stride of whole 32-bit sublane tiles, the same word row of consecutive
    tokens is one strided vector load, and the matrix unit's operand is a
    byte extraction of those words instead of a sublane relayout of the
    rows.
    """
    blocks = row_lane_blocks(hidden)
    if jnp.dtype(act_dtype).itemsize != 1 or blocks % BYTES_PER_WORD:
        return None
    words = blocks // BYTES_PER_WORD
    # A tile's live rows are a whole number of ROWBLK, so its words are a
    # whole number of sublane tiles only when ROWBLK rows of words are.
    if ROWBLK * words % U32_SUBLANE_TILE:
        return None
    return words, align_up(words, U32_SUBLANE_TILE)


def out_word_rows(hidden, wire_dtype):
    """Word rows of one staged wire row where the wire is sixteen-bit and
    the row is staged as 32-bit words, else None: [lane blocks, 128] packs
    two consecutive lane blocks per word, so a tile's rows are written as
    word pairs of its result columns, a strided store per pair, instead of
    relayed out as rows."""
    blocks = row_lane_blocks(hidden)
    # The rows are addressed through a flat [rows * words, 128] view of the
    # staging, which is contiguous only at a whole number of sublane tiles
    # per row.
    if jnp.dtype(wire_dtype).itemsize != 2 or blocks % (2 * U32_SUBLANE_TILE):
        return None
    return blocks // 2


def act_scale_slab_rows(rows_alloc):
    """Sublanes the activation row-scale slab is handed to the kernel as.

    The slab is one f32 per slab row, and a column of them is the wrong
    thing to ship: a [rows, 1] array is padded out to a full lane block on
    the way to the kernel, so building it costs a copy of the padded array
    and that copy grows with the row count. The dense [rows / lanes, lanes]
    view holds the same bytes in the same order -- a lane block of f32 is
    exactly the tile the flat array is already laid out in -- so the layer
    hands the kernel that view and pays nothing to build it.

    ONE ROW MORE than the slab needs. The kernel reads a tile's scales as
    the sublanes its first row falls in, and a tile whose first row is not
    on a lane-block boundary reaches into the next sublane; at the last
    tile that sublane is past the slab. Bounds checks are off in this
    kernel, so the row exists rather than being trusted not to be read.
    Nothing selects from it: the rows it carries are past the slab's last.
    """
    return align_up(rows_alloc, HIDDEN_LANE_BLOCK) // HIDDEN_LANE_BLOCK + 1


def act_scale_window_rows(tile_m):
    """Sublanes of the scale slab one tile of `tile_m` rows can touch."""
    return align_up(tile_m, HIDDEN_LANE_BLOCK) // HIDDEN_LANE_BLOCK + 1


class WeightFormat(str, enum.Enum):
    """The weight formats the kernel takes, one member per accepted form.

    A member IS its own spelling: the value is the word the format has
    always been called by, and __str__ and __repr__ render that word, so a
    kernel name, a log line, a cache key and a refusal read exactly what
    they read when the format was a bare string. The point of the type is
    that a format now has one declaration to spell it, and a caller naming
    one that does not exist is refused by the table below rather than
    carried as far as the first comparison that quietly fails.
    """

    FP8 = "fp8"
    FP4 = "fp4"
    INT8 = "int8"
    BF16 = "bf16"

    def __str__(self):
        return self.value

    def __repr__(self):
        return repr(self.value)


class WeightForm(NamedTuple):
    """One weight format the kernel takes, and everything that follows it.

    A caller names a format; every other element type in the layer is read
    off this record rather than written down where it is used, so there is
    one place that says what a format implies.

    scale_layout is the layout of the weight scales the caller supplies:
    "per_channel" is one f32 per output channel of each matmul,
    "per_contraction_block" one per (contraction block, output channel), and
    "none" is an unquantized weight that carries no scales at all.

    act_dtype is what token rows are staged and contracted in and act_max is
    the peak they are row-quantized against, or None where they are carried
    as they arrive. wire_dtype is what a computed result row crosses the
    transport in; it follows the activation format, because an arrival row
    re-enters its token owner's sum as one more term of the same kind.
    """

    name: WeightFormat
    weight_dtype: jax.typing.DTypeLike
    act_dtype: object
    act_max: object
    scale_layout: str
    wire_dtype: object

    @property
    def has_scales(self):
        """Whether the caller supplies weight scales at all."""
        return self.scale_layout != "none"

    @property
    def quantized_activations(self):
        """Whether token rows are quantized, and so carry a row scale."""
        return self.act_max is not None


# The accepted (weight dtype, weight-scale layout) pairs. A weight element
# type outside this table is refused by name rather than reinterpreted, and
# a refusal lists these keys, so a caller is told what IS accepted.
#
# Two four-bit forms are deliberately absent. Integer-four has no scale
# layout here and no widening; and a four-bit block of 32, which the common
# mixed-format layout uses, is refused by the packed-weight row tile rather
# than by this table: eight values pack into a 32-bit word and those words
# tile to eight sublanes, so a block is a whole number of 64 rows or it is
# not addressable at all.
#
# Only the ELEMENT TYPE is fp4-specific. The packing, the block geometry,
# the staging and the transport are four-bit generic, and the block-scaled
# FFN body contracts whatever the reader hands it, so a block-scaled
# integer-four form would be one more row here plus the bitcast and widening
# target in the block reader -- the body itself would be reused verbatim.
WEIGHT_FORMS = {
    WeightFormat.FP8: WeightForm(
        WeightFormat.FP8, FP8, FP8, FP8_MAX, "per_channel", FP8
    ),
    WeightFormat.FP4: WeightForm(
        WeightFormat.FP4, FP4, FP8, FP8_MAX, "per_contraction_block", FP8
    ),
    WeightFormat.INT8: WeightForm(
        WeightFormat.INT8, INT8, BF16, None, "per_channel", BF16
    ),
    WeightFormat.BF16: WeightForm(WeightFormat.BF16, BF16, BF16, None, "none", BF16),
}

WEIGHT_FORMAT_NAMES = tuple(WEIGHT_FORMS)


def weight_form(weight_format, wire_dtype=None):
    """The record for a format; raises naming the accepted set.

    ``wire_dtype`` BF16 overrides an eight-bit wire: result rows then cross
    the transport unquantized (their scale mirror is all ones), for a model
    whose combine must stay in bf16. None keeps the format's own wire.
    """
    try:
        form = WEIGHT_FORMS[WeightFormat(weight_format)]
    except ValueError:
        raise NotImplementedError(
            f"the fused EP MoE kernel takes weight formats "
            f"{WEIGHT_FORMAT_NAMES}; got {weight_format!r}"
        ) from None
    if wire_dtype is None or jnp.dtype(wire_dtype) == jnp.dtype(form.wire_dtype):
        return form
    if jnp.dtype(wire_dtype) != jnp.dtype(BF16):
        raise NotImplementedError(
            f"the fused EP MoE wire is the format's own or bf16; got {wire_dtype!r}"
        )
    return form._replace(wire_dtype=BF16)


def weight_format_of_dtype(dtype):
    """The format carrying this weight element type, or None.

    This is the one place a format is DERIVED rather than named, so it is
    also the one place the enum is constructed from something outside it;
    everything downstream carries the member this returns.
    """
    for weight_format, form in WEIGHT_FORMS.items():
        if jnp.dtype(form.weight_dtype) == jnp.dtype(dtype):
            return WeightFormat(weight_format)
    return None


def ragged_stride_bound(num_tokens, topk, e_total, capacity):
    """Per-shard slab rows the no-drop worst case needs: every routed row
    landing on one shard, the row-block alignment padding and one
    tile-height tail-read window.

    This value is part of the built kernel's cache key, and it is a function
    of the TOKEN BUCKET, so the growth law of that cache is: one Pallas
    program per compiled token bucket, times the weight formats a process
    serves, times the four combinations of the two optional expert biases,
    times the fused activations. A deployment on exponential buckets to
    32768 compiles a handful; one that sets a fixed bucket padding gap
    compiles roughly the span divided by that gap. The cache is unbounded
    and holds every one for the life of the process, so a deployment that
    widens its bucket set pays in host memory and in boot time, and the
    build logs its size on every insert.

    The bound is a MINIMUM, so rounding it up to a coarser bucket spacing
    would collapse that cardinality without changing what the kernel
    computes. That is a design change rather than a bound, and it is not
    made here.
    """
    return align_up(num_tokens * topk + (ROWBLK - 1) * e_total + capacity, capacity)


def gather_clamp_bounds(T):
    """The (low, high) token numbers the routing gather table is clipped to.

    A function rather than an expression inside build_routing_tables so the
    bound has a witness: the interesting value is T = 0, which the table
    builder refuses before it gets here, so nothing that goes through the
    builder can check what this returns there.

    Both bounds matter, and the upper one has to be floored at zero to say
    anything at all. At T = 0 the natural bound is T - 1 = -1, and numpy --
    which jax follows -- makes a lower bound above the upper bound yield the
    UPPER bound, so clipping to (0, -1) returns -1 for every entry: the one
    line that exists to keep the gather in bounds is what puts it out of
    them, and bounds checks are off by construction so nothing downstream
    re-checks. At every T the builder accepts this is the identical pair it
    always was.
    """
    return 0, max(T - 1, 0)


def routing_block(t_local, topk):
    """The widest power-of-two block dividing this shard's routed pairs."""
    b = MAX_ROUTING_BLOCK
    while (t_local * topk) % b:
        b //= 2
    return b


class RoutingTables(NamedTuple):
    """Where every routed (token, expert) pair computes, and where it lands.

    One shard's kernel operands are cut from these by the three shard_
    functions below, which is why the whole set is replicated rather than
    sharded.
    """

    # [T, K]: the arrival row each token's k-th selection comes back on.
    arrival_row: jax.Array
    # [T, K]: the arrival MIRROR element that row's scale comes back in.
    mirror_row: jax.Array
    # [E, ep]: mirror sublanes one (expert, dest) push carries.
    run_tiles: jax.Array
    # [T * K]: the slab row each routed pair computes on.
    slab_row: jax.Array
    # [E, ep]: true rows of expert e whose tokens shard d owns.
    run_rows: jax.Array
    # [E, ep]: the same runs, each padded up to a whole ROWBLK.
    run_rows_aligned: jax.Array
    # [E, ep]: where each padded run starts inside its expert's slab.
    run_start_aligned: jax.Array
    # [source, g, dest]: rows one (expert, dest) push carries.
    region_rows: jax.Array
    # [dest, source, g]: the arrival row that push lands on.
    recv_base: jax.Array
    # [dest]: arrival rows a shard receives, its own rows included.
    recv_rows: jax.Array
    # [E]: padded rows per expert.
    expert_rows_aligned: jax.Array
    # [E]: where each expert's slab starts.
    expert_base: jax.Array
    # Slab rows one shard is allocated.
    rows_alloc: int

    @property
    def pair_grid(self):
        """(tokens, selections) the plan was built over."""
        return self.arrival_row.shape


def _lookup_per_pair(table, expert_blocks, bins):
    """``table[b, expert_blocks[b, i]]`` -- one value per routed pair.

    The one-hot select-and-sum spelling is deliberate. At the served shape,
    lowering this lookup as a gather cuts FLOPs but increases device traffic
    by more than an order of magnitude.
    """
    return jnp.sum(
        jnp.where(
            expert_blocks[:, :, None] == bins[None, None, :], table[:, None, :], 0
        ),
        axis=2,
    )


def run_slot_order(source, ep, wire_hops=None):
    """[ep, ep] bool: `before[d', d]`, whether shard `source`'s run for dest d'
    sits ahead of its run for dest d inside an expert slab.

    A source lays its runs out from the dest after itself round to itself,
    so its own-dest run (no fabric) comes last and the dest its last remote
    rows go to differs from source to source. In dest order 0..ep-1 every
    source computed the rows of the highest-index owners last, so the
    arrivals still on the wire when the kernel's compute ends all converged
    on those owners' links. `wire_hops` ([ep][ep] chip-link hops between
    shards, static) puts the farthest dests first and the source's own chip
    last, so the rows a visit computes last take the shortest way. `source`
    may be traced."""
    d = jnp.arange(ep, dtype=jnp.int32)
    key = lax.rem(d - source - 1 + 2 * ep, jnp.int32(ep))
    if wire_hops is not None:
        hops = jnp.asarray(wire_hops, jnp.int32)[source]
        key = key + (jnp.max(hops) - hops) * ep
    key = jnp.where(d == source, jnp.int32(2**30), key)
    return key[:, None] < key[None, :]


def run_starts(run_rows, *, ep, wire_hops=None):
    """[E, ep]: where each (expert, dest) run starts inside its expert's
    slab, in each expert's source order (`run_slot_order`); run_rows [E, ep].
    Experts shard contiguously, as both plan builders lay them out: expert e's
    home shard is e // g_local."""
    e_total = run_rows.shape[0]
    g_local = e_total // ep
    source = jnp.arange(e_total, dtype=jnp.int32) // g_local
    before = jax.vmap(run_slot_order, in_axes=(0, None, None))(
        source, ep, wire_hops
    )  # [E, d', d]
    return jnp.sum(jnp.where(before, run_rows[:, :, None], 0), axis=1)


def mesh_wire_hops(devices):
    """[ep][ep] chip coordinate distances between the devices of an
    expert-parallel mesh axis, in mesh order (`run_slot_order`): 0 between
    the cores of one chip; on a torus it overstates wraparound hops.
    None when a device reports no chip coordinates."""
    try:
        coords = [dev.coords for dev in devices]
    except AttributeError:
        return None
    if any(c is None for c in coords):
        return None
    return tuple(
        tuple(sum(abs(a - b) for a, b in zip(ci, cj)) for cj in coords) for ci in coords
    )


def _refuse_bad_plan_args(T, K, *, e_total, ep, t_local, block, tile_m):
    """Argument checks shared by the replicated and sharded plan builders."""
    n = T * K
    if T < 1:
        raise ValueError(
            "the routing tables need at least one token; an empty batch "
            "builds a gather table with no in-bounds row to clamp to"
        )
    if e_total % ep:
        raise ValueError(
            f"expert count {e_total} is not divisible by the expert-parallel width {ep}"
        )
    if (ROWBLK - 1) * (ep - 1) >= ALIGNMENT_SLOT_FIELD:
        raise ValueError(
            f"ep={ep} needs up to {(ROWBLK - 1) * (ep - 1)} alignment slots "
            f"and the routing tables pack them into {ALIGNMENT_SLOT_FIELD}; "
            f"widths up to {1 + (ALIGNMENT_SLOT_FIELD - 1) // (ROWBLK - 1)} "
            "are representable"
        )
    max_pos = n + (ROWBLK - 1) * e_total
    if max_pos * ALIGNMENT_SLOT_FIELD >= 2**31:
        raise ValueError(
            f"the routing tables would carry up to {max_pos} arrival rows "
            f"per shard, and packing one alongside a {ALIGNMENT_SLOT_FIELD}"
            f"-wide alignment slot holds {2**31 // ALIGNMENT_SLOT_FIELD}: "
            f"past that the two fields corrupt each other silently"
        )
    if n % block:
        raise ValueError(
            f"the {n} routed pairs are not a whole number of "
            f"{block}-pair routing blocks"
        )
    if (t_local * K) % block:
        raise ValueError(
            f"this shard's {t_local * K} routed pairs are not a "
            f"whole number of {block}-pair routing blocks"
        )
    if tile_m % ROWBLK:
        raise ValueError(
            f"tile height {tile_m} is not a whole number of {ROWBLK}-row blocks"
        )


def build_routing_tables(
    topk_idx, *, e_total, ep, t_local, block, tile_m, shard_stride, wire_hops=None
):
    """Assign every routed (token, expert) pair the slab row it computes on."""
    # topk_idx [T, K] i32 expert ids, all-gathered. Rows order by expert then
    # by owning shard in the expert's source order (`run_starts`), each run
    # padded to ROWBLK.
    T, K = topk_idx.shape
    n = T * K
    g_local = e_total // ep
    _refuse_bad_plan_args(
        T, K, e_total=e_total, ep=ep, t_local=t_local, block=block, tile_m=tile_m
    )
    expert_of_pair = topk_idx.reshape(-1).astype(jnp.int32)
    n_blocks = n // block
    expert_blocks = expert_of_pair.reshape(n_blocks, block)
    bins = jnp.arange(e_total, dtype=jnp.int32)

    block_hist = jnp.sum(
        (expert_blocks[:, :, None] == bins[None, None, :]).astype(jnp.int32), axis=1
    )  # [n_blocks, E]
    block_off = jnp.cumsum(block_hist, axis=0) - block_hist  # excl over blocks
    base_per_slot = _lookup_per_pair(
        block_off, expert_blocks, bins
    )  # [n_blocks, block]
    eq = expert_blocks[:, :, None] == expert_blocks[:, None, :]
    tri = jnp.tril(jnp.ones((block, block), dtype=jnp.bool_), k=-1)
    rank = jnp.sum((eq & tri[None]).astype(jnp.int32), axis=2)
    pair_rank = (base_per_slot + rank).reshape(-1)  # [n] rank in its expert

    blocks_per_dest = (t_local * K) // block
    rows_by_dest = block_hist.reshape(ep, blocks_per_dest, e_total).sum(axis=1)
    run_rows = rows_by_dest.T  # [E, ep]
    run_start = jnp.cumsum(run_rows, axis=1) - run_rows  # excl over d

    # Rounding up to a whole block: one add and one mask, where the
    # negate-divide-negate spelling owed a signed division's fixup.
    run_rows_aligned = (run_rows + (ROWBLK - 1)) & jnp.int32(-ROWBLK)
    run_start_aligned = run_starts(run_rows_aligned, ep=ep, wire_hops=wire_hops)
    # pair_rank counts in dest order; a run's rows sit in source order, so
    # the move between the two rides the expert base below and the packed
    # word keeps only the alignment padding, as small as it was.
    run_start_slot = run_starts(run_rows, ep=ep, wire_hops=wire_hops)
    slot_shift = run_start_aligned - run_start_slot  # slot = pair_rank + shift

    # Ragged expert slabs: shard s owns rows [s*stride, (s+1)*stride).
    expert_rows_aligned = run_rows_aligned.sum(axis=1)  # [E] 8-aligned
    if shard_stride % tile_m:
        raise ValueError(
            f"the per-shard slab stride {shard_stride} is not a "
            f"whole number of {tile_m}-row tiles"
        )
    rows_by_shard = expert_rows_aligned.reshape(ep, g_local)
    local_base = jnp.cumsum(rows_by_shard, axis=1) - rows_by_shard  # [s, G]
    expert_base = (
        local_base + (jnp.arange(ep, dtype=jnp.int32)[:, None] * shard_stride)
    ).reshape(e_total)
    rows_alloc = ep * shard_stride

    # Every push is per expert, so a receive region is one (source, expert)
    # run: region_rows is run_rows_aligned read as [source, expert, dest].
    region_rows = run_rows_aligned.reshape(ep, g_local, ep)  # [s, g, d]
    rows_per_dest = region_rows.transpose(2, 0, 1).reshape(ep, ep * g_local)
    recv_base = (jnp.cumsum(rows_per_dest, axis=1) - rows_per_dest).reshape(
        ep, ep, g_local
    )  # [d, s, g]
    recv_rows = rows_per_dest.sum(axis=1)  # [d] incl. self

    pos_shift = recv_base.transpose(1, 2, 0).reshape(e_total, ep) - run_start
    dest_of_block = (jnp.arange(n_blocks, dtype=jnp.int32) * block) // (t_local * K)

    # One packed pass over both shifts; the ragged expert base needs its
    # own select-sum because its value range is too wide for the word.
    packed = pos_shift * ALIGNMENT_SLOT_FIELD + slot_shift
    packed_blocks = jnp.take(packed.T, dest_of_block, axis=0)  # [n_blocks, E]
    packed_sel = _lookup_per_pair(packed_blocks, expert_blocks, bins).reshape(-1)
    base_shift = expert_base[:, None] + run_start_slot - run_start  # [E, ep]
    base_of_pair = _lookup_per_pair(
        jnp.take(base_shift.T, dest_of_block, axis=0), expert_blocks, bins
    ).reshape(-1)
    # Unpacking the two fields of the packed word: the position is the
    # high part and the slot is the low part, which is a shift and a mask.
    pos = pair_rank + jnp.right_shift(packed_sel, SLOT_FIELD_SHIFT)
    slot = pair_rank + (packed_sel & SLOT_FIELD_MASK)

    # The mirror position: the pair's offset within its run, past the lane
    # its source tile's sublane starts on. Its own select-sum -- the packed
    # word above is full.
    run_tiles = mirror_run_tiles(run_start_aligned, run_rows_aligned, tile_m)
    shift = pow2_shift(tile_m, "tile_m")
    rb = recv_base.transpose(1, 2, 0).reshape(e_total, ep)
    mirror_shift = (
        (jnp.right_shift(rb, shift) + 2 * jnp.arange(e_total, dtype=jnp.int32)[:, None])
        * tile_m
        + (run_start_aligned & (tile_m - 1))
        - run_start
    )
    mirror_blocks = jnp.take(mirror_shift.T, dest_of_block, axis=0)
    mirror_row = pair_rank + _lookup_per_pair(
        mirror_blocks, expert_blocks, bins
    ).reshape(-1)

    on_valid = (expert_of_pair >= 0) & (expert_of_pair < e_total)
    slab_row = jnp.where(
        on_valid,
        base_of_pair + slot,
        jnp.int32(off_shard_slab_row(shard_stride, ep)),
    )

    return RoutingTables(
        arrival_row=pos.reshape(T, K),
        mirror_row=mirror_row.reshape(T, K),
        run_tiles=run_tiles,
        slab_row=slab_row,
        run_rows=run_rows,
        run_rows_aligned=run_rows_aligned,
        run_start_aligned=run_start_aligned,
        region_rows=region_rows,
        recv_base=recv_base,
        recv_rows=recv_rows,
        expert_rows_aligned=expert_rows_aligned,
        expert_base=expert_base,
        rows_alloc=rows_alloc,
    )


class ShardRoutingTables(NamedTuple):
    """One shard's complementary slices of the routing plan.

    ``pos`` contains only this shard's token rows. ``slab_row`` contains a
    live row only for this shard's experts and an out-of-range sentinel for
    every other pair. The remaining small tables are shared with
    ``RoutingTables`` and are reconstructed from an ``[ep, e_total]`` count
    table.
    """

    pos: jax.Array
    mirror_pos: jax.Array
    run_tiles: jax.Array
    slab_row: jax.Array
    run_rows: jax.Array
    run_rows_aligned: jax.Array
    run_start_aligned: jax.Array
    region_rows: jax.Array
    recv_base: jax.Array
    recv_rows: jax.Array
    expert_rows_aligned: jax.Array
    expert_base: jax.Array
    rows_alloc: int
    n_tokens: int
    topk: int
    # With pre-summed returns (`presum_absorbed`), the rows each of this
    # shard's (expert, dest) runs pushes [G, ep], and how many of this
    # shard's own pairs arrive inside another pair's row; None without.
    run_rows_pushed: Any = None
    recv_absorbed: Any = None

    @property
    def pair_grid(self):
        return self.n_tokens, self.topk


def off_shard_slab_row(shard_stride, ep):
    """Sentinel beyond both slab destinations after any shard rebasing."""
    return ep * shard_stride + act_scale_slab_rows(shard_stride) * HIDDEN_LANE_BLOCK


def _rank_within_block(expert_blocks, block):
    """``#{j < i : e_j == e_i}`` for each pair in a routing block."""
    eq = expert_blocks[:, :, None] == expert_blocks[:, None, :]
    tri = jnp.tril(jnp.ones((block, block), dtype=jnp.bool_), k=-1)
    return jnp.sum((eq & tri[None]).astype(jnp.int32), axis=2)


def _block_hist(expert_blocks, bins):
    """Number of pairs per routing block and expert bin."""
    return jnp.sum(
        (expert_blocks[:, :, None] == bins[None, None, :]).astype(jnp.int32), axis=1
    )


def pair_block_hist(expert_blocks, e_total):
    """Pairs per routing block and expert, over ``e_total`` bins."""
    return _block_hist(expert_blocks, jnp.arange(e_total, dtype=jnp.int32))


def rank_window(block, shard_pairs):
    """The width the rank pass self-compares over, `block` where it pays."""
    if shard_pairs < ROUTING_WINDOW_MIN_PAIRS:
        return block
    w = ROUTING_WINDOW
    while block % w:
        w //= 2
    return w


def _per_sub_block(x, window):
    """``x[b, sub, ...]`` read back as ``x[b, pair, ...]``.

    Index arithmetic, not data movement: the sub-block axis is expanded over
    the pairs that share it and merged away again, both inside whatever
    fusion consumes the result. Materialising a ``[.., sub, window, ..]``
    array instead would pad a 32-wide minor axis out to a 128-lane tile.
    """
    n_blocks, n_sub = x.shape[:2]
    tail = x.shape[2:]
    return jnp.broadcast_to(x[:, :, None], (n_blocks, n_sub, window) + tail).reshape(
        n_blocks, n_sub * window, *tail
    )


def _rank_within_window(expert_blocks, window):
    """``#{j < i : e_j == e_i}`` over i's sub-block rather than its block.

    The block-wide pass compares every pair against every other pair in the
    block, which is ``pairs * block`` element-ops; restricting the comparison
    to a ``window``-wide sub-block makes it ``pairs * window``. What the
    window drops -- same-expert pairs in earlier sub-blocks -- is what
    ``_window_table`` folds into the table the consumer looks up.
    """
    n_blocks, block = expert_blocks.shape
    if window == block:
        return _rank_within_block(expert_blocks, block)
    peers = _per_sub_block(
        expert_blocks.reshape(n_blocks, block // window, window), window
    )
    lower = (
        jnp.arange(window, dtype=jnp.int32)[None, :]
        < jnp.arange(block, dtype=jnp.int32)[:, None] % window
    )
    return jnp.sum(
        ((expert_blocks[:, :, None] == peers) & lower[None]).astype(jnp.int32), axis=2
    )


def _window_hist(expert_blocks, bins, window):
    """Pairs per (routing block, sub-block, expert bin).

    An unsplit block keeps ``_block_hist``'s own pass under a unit sub-block
    axis, so the emitted program is the unsplit one exactly.
    """
    n_blocks, block = expert_blocks.shape
    if window == block:
        return _block_hist(expert_blocks, bins)[:, None, :]
    eb = expert_blocks.reshape(n_blocks, block // window, window)
    return jnp.sum(
        (eb[:, :, :, None] == bins[None, None, None, :]).astype(jnp.int32), axis=2
    )


def _over_sub_blocks(window_hist):
    """The per-block histogram a sub-block histogram refines."""
    return window_hist[:, 0] if window_hist.shape[1] == 1 else window_hist.sum(axis=1)


def _window_table(table, window_hist):
    """A per-block plan table resolved per sub-block, for the lookup.

    The part of the rank a window drops -- same-expert pairs in earlier
    sub-blocks of the pair's own block -- is added here, on the small table,
    rather than to the per-pair result. It is a strictly-lower-triangular
    select-sum and not a cumsum: the sub-block axis is a handful of elements
    long and ``jnp.cumsum`` lowers it to a reduce-window, which becomes a
    module of its own that the entry cost model prices at nothing and the
    schedule pays for anyway.
    """
    n_sub = window_hist.shape[1]
    if n_sub == 1:
        return table[:, None, :]
    tri = jnp.tril(jnp.ones((n_sub, n_sub), dtype=jnp.bool_), k=-1)
    return table[:, None, :] + jnp.sum(
        jnp.where(tri[None, :, :, None], window_hist[:, None, :, :], 0), axis=2
    )


def _lookup_per_sub_pair(table, expert_blocks, bins, window):
    """``table[b, i // window, expert_blocks[b, i]]`` -- one value per pair.

    ``_lookup_per_pair`` with the table resolved per sub-block as well as per
    block. The one-hot summed over is the same size and the result keeps the
    ``[n_blocks, block]`` shape, so the finer table costs nothing.
    """
    if table.shape[1] == 1:
        return _lookup_per_pair(table[:, 0], expert_blocks, bins)
    return jnp.sum(
        jnp.where(
            expert_blocks[:, :, None] == bins[None, None, :],
            _per_sub_block(table, window),
            0,
        ),
        axis=2,
    )


class GatheredPairs(NamedTuple):
    """The routing exchange, already unpacked by the caller.

    ``expert_blocks`` is the gathered ``[n_blocks, block]`` pair grid,
    ``local_blocks`` this shard's own ``[blocks_per_dest, block]`` slice of
    it, ``block_hist`` that slice's per-block expert histogram and
    ``rows_by_dest`` the exchanged ``[ep, e_total]`` count table. A caller
    that carries the count row inside the routing all-gather holds all four
    already, and handing them over removes this builder's own collective and
    the ``[T, topk]`` selection array it would otherwise reshape.
    """

    expert_blocks: jax.Array
    local_blocks: jax.Array
    block_hist: jax.Array
    rows_by_dest: jax.Array
    n_tokens: int
    topk: int


def build_routing_tables_sharded(
    topk_idx,
    me,
    *,
    e_total,
    ep,
    t_local,
    block,
    tile_m,
    shard_stride,
    all_gather_rows=None,
    gathered=None,
    absorbed=None,
    relayed=None,
    wire_hops=None,
):
    """Build only the routing-plan slices consumed by shard ``me``.

    The replicated builder performs four one-hot passes over
    ``T * topk * e_total`` on every rank. The two large outputs are consumed
    in complementary slices: arrival positions need this rank's token block
    over all experts, while slab rows need all tokens over this rank's local
    experts. This builder computes those two 1/ep slices and exchanges only a
    ``[1, e_total]`` i32 count row (2 KiB at Qwen's 512 experts).

    That exchange is this builder's own ``all_gather_rows`` collective.
    ``gathered`` supplies it instead, from a caller that folded the count row
    into the routing all-gather it was already paying for; ``topk_idx`` is
    then unused. Every table below is identical either way.

    ``absorbed`` [T, K] (`presum_absorbed`) moves each (expert, dest) run's
    absorbed pairs behind its pushed ones and takes them out of the arrival
    positions: they come back inside their absorber's row. Run lengths, run
    starts and every arrival region keep their aligned sizes.

    ``relayed`` [T, K] (`presum_absorbed`'s, a subset of ``absorbed``) puts
    the pairs the sibling core adds behind the run's other absorbed pairs, so
    each run's relays are one contiguous stretch of its slab rows.
    """
    if relayed is not None and absorbed is None:
        raise ValueError("relayed pairs are a subset of the absorbed ones")
    if (gathered is None) == (all_gather_rows is None):
        raise ValueError("pass exactly one of all_gather_rows and gathered")
    T, K = topk_idx.shape if gathered is None else (gathered.n_tokens, gathered.topk)
    n = T * K
    g_local = e_total // ep
    _refuse_bad_plan_args(
        T, K, e_total=e_total, ep=ep, t_local=t_local, block=block, tile_m=tile_m
    )
    if shard_stride % tile_m:
        raise ValueError(
            f"the per-shard slab stride {shard_stride} is not a "
            f"whole number of {tile_m}-row tiles"
        )

    n_blocks = n // block
    blocks_per_dest = (t_local * K) // block
    expert_blocks = (
        topk_idx.reshape(-1).astype(jnp.int32).reshape(n_blocks, block)
        if gathered is None
        else gathered.expert_blocks
    )
    bins = jnp.arange(e_total, dtype=jnp.int32)
    window = rank_window(block, blocks_per_dest * block)

    # This rank's token block across every expert. Its histogram row is the
    # only non-local input needed by the small-table reconstruction below.
    if gathered is None:
        my_blocks = lax.dynamic_slice(
            expert_blocks, (me * blocks_per_dest, 0), (blocks_per_dest, block)
        )
        my_hist = _block_hist(my_blocks, bins)
        assert all_gather_rows is not None
        rows_by_dest = all_gather_rows(my_hist.sum(axis=0, keepdims=True))
    else:
        my_blocks, my_hist = gathered.local_blocks, gathered.block_hist
        rows_by_dest = gathered.rows_by_dest
    recv_absorbed = None
    if absorbed is not None:
        absorbed_blocks = absorbed.reshape(n_blocks, block)
        my_absorbed = lax.dynamic_slice(
            absorbed_blocks, (me * blocks_per_dest, 0), (blocks_per_dest, block)
        )
        # An absorbed pair lands in no arrival row of its own: out of every
        # expert bin, as a padding row is.
        my_blocks = jnp.where(my_absorbed, jnp.int32(e_total), my_blocks)
        my_hist = _block_hist(my_blocks, bins)
        recv_absorbed = my_absorbed.astype(jnp.int32).sum()
    my_off = jnp.cumsum(my_hist, axis=0) - my_hist

    run_rows = rows_by_dest.T
    run_rows_aligned = (run_rows + (ROWBLK - 1)) & jnp.int32(-ROWBLK)
    run_start_aligned = run_starts(run_rows_aligned, ep=ep, wire_hops=wire_hops)
    expert_rows_aligned = run_rows_aligned.sum(axis=1)
    rows_by_shard = expert_rows_aligned.reshape(ep, g_local)
    local_base = jnp.cumsum(rows_by_shard, axis=1) - rows_by_shard
    expert_base = (
        local_base + (jnp.arange(ep, dtype=jnp.int32)[:, None] * shard_stride)
    ).reshape(e_total)
    region_rows = run_rows_aligned.reshape(ep, g_local, ep)
    rows_per_dest = region_rows.transpose(2, 0, 1).reshape(ep, ep * g_local)
    recv_base = (jnp.cumsum(rows_per_dest, axis=1) - rows_per_dest).reshape(
        ep, ep, g_local
    )
    recv_rows = rows_per_dest.sum(axis=1)

    # For a pair in this rank's token block the source prefix cancels from
    # the arrival row, leaving the destination receive base plus its offset
    # within the source's expert run.
    my_recv_base = lax.dynamic_slice(recv_base, (me, 0, 0), (1, ep, g_local)).reshape(
        e_total
    )
    pos_table = my_off + my_recv_base[None, :]
    # The rank pass this consumer needs is the block-wide one restricted to
    # this rank's own blocks, which is that pass over those blocks alone.
    my_rank = _rank_within_block(my_blocks, block)
    pos = (_lookup_per_pair(pos_table, my_blocks, bins) + my_rank).reshape(t_local, K)

    # The mirror position of the same pair: its offset within the run, past
    # the lane its source tile's sublane starts on. Same shape of lookup as
    # `pos`, over the one-hot the compiler shares between them.
    run_tiles = mirror_run_tiles(run_start_aligned, run_rows_aligned, tile_m)
    shift = pow2_shift(tile_m, "tile_m")
    my_run_start = lax.dynamic_slice(run_start_aligned, (0, me), (e_total, 1)).reshape(
        e_total
    )
    mirror_table = (
        my_off
        + (
            (
                jnp.right_shift(my_recv_base, shift)
                + 2 * jnp.arange(e_total, dtype=jnp.int32)
            )
            * tile_m
            + (my_run_start & (tile_m - 1))
        )[None, :]
    )
    mirror_pos = (_lookup_per_pair(mirror_table, my_blocks, bins) + my_rank).reshape(
        t_local, K
    )

    # Across all tokens, compute offsets only for this rank's local experts.
    first = me * g_local
    my_experts = first + jnp.arange(g_local, dtype=jnp.int32)
    run_rows_pushed = None
    if absorbed is None:
        keys, key_bins = expert_blocks, my_experts
    else:
        # Absorbed pairs rank as their own class of each expert, placed
        # behind the run's pushed rows; relayed ones as a third, behind those.
        valid = (expert_blocks >= 0) & (expert_blocks < e_total)
        cls = absorbed_blocks.astype(jnp.int32)
        if relayed is not None:
            cls = cls + relayed.reshape(n_blocks, block).astype(jnp.int32)
        n_cls = 2 if relayed is None else 3
        keys = jnp.where(valid, expert_blocks + cls * e_total, -1)
        key_bins = jnp.concatenate([my_experts + c * e_total for c in range(n_cls)])
    win_hist = _window_hist(keys, key_bins, window)
    hist_mine = _over_sub_blocks(win_hist)
    by_source = hist_mine.reshape(ep, blocks_per_dest, key_bins.shape[0])
    off_in_source = jnp.cumsum(by_source, axis=1) - by_source
    run_base = (
        lax.dynamic_slice(expert_base, (first,), (g_local,))[None, :]
        + lax.dynamic_slice(run_start_aligned, (first, 0), (g_local, ep)).T
    )
    if absorbed is not None:
        per_class = by_source.sum(axis=1)  # [dest, classes * G]
        run_rows_pushed = per_class[:, :g_local].T
        bases = [run_base]
        for c in range(1, key_bins.shape[0] // g_local):
            bases.append(bases[-1] + per_class[:, (c - 1) * g_local : c * g_local])
        run_base = jnp.concatenate(bases, axis=1)
    row_table = _window_table(
        (off_in_source + run_base[:, None, :]).reshape(n_blocks, key_bins.shape[0]),
        win_hist,
    )
    on_me = (expert_blocks >= first) & (expert_blocks < first + g_local)
    my_row = _lookup_per_sub_pair(row_table, keys, key_bins, window) + (
        _rank_within_window(keys, window)
    )
    slab_row = jnp.where(
        on_me, my_row, jnp.int32(off_shard_slab_row(shard_stride, ep))
    ).reshape(-1)

    return ShardRoutingTables(
        pos=pos,
        mirror_pos=mirror_pos,
        run_tiles=run_tiles,
        slab_row=slab_row,
        run_rows=run_rows,
        run_rows_aligned=run_rows_aligned,
        run_start_aligned=run_start_aligned,
        region_rows=region_rows,
        recv_base=recv_base,
        recv_rows=recv_rows,
        expert_rows_aligned=expert_rows_aligned,
        expert_base=expert_base,
        rows_alloc=ep * shard_stride,
        n_tokens=T,
        topk=K,
        run_rows_pushed=run_rows_pushed,
        recv_absorbed=recv_absorbed,
    )


def shard_expert_slabs(routing, me, *, e_total, ep):
    """Shard `me`'s local experts: (rows, slab start) i32 [G], in row units."""
    g_local = e_total // ep
    rows = lax.dynamic_slice(routing.expert_rows_aligned, (me * g_local,), (g_local,))
    base_g = lax.dynamic_slice(routing.expert_base, (me * g_local,), (g_local,))
    base = base_g - base_g[0]
    return rows.astype(jnp.int32), base.astype(jnp.int32)


def local_slab_rows(routing, me, *, shard_stride):
    """`routing.slab_row` rebased onto shard `me`'s own slab.

    A pair that computes on another shard is sent past the end of this
    shard's slab, so a scatter through this index carrying mode="drop"
    writes only the rows this shard will read. The off-shard pairs are
    dropped rather than accumulated onto a sink row, because every shard but
    one owns most of the pairs and a sink would take (ep - 1) / ep of them
    as write conflicts on a single row.

    The index is never negative: a row below this shard's slab is mapped to
    shard_stride, not to a negative offset, because jax indexing wraps a
    negative index around the destination instead of dropping it.
    """
    base = me * shard_stride
    return jnp.where(
        routing.slab_row < base, jnp.int32(shard_stride), routing.slab_row - base
    )


def shard_token_gather(routing, me, *, shard_stride, rows=None):
    """The token number each of shard `me`'s slab rows computes, [stride].

    `rows` is the destination slab row of each routed pair, which is derived
    here when the caller does not hold it already; passing it in keeps both
    slab scatters on one index.

    The scatter runs against this shard's slab alone rather than against the
    replicated ep-wide slab followed by a slice, which built seven eighths
    of its result to discard it. What the kernel receives is unchanged.

    The kernel fetches an input row by this table value with bounds checks
    off, so the one index that reaches memory is clamped here rather than
    trusted. An expert id outside [0, e_total) is in no expert's count, and
    both plan builders send its pair to `off_shard_slab_row`, so it never
    reaches this scatter's live rows; the layer relies on that for the id
    e_total it gives padding rows. The clamp is the backstop. Clipped
    on BOTH sides, to the bounds gather_clamp_bounds names -- see there for
    why the upper one is floored at zero. build_routing_tables refuses T = 0
    before any of this; the clip is written so that it would hold on its own.
    """
    row = (
        local_slab_rows(routing, me, shard_stride=shard_stride)
        if rows is None
        else rows
    )
    scattered = (
        jnp.zeros((shard_stride,), jnp.int32)
        .at[row]
        .add(_token_of_pair(routing), mode="drop")
    )
    return _clamp_token_gather(routing, scattered)


def _token_of_pair(routing):
    """The token number of each routed pair, [T * K]: a counted repeat, not
    a division. Pair i belongs to token i // K, which is the token index
    broadcast K times. K is the selection width and need not be a power of
    two, so this is the spelling that removes the division rather than the
    one that shifts it."""
    T, K = routing.pair_grid
    return jnp.broadcast_to(jnp.arange(T, dtype=jnp.int32)[:, None], (T, K)).reshape(-1)


def _clamp_token_gather(routing, scattered):
    """`shard_token_gather`'s clamp of the scattered token numbers."""
    gather_lo, gather_hi = gather_clamp_bounds(routing.pair_grid[0])
    return jnp.clip(scattered, jnp.int32(gather_lo), jnp.int32(gather_hi))


def slab_sections(shard_stride, scale):
    """Where `shard_slab_scatter_flat` lays its tables out in its one
    buffer: (the activation scale slab's first element, or None without
    ``scale``; the pre-sum lists' first, in `absorb_list_entries`' layout).
    The token gather is first, at 0; the scale slab starts on the lane block
    after it, so its dense [rows, 128] view is a row range of the buffer's."""
    if not scale:
        return None, shard_stride
    scale_at = align_up(shard_stride, HIDDEN_LANE_BLOCK)
    return scale_at, scale_at + act_scale_slab_rows(shard_stride) * HIDDEN_LANE_BLOCK


# `shard_slab_scatter_flat`'s buffer is a whole number of these, so its
# dense [rows, 128] view is the same bytes in the same tiles.
SLAB_BUFFER_ALIGNMENT = 8 * HIDDEN_LANE_BLOCK


def shard_slab_scatter_flat(
    routing, me, *, shard_stride, rows, scale_bits, absorb, relay_rows=0, min_size=0
):
    """`shard_token_gather`, the activation scale slab (`act_scale_slab_rows`
    lane blocks of row-scale bits at `rows`, i32) and `absorb_list_entries`
    of (slots, values) from ONE scatter, in one i32 buffer laid out by
    `slab_sections`, at least ``min_size`` long: the same values the three
    scatters give, the token gather still to clamp (`slab_token_gather`).
    The kernel reads the scale slab and the lists in the buffer
    (`build_fused_ep_moe_kernel`'s ``one_buffer``): sliced apart, they cost
    one copy each in front of the kernel.

    XLA hands each scatter to the SparseCore as its own call and runs a
    shard's calls there one after another, each issued only once the one
    before is done; behind the router glue and the shared expert the second
    and third then wait with the TensorCore idle in front of the fused
    kernel. One scatter over the concatenated destinations is one call.
    Each table's own index goes to its section; an index past its table (a
    pair another shard computes) goes to a distinct position past the end,
    which the scatter drops, as each table's own scatter drops it.
    ``relay_rows`` is `absorb_list_entries`' own.
    """
    del me
    scale_at, lists_at = slab_sections(shard_stride, scale_bits is not None)
    pieces = [(0, shard_stride, rows, _token_of_pair(routing))]
    if scale_bits is not None:
        pieces.append((scale_at, lists_at - scale_at, rows, scale_bits))
    end = lists_at
    if absorb is not None:
        slots, values = absorb
        size = _list_section_rows(shard_stride, relay_rows) + slots.shape[0]
        pieces.append((lists_at, size, slots, values))
        end += size
    total = align_up(max(end, min_size), SLAB_BUFFER_ALIGNMENT)
    index, update, spill = [], [], total
    for start, size, at, value in pieces:
        n = at.shape[0]
        past = spill + jnp.arange(n, dtype=jnp.int32)
        index.append(jnp.where((at >= 0) & (at < size), at + start, past))
        update.append(value)
        spill += n
    return (
        jnp.zeros((total,), jnp.int32)
        .at[jnp.concatenate(index)]
        .add(jnp.concatenate(update), mode="drop")
    )


def slab_token_gather(routing, flat, rows):
    """The token gather out of `shard_slab_scatter_flat`'s buffer, its first
    ``rows`` entries clamped as `shard_token_gather` clamps it. Rows past
    the slab's come from the next section: clamped, they are in bounds for
    a reader that copies past the slab's end and uses none of them."""
    return _clamp_token_gather(routing, flat[:rows])


def shard_slab_scatter(
    routing, me, *, shard_stride, rows, scale_bits, absorb, relay_rows=0
):
    """`shard_slab_scatter_flat`'s tables sliced apart: (token gather, flat
    scale slab or None, (words, ratios) or None)."""
    flat = shard_slab_scatter_flat(
        routing,
        me,
        shard_stride=shard_stride,
        rows=rows,
        scale_bits=scale_bits,
        absorb=absorb,
        relay_rows=relay_rows,
    )
    scale_at, lists_at = slab_sections(shard_stride, scale_bits is not None)
    token_gather = slab_token_gather(routing, flat, shard_stride)
    scale_slab = None if scale_at is None else flat[scale_at:lists_at]
    entries = None
    if absorb is not None:
        entries = _absorb_list_split(flat[lists_at:], shard_stride, relay_rows)
    return token_gather, scale_slab, entries


def expert_visit_list(rows, g_local):
    """The local experts to visit, and how many, from rows [g_local] i32."""
    # visit[:n_visit] = the local expert indices with rows > 0, most rows
    # first; the tail is never visited. Ties break by ascending index. The
    # visit order does not change the output, only the weight refill order.
    mask = rows > 0
    n_visit = mask.sum().astype(jnp.int32).reshape(1)
    order = jnp.arange(g_local, dtype=jnp.int32)
    rows_i = rows.astype(jnp.int32)
    # One key, ranked once. The negated row count is the high factor of the
    # word and the index the low one, so the packed integer compares exactly
    # as the (rows descending, index ascending) pair does: every index is
    # below g_local, so the low factor is exact and no two experts can tie.
    # An empty expert's negated count is zero, the largest value the high
    # factor takes, so the empty experts land last without an activity key
    # of their own. The word is int32, and an expert's rows never exceed the
    # shard's slab row allocation, so the pack is exact while that
    # allocation stays under 2**31 // g_local.
    #
    # No two keys are equal, so the sort is an inversion of the key's rank
    # and both halves are one g_local-square compare. `jnp.argsort` of the
    # same key is exact too and costs a sorting network of its own -- a
    # module in the compiled program, one of its largest, for 64 elements.
    key = order - rows_i * g_local
    rank = jnp.sum((key[None, :] < key[:, None]).astype(jnp.int32), axis=1)
    perm = jnp.sum(
        jnp.where(rank[None, :] == order[:, None], order[None, :], 0), axis=1
    )
    visit = jnp.minimum(perm, jnp.int32(g_local - 1)).astype(jnp.int32)
    return visit, n_visit


# Partner rows a pre-summing tile stages at once (1.5 MiB at hidden 6144); a
# tile with more takes the rest a chunk at a time.
PRESUM_ROWS_PER_CHUNK = 128


def presum_smem_bytes(shard_stride):
    """Scalar memory a pre-summing build's list takes (two words an entry)."""
    return 2 * presum_list_rows(shard_stride) * 4


def relay_smem_bytes(num_tokens):
    """Scalar memory a chip pre-sum's relay list adds (`relay_list_rows`,
    two words an entry)."""
    return 2 * relay_list_rows(num_tokens) * 4


# A pre-sum list entry packs two slab rows in 16 bits each, and its length
# bound is the top-4 one (`presum_list_rows`).
PRESUM_MAX_STRIDE = 1 << 16
PRESUM_MAX_TOPK = 4
# Tile indices on one shard stay below this (`presum_absorbed`'s run key).
_TILE_KEY = 1 << 12
# Tiles a relaying run ends ahead of the run that adds its rows
# (`presum_absorbed`): the sibling core's lead over the one waiting; at least
# one, as a tile's relays go out during the next tile, or both cores can
# wait on each other. At none (decided per visit), a visit's head waited
# 15-28 us a call for relays its sibling was still committing; at one the
# waits were gone, for a few percent of the merges (8192 MiniMax-M3.1
# tokens: kernel 499 -> 480 us, served-order routes).
RELAY_LEAD_TILES = 1
# Extra lead a relay into the core that runs more tiles than its sibling
# needs (`relay_leads`): that core ends the chip's compute, and a wait for
# its sibling's relays sits on its chain (4-13 us a call at 8192 MiniMax-M3.1
# tokens); one more tile of lead takes those waits off it.
RELAY_LEAD_BUSIER_TILES = 1


def relay_leads(rows, ep, tile_m):
    """[ep] i32: the tiles a relayed row's visit ends ahead of the visit that
    adds it, per adding shard: `RELAY_LEAD_TILES`, plus
    `RELAY_LEAD_BUSIER_TILES` into the core of a chip (shards 2c, 2c + 1)
    that runs more tiles than its sibling. rows [E] aligned expert rows;
    experts shard contiguously."""
    tiles = jnp.sum(
        ((rows.astype(jnp.int32) + (tile_m - 1)) // tile_m).reshape(ep, -1), axis=1
    )
    sibling = tiles.reshape(-1, 2)[:, ::-1].reshape(-1)
    return RELAY_LEAD_TILES + jnp.where(tiles > sibling, RELAY_LEAD_BUSIER_TILES, 0)


def _chip_tiles_fit(shard_stride, capacity, e_total):
    """Whether a shard's tile count fits `presum_absorbed`'s run key: its
    slab's full tiles, plus one partial tile per expert at most."""
    return shard_stride // capacity + e_total < _TILE_KEY


def relay_tokens_bound(topk, e_total, capacity):
    """The largest step a chip pre-sum takes (`presum_supported`'s packing),
    in whole lane blocks: what its relay list is sized for when the
    scheduler's cap is not known."""
    t = PRESUM_MAX_STRIDE
    while t and not (
        ragged_stride_bound(t, topk, e_total, capacity) + t <= PRESUM_MAX_STRIDE
        and _chip_tiles_fit(
            ragged_stride_bound(t, topk, e_total, capacity), capacity, e_total
        )
    ):
        t -= HIDDEN_LANE_BLOCK
    return t


def presum_supported(num_tokens, topk, e_total, capacity, hidden, chips=False):
    """Whether pre-summed returns fit a step: the list's packing and length
    bound (`PRESUM_MAX_STRIDE`, `PRESUM_MAX_TOPK`), whole tokens in every
    routing-block row (`_token_peers` shifts within a row; `routing_block` is
    a power of two), and a bf16 wire staged as word rows, which the kernel
    adds partner rows in. ``chips``: also across a chip's two cores, whose
    relayed rows land past the slab, at most one a token (`relay_row_base`)."""
    stride = ragged_stride_bound(num_tokens, topk, e_total, capacity)
    return (
        topk <= PRESUM_MAX_TOPK
        and MAX_ROUTING_BLOCK % topk == 0
        and out_word_rows(hidden, BF16) is not None
        and stride + (num_tokens if chips else 0) <= PRESUM_MAX_STRIDE
        and (not chips or _chip_tiles_fit(stride, capacity, e_total))
    )


def presum_list_rows(shard_stride):
    """Entries a shard's pre-sum list holds at most: an absorbed pair has an
    absorber of the same token on its shard, so at most (K - 1) / K <= 3/4
    of the shard's pairs (top-4) are absorbed. With relays from the sibling
    core a token still adds at most K - 1 entries, so the list holds at most
    (K - 1) T <= 3/4 K T, within 3/4 of any stride (`ragged_stride_bound`
    covers T K rows)."""
    return align_up(3 * shard_stride // 4, HIDDEN_LANE_BLOCK)


def relay_list_rows(num_tokens):
    """Entries a shard's relay list holds at most: one row a token."""
    return align_up(num_tokens, HIDDEN_LANE_BLOCK) if num_tokens else 0


def relay_row_base(shard_stride):
    """The contribution slab row the sibling's relay list lands at, past the
    slab: entry j at `relay_row_base + j`."""
    return shard_stride


def _list_section_rows(shard_stride, relay_rows):
    return 2 * presum_list_rows(shard_stride) + 2 * relay_list_rows(relay_rows)


def _token_peers(topk, block):
    """For the flat [blocks, block] pair grid (token-major, `topk` picks a
    token): the lane offsets to a token's other picks, and a function
    reading each pair's peer at an offset, `fill` where it leaves the token.
    Shifts along the lanes, so the grid keeps its lane-dense layout: a
    [tokens, topk] view puts `topk` live lanes in a 128-lane tile."""
    pick = jnp.arange(block, dtype=jnp.int32)[None, :] % topk
    offsets = [o for o in range(1 - topk, topk) if o]

    def peer(x, o, fill):
        fill = jnp.asarray(fill, x.dtype)
        cut = x[:, o:] if o > 0 else x[:, :o]
        shifted = lax.pad(cut, fill, [(0, 0, 0), (max(-o, 0), max(o, 0), 0)])
        return jnp.where((pick + o >= 0) & (pick + o < topk), shifted, fill)

    return offsets, peer


def _visit_tiles(rows, e_total, ep, tile_m):
    """(start, end) [E] i32: the tile index range each expert's visit takes
    on its shard -- the kernel's running tile count at the visit's head and
    after its last tile. rows [E] aligned rows; experts shard contiguously."""
    g_local = e_total // ep
    experts = jnp.arange(e_total, dtype=jnp.int32)
    tiles = (rows + (tile_m - 1)) // tile_m
    shard = experts // g_local
    key = experts % g_local - rows * g_local  # `expert_visit_list`'s
    before = (shard[None, :] == shard[:, None]) & (key[None, :] < key[:, None])
    start = jnp.sum(jnp.where(before, tiles[None, :], 0), axis=1)
    return start, start + tiles


def _run_tiles(run_rows, e_total, ep, tile_m, wire_hops):
    """(lo, hi) [E, ep] i32: the tile index range each (expert, dest) run's
    slab rows take on its shard, hi past its last tile (meaningless for an
    empty run, which no pick names). run_rows [E, ep] aligned rows;
    `run_starts`' layout."""
    start, _ = _visit_tiles(run_rows.sum(axis=1), e_total, ep, tile_m)
    first = run_starts(run_rows, ep=ep, wire_hops=wire_hops)
    lo = start[:, None] + first // tile_m
    return lo, start[:, None] + (first + run_rows + (tile_m - 1)) // tile_m


def presum_absorbed(
    pairs,
    weights,
    rows_by_dest,
    *,
    e_total,
    ep,
    t_local,
    topk,
    chip_tile_m=None,
    wire_hops=None,
):
    """Which picks return inside another pick's row, and whose.

    A token's picks on one remote expert shard are pre-summed there: the
    pick whose expert that shard visits last (`expert_visit_list`) is the
    absorber, and adds each other pick's row, scaled by the ratio of their
    router weights, into its own before the push, so the token's owner
    receives one row per (token, shard) instead of one per pick. Own-shard
    picks never cross the wire and are left alone, as are picks with a zero
    weight. Every shard derives the same flags from the exchanged pairs,
    weights and counts.

    With ``chip_tile_m`` (the tile height) the two cores of a chip, shards
    2c and 2c + 1, pre-sum once more for a token owned off their chip: when
    one core's absorber (or lone pick) sits in an (expert, dest) run whose
    tiles end its `relay_leads` or more tiles before the other core's run
    for the same token starts, its row is relayed to that core and added
    there (`shard_absorb_list`), so the chip pushes one row per (token,
    chip). Runs are compared rather than visits because a visit lays its
    off-chip runs out first (`run_slot_order`): they end tiles before the
    visit does. Overlapping runs are left alone: every wait for a relayed
    row then sits at a tile index past the one that sends it, on either
    core, which is what keeps the two from waiting on each other.
    ``wire_hops`` is the plan builder's (`run_slot_order`).

    pairs [blocks, block] i32 expert ids and weights [blocks, block] f32 are
    the exchanged pair grid (token-major); rows_by_dest [ep, E] the count
    table. Returns, over the same grid, (absorbed bool, absorber i32: the
    lane offset from a pick to its absorber, 0 where it has none, ratio f32:
    an absorbed pick's weight over its absorber's, 0 elsewhere, relayed
    bool: absorbed by the sibling core, or None without ``chip_tile_m``).
    """
    n_blocks, block = pairs.shape
    g_local = e_total // ep
    experts = jnp.arange(e_total, dtype=jnp.int32)
    rows = ((rows_by_dest + (ROWBLK - 1)) & jnp.int32(-ROWBLK)).sum(axis=0)
    # expert_visit_list's key (a larger key is visited later on its shard),
    # with the shard in the low digit: equal digits are one shard, and
    # there the larger value is the later visit.
    if chip_tile_m is None:
        order = (experts % g_local - rows * g_local) * ep + experts // g_local
    else:
        # A run's tile range orders a token's picks on one shard as the
        # visits do (each visit's runs take tiles of their own, and a
        # token's picks share its dest), and carries what the chip step
        # below compares.
        run_rows = ((rows_by_dest + (ROWBLK - 1)) & jnp.int32(-ROWBLK)).T
        lo, hi = _run_tiles(run_rows, e_total, ep, chip_tile_m, wire_hops)
        stride = ragged_stride_bound(t_local * ep, topk, e_total, chip_tile_m)
        if not _chip_tiles_fit(stride, chip_tile_m, e_total) or (
            ep * _TILE_KEY**2 >= 2**31
        ):
            raise ValueError(
                f"a {t_local * ep}-token step at top-{topk} over {ep} shards "
                f"can run more tiles of {chip_tile_m} rows on one shard than "
                "the run key packs (presum_supported)"
            )
        order = (lo * _TILE_KEY + hi) * ep + (experts // g_local)[:, None]
    if order.ndim == 1:
        table = jnp.broadcast_to(order[None, :], (n_blocks, e_total))
    else:
        # A block's pairs share their dest (token-major blocks, whole
        # tokens): each dest's row of runs repeated over its blocks.
        table = jnp.repeat(order.T, n_blocks // ep, axis=0)
    rank = _lookup_per_pair(table, pairs, experts)
    owner = (
        jnp.arange(n_blocks, dtype=jnp.int32)[:, None] * block
        + jnp.arange(block, dtype=jnp.int32)[None, :]
    ) // (t_local * topk)
    outside = jnp.iinfo(jnp.int32).min
    group = (
        (pairs >= 0) & (pairs < e_total) & (weights != 0) & (pairs // g_local != owner)
    )
    rank = jnp.where(group, rank, outside)
    offsets, peer = _token_peers(topk, block)
    absorber = jnp.zeros(pairs.shape, jnp.int32)
    best = rank
    weight_of_best = weights
    for o in offsets:
        other = peer(rank, o, outside)
        take = group & (other != outside) & (other % ep == rank % ep) & (other > best)
        absorber = jnp.where(take, jnp.int32(o), absorber)
        best = jnp.where(take, other, best)
        weight_of_best = jnp.where(take, peer(weights, o, 1.0), weight_of_best)
    absorbed = absorber != 0
    ratio = jnp.where(absorbed, weights / weight_of_best, 0.0)
    if chip_tile_m is None:
        return absorbed, absorber, ratio, None
    # The rows a shard pushes to an off-chip owner; their run's tile range
    # is in their key.
    lone = group & ~absorbed & (pairs // g_local // 2 != owner // 2)
    keyed = jnp.where(lone, rank, outside)
    shard = keyed % ep
    r_end = keyed // ep % _TILE_KEY
    adder = jnp.bitwise_xor(shard, 1)
    lead = jnp.sum(
        jnp.where(
            adder[..., None] == jnp.arange(ep, dtype=jnp.int32),
            relay_leads(rows, ep, chip_tile_m),
            0,
        ),
        axis=-1,
    )
    relayed = jnp.zeros(pairs.shape, jnp.bool_)
    for o in offsets:
        other = peer(keyed, o, outside)
        take = (
            lone
            & (other != outside)
            & (other % ep == adder)
            & (other // ep // _TILE_KEY >= r_end + lead)
        )
        relayed = relayed | take
        absorber = jnp.where(take, jnp.int32(o), absorber)
        ratio = jnp.where(take, weights / peer(weights, o, 1.0), ratio)
    return absorbed | relayed, absorber, ratio, relayed


def _run_bases(per_run, shard, expert_rows, ep, wire_hops):
    """[dest, G]: the list position at which shard `shard`'s (expert, dest)
    run starts, for per_run [dest, G] entries a run: visit order
    (`expert_visit_list`), then the slab's run order (`run_slot_order`)."""
    g_local = per_run.shape[1]
    g = jnp.arange(g_local, dtype=jnp.int32)
    run_off = jnp.sum(
        jnp.where(
            run_slot_order(shard, ep, wire_hops)[:, :, None], per_run[:, None, :], 0
        ),
        axis=0,
    )
    visit_key = g - expert_rows.astype(jnp.int32) * g_local
    before = visit_key[None, :] < visit_key[:, None]  # [g, g']: g' runs first
    expert_off = jnp.sum(jnp.where(before, per_run.sum(axis=0)[None, :], 0), axis=1)
    return expert_off[None, :] + run_off


def _list_positions(
    key,
    me,
    expert_rows,
    *,
    e_total,
    ep,
    t_local,
    topk,
    block,
    classes=1,
    wire_hops=None,
):
    """Shard `me`'s list position of each pair whose `key` names one of its
    local experts (-1 elsewhere), and the list's length: by `key`'s visit
    order, then by run in the slab's run order (`run_slot_order`), then in
    pair order inside a run -- the order a pair keyed by its own expert has
    in the slab -- which is the slab plan's rank pass. With ``classes=2`` a
    key may also name an expert + E, which sorts behind the expert's own
    inside each run, as an absorbed row sits behind the pushed ones."""
    n_blocks = key.shape[0]
    g_local = e_total // ep
    first = me * g_local
    blocks_per_dest = (t_local * topk) // block
    window = rank_window(block, blocks_per_dest * block)
    g = jnp.arange(g_local, dtype=jnp.int32)
    bins = jnp.concatenate([first + g + c * e_total for c in range(classes)])
    win_hist = _window_hist(key, bins, window)
    by_source = _over_sub_blocks(win_hist).reshape(
        ep, blocks_per_dest, classes * g_local
    )
    off_in_source = jnp.cumsum(by_source, axis=1) - by_source
    per_class = by_source.sum(axis=1)  # [dest, classes * G]
    per_run = sum(
        per_class[:, c * g_local : (c + 1) * g_local] for c in range(classes)
    )  # [dest, G]
    bases = [_run_bases(per_run, me, expert_rows, ep, wire_hops)]
    for c in range(1, classes):
        bases.append(bases[-1] + per_class[:, (c - 1) * g_local : c * g_local])
    table = _window_table(
        (off_in_source + jnp.concatenate(bases, axis=1)[:, None, :]).reshape(
            n_blocks, classes * g_local
        ),
        win_hist,
    )
    pos = _lookup_per_sub_pair(table, key, bins, window) + _rank_within_window(
        key, window
    )
    return pos, per_run.sum()


def _chip_relay_positions(
    key, me, expert_rows, sib_rows, *, e_total, ep, t_local, topk, block, wire_hops
):
    """`_list_positions` over the experts of both cores of shard `me`'s chip
    in one pass: each pair `key` names gets its place in its own core's list
    -- this shard's or its sibling's -- and the place its run's entries end
    at there; with this shard's list length and the sibling's entries per
    run, [dest, G]."""
    n_blocks = key.shape[0]
    g_local = e_total // ep
    blocks_per_dest = (t_local * topk) // block
    window = rank_window(block, blocks_per_dest * block)
    g = jnp.arange(g_local, dtype=jnp.int32)
    sib = jnp.bitwise_xor(me, 1)
    bins = jnp.concatenate([me * g_local + g, sib * g_local + g])
    win_hist = _window_hist(key, bins, window)
    by_source = _over_sub_blocks(win_hist).reshape(ep, blocks_per_dest, 2 * g_local)
    off_in_source = jnp.cumsum(by_source, axis=1) - by_source
    per_run = by_source.sum(axis=1)  # [dest, 2 G]
    base = jnp.concatenate(
        [
            _run_bases(per_run[:, :g_local], me, expert_rows, ep, wire_hops),
            _run_bases(per_run[:, g_local:], sib, sib_rows, ep, wire_hops),
        ],
        axis=1,
    )
    # A list holds fewer than 2**16 entries: a run's end rides in the high
    # half of its place, so one lookup reads both.
    table = _window_table(
        (
            off_in_source + (base + jnp.left_shift(base + per_run, 16))[:, None, :]
        ).reshape(n_blocks, 2 * g_local),
        win_hist,
    )
    both = _lookup_per_sub_pair(table, key, bins, window)
    pos = (both & 0xFFFF) + _rank_within_window(key, window)
    return (
        pos,
        lax.shift_right_logical(both, 16),
        per_run[:, :g_local].sum(),
        per_run[:, g_local:],
    )


def shard_absorb_list(
    routing,
    me,
    pairs,
    absorber,
    ratio,
    slab_row,
    expert_rows,
    slab_base,
    contrib_off,
    *,
    e_total,
    ep,
    t_local,
    topk,
    shard_stride,
    relayed=None,
    tile_m=None,
    wire_hops=None,
):
    """Shard `me`'s pre-sum list, in the order its tiles run, as the
    operands of the one scatter that lays it out (`absorb_list_entries`).

    One entry per pick its absorber adds on this shard: word 0 holds the
    absorber's slab row in the low 16 bits and, in the high 16 (unsigned),
    the pick's own row in the contribution slab -- where its expert's
    earlier visit committed it, or, for a pick the sibling core relays
    (`presum_absorbed`), where that core sends it (`relay_row_base` plus
    the pick's place in the sibling's relay list);
    word 1 its `presum_absorbed` ratio. Entries run in the order the
    absorbers' rows are computed: visit order, then slab row. Index
    arithmetic on the plan's own select-sum passes over the flat pair grid.

    With ``relayed`` (and ``tile_m``) the shard's own relayed picks make a
    second list in slab order -- word 0 the slab row in the low 16 bits and
    the contribution slab row in the high 16, word 1 how many of the run's
    relays run from this one to the run's end: they sit together at the end
    of the run (`build_routing_tables_sharded`'s ``relayed``) and take
    adjacent places in the list, so they go as one DMA -- and the
    sibling's relays it waits for are counted per sibling tile.

    pairs, absorber and ratio are `presum_absorbed`'s grids, slab_row
    [blocks * block] is `local_slab_rows`, contrib_off [G, ep] the commit
    offsets in ROWBLK blocks; wire_hops the plan builder's (`run_slot_order`).
    Returns (counts i32: [1] the list's length, or
    with ``relayed`` [4 + `relay_wait_tiles`]: that, the relay list's
    length, then `_sibling_relays`' lead, sibling tile count and rows per
    sibling tile; slots, values).
    """
    n_blocks, block = pairs.shape
    g_local = e_total // ep
    first = me * g_local
    lmax = presum_list_rows(shard_stride)
    tokens = n_blocks * block // topk
    reach = shard_stride + (tokens if relayed is not None else 0)
    if reach > PRESUM_MAX_STRIDE or topk > PRESUM_MAX_TOPK:
        raise ValueError(
            f"a pre-sum entry packs two slab rows in 16 bits each and the list "
            f"is sized for top-{PRESUM_MAX_TOPK}; a {shard_stride}-row slab"
            f"{' and its relay rows' if relayed is not None else ''} at "
            f"top-{topk} does not fit (presum_supported)"
        )
    blocks_per_dest = (t_local * topk) // block
    local = pairs - first
    on_me = (local >= 0) & (local < g_local)
    srow = slab_row.reshape(n_blocks, block)
    local_c = jnp.clip(local, 0, g_local - 1)
    # The absorber's slab row and expert, read in one pass: a slab row fits
    # 16 bits (checked above). Bit 31 marks a pick on this shard, bit 30 one
    # the sibling core absorbs, whose row sits behind its run's pushed ones.
    mine = srow | jnp.left_shift(local_c, 16)
    mine = mine | jnp.where(on_me, jnp.int32(-(1 << 31)), 0)
    if relayed is not None:
        mine = mine | jnp.where(relayed, jnp.int32(1 << 30), 0)
    offsets, peer = _token_peers(topk, block)
    of_absorber = jnp.where(absorber == 0, mine, 0)
    for o in offsets:
        of_absorber = of_absorber + jnp.where(absorber == o, peer(mine, o, 0), 0)
    row_a = of_absorber & 0xFFFF
    local_a = jnp.right_shift(of_absorber, 16) & 0x3FFF
    partner = (absorber != 0) & (of_absorber < 0)
    # The pick's slab row, rebased from its expert's slab onto its run's
    # commit offset in the contribution slab; the run's dest is the block's.
    run_start = lax.dynamic_slice(
        routing.run_start_aligned, (first, 0), (g_local, ep)
    ).astype(jnp.int32)
    rebase = contrib_off.astype(jnp.int32) * ROWBLK - slab_base[:, None] - run_start
    g = jnp.arange(g_local, dtype=jnp.int32)
    # Each dest's row repeated over its blocks: a broadcast, not a gather.
    contrib_row = srow + _lookup_per_pair(
        jnp.repeat(rebase.T, blocks_per_dest, axis=0), local, g
    )
    lpos = dict(
        e_total=e_total,
        ep=ep,
        t_local=t_local,
        topk=topk,
        block=block,
        wire_hops=wire_hops,
    )
    src_row = contrib_row
    if relayed is not None:
        # Both cores' relay lists in one pass: this shard's own, and the
        # sibling's, which sends each run's relays as one block to
        # `relay_row_base` + their places in its list.
        sib_rows = lax.dynamic_slice(
            routing.expert_rows_aligned, (jnp.bitwise_xor(me, 1) * g_local,), (g_local,)
        )
        relay_pos, relay_end, n_relay, relays_in = _chip_relay_positions(
            jnp.where(relayed, pairs, -1), me, expert_rows, sib_rows, **lpos
        )
        relay_row = relay_row_base(shard_stride) + relay_pos
        src_row = jnp.where(on_me, contrib_row, relay_row)
    words = row_a | jnp.left_shift(src_row, 16)
    if relayed is None:
        pos, n_absorb = _list_positions(
            jnp.where(partner, local_a + first, -1), me, expert_rows, **lpos
        )
    else:
        # An absorber the sibling absorbs in turn sits behind its run's
        # pushed rows, and its entries behind theirs.
        behind = jnp.where((of_absorber & (1 << 30)) != 0, e_total, 0)
        pos, n_absorb = _list_positions(
            jnp.where(partner, local_a + first + behind, -1),
            me,
            expert_rows,
            classes=2,
            **lpos,
        )
    # Every other pair gets a slot of its own past the lists
    # (`absorb_list_entries`).
    n = n_blocks * block
    pos = pos.reshape(-1)
    partner = partner.reshape(-1)
    words_i = words.reshape(-1)
    second = lax.bitcast_convert_type(ratio, jnp.int32).reshape(-1)
    if relayed is None:
        counts = n_absorb.reshape(1)
        slots_w = jnp.where(partner, pos, 2 * lmax + jnp.arange(n, dtype=jnp.int32))
        slots_s = jnp.where(
            partner, pos + lmax, 2 * lmax + n + jnp.arange(n, dtype=jnp.int32)
        )
    else:
        rmax = relay_list_rows(n // topk)
        sends = (relayed & on_me).reshape(-1)
        rpos = relay_pos.reshape(-1)
        words_i = jnp.where(
            sends, (srow | jnp.left_shift(contrib_row, 16)).reshape(-1), words_i
        )
        # Each entry's count of its run's relays from it on: the stretch one
        # DMA can send.
        second = jnp.where(sends, (relay_end - relay_pos).reshape(-1), second)
        spare = 2 * (lmax + rmax) + jnp.arange(2 * n, dtype=jnp.int32)
        slots_w = jnp.where(partner, pos, jnp.where(sends, 2 * lmax + rpos, spare[:n]))
        slots_s = jnp.where(
            partner, pos + lmax, jnp.where(sends, 2 * lmax + rmax + rpos, spare[n:])
        )
        counts = jnp.concatenate(
            [
                jnp.stack([n_absorb, n_relay]).astype(jnp.int32),
                _sibling_relays(
                    routing,
                    me,
                    relays_in,
                    e_total,
                    ep,
                    tile_m,
                    relay_wait_tiles(shard_stride, tile_m, g_local),
                ),
            ]
        )
    slots = jnp.concatenate([slots_w, slots_s])
    values = jnp.concatenate([words_i, second])
    return counts.astype(jnp.int32), slots, values


def relay_wait_tiles(shard_stride, tile_m, g_local):
    """Tiles a shard runs at most -- its slab's full tiles and one partial
    tile per expert -- which is how many relay semaphores a chip pre-sum
    keeps, one per tile its sibling sends from."""
    return shard_stride // tile_m + g_local


def _sibling_relays(routing, me, relays_in, e_total, ep, tile_m, n_tiles):
    """[2 + n_tiles] i32: this shard's `relay_leads`, the sibling core's
    tile count, then the rows the sibling relays here from each of its
    tiles: a run's relays are the last of its rows
    (`build_routing_tables_sharded`'s ``relayed``), so they fall in the
    tiles its run ends in. relays_in [ep, G]: the sibling's relays per
    (dest, local expert). A tile's relays are waited for once this shard's
    tile count passes it by the lead (`presum_absorbed`)."""
    g_local = e_total // ep
    sib = jnp.bitwise_xor(me, 1)
    true_rows, run_start, run_rows = (
        lax.dynamic_slice(t, (sib * g_local, 0), (g_local, ep)).astype(jnp.int32)
        for t in (routing.run_rows, routing.run_start_aligned, routing.run_rows_aligned)
    )
    rows = run_rows.sum(axis=1)
    # Each expert's first tile, in the sibling's visit order (`_visit_tiles`).
    tiles = (rows + (tile_m - 1)) // tile_m
    g = jnp.arange(g_local, dtype=jnp.int32)
    key = g - rows * g_local
    first = jnp.sum(jnp.where(key[None, :] < key[:, None], tiles[None, :], 0), axis=1)
    # Each run's relays as a span of rows in tile units: [lo, hi).
    hi = (first * tile_m)[:, None] + run_start + true_rows
    lo = (hi - relays_in.T.astype(jnp.int32)).reshape(-1, 1)
    hi = hi.reshape(-1, 1)
    t0 = jnp.arange(n_tiles, dtype=jnp.int32)[None, :] * tile_m
    per_tile = jnp.sum(
        jnp.maximum(jnp.minimum(hi, t0 + tile_m) - jnp.maximum(lo, t0), 0), axis=0
    )
    lead = relay_leads(routing.expert_rows_aligned, ep, tile_m)[me]
    return jnp.concatenate([jnp.stack([lead, tiles.sum()]), per_tile])


def absorb_list_entries(slots, values, shard_stride, relay_rows=0):
    """`shard_absorb_list`'s scatter: (words [presum_list_rows] i32, ratios
    [presum_list_rows] f32), then with ``relay_rows`` (the step's tokens:
    a chip pre-sum) the relay list (words, stretch lengths) [relay_list_rows]
    i32.
    One one-dimensional scatter, the form XLA hands the SparseCore, over
    distinct slots: with the pairs that are no entry sent to one slot, or
    dropped past the end, its updates collide and it runs 4.5x as long."""
    size = _list_section_rows(shard_stride, relay_rows)
    entries = jnp.zeros((size + slots.shape[0],), jnp.int32).at[slots].add(values)
    return _absorb_list_split(entries, shard_stride, relay_rows)


def _absorb_list_split(entries, shard_stride, relay_rows=0):
    """`absorb_list_entries`' tables out of its scattered entries."""
    lmax = presum_list_rows(shard_stride)
    rmax = relay_list_rows(relay_rows)
    lists = (
        entries[:lmax],
        lax.bitcast_convert_type(entries[lmax : 2 * lmax], jnp.float32),
    )
    if not relay_rows:
        return lists
    return lists + (
        entries[2 * lmax : 2 * lmax + rmax],
        entries[2 * lmax + rmax : 2 * lmax + 2 * rmax],
    )


def _pushed_rows(routing, me, g_local, ep):
    """Rows each of shard `me`'s (expert, dest) runs pushes, [G, ep]: its
    true rows, less the absorbed ones under pre-summed returns."""
    pushed = (
        routing.run_rows_pushed if isinstance(routing, ShardRoutingTables) else None
    )
    if pushed is not None:
        return pushed.astype(jnp.int32)
    return lax.dynamic_slice(routing.run_rows, (me * g_local, 0), (g_local, ep))


def _less_absorbed(rows, routing):
    """`rows` less the shard's pairs that arrive inside another pair's row,
    which only pre-summed returns have."""
    n = routing.recv_absorbed if isinstance(routing, ShardRoutingTables) else None
    return rows if n is None else rows - n.astype(rows.dtype)


def shard_push_tables_in_rows(routing, me, *, e_total, ep):
    """Shard `me`'s push tables in ROW units, for true-length pushes."""
    # true_rows [G, ep] rows per (e, d), recv_row_off [G, ep] the arrival row
    # that run starts at, totals [2] send and remote recv rows. Only the
    # pushed lengths shrink: the recv and contrib layouts stay aligned, so the
    # arrival tables do not move.
    g_local = e_total // ep
    all_run_rows = routing.run_rows  # [E, ep]
    true_rows = _pushed_rows(routing, me, g_local, ep)
    recv_base = routing.recv_base  # [d, s, g]
    my_recv_base = lax.dynamic_slice(recv_base, (0, me, 0), (ep, 1, g_local))[:, 0]
    recv_row_off = my_recv_base.T  # [G, d]
    not_me = (jnp.arange(ep) != me).astype(true_rows.dtype)
    send_true = (true_rows * not_me[None, :]).sum()
    self_true = (true_rows * (1 - not_me)[None, :]).sum()
    recv_true = _less_absorbed(
        lax.dynamic_slice(all_run_rows.sum(axis=0).astype(jnp.int32), (me,), (1,))[0]
        - self_true,
        routing,
    )
    return (
        true_rows.astype(jnp.int32),
        recv_row_off.astype(jnp.int32),
        jnp.stack([send_true, recv_true]).astype(jnp.int32),
    )


def shard_transport_tables_in_blocks(routing, me, *, e_total, ep):
    """Shard `me`'s transport tables in ROWBLK-row block units."""
    # All i32. contrib: regions per dest d, packed in d order, each region =
    # groups asc, experts asc. recv: regions per (src asc, group asc).
    g_local = e_total // ep
    # Every table value below is in 8-row BLOCK units, which the
    # conversions at the bottom reach by a shift.
    aligned_rows = lax.dynamic_slice(
        routing.run_rows_aligned, (me * g_local, 0), (g_local, ep)
    )
    run_start = lax.dynamic_slice(
        routing.run_start_aligned, (me * g_local, 0), (g_local, ep)
    )
    my_region_rows = lax.dynamic_slice(
        routing.region_rows, (me, 0, 0), (1, g_local, ep)
    )[0]
    recv_base = routing.recv_base  # [d, s, g]

    not_me = jnp.arange(ep) != me
    # contrib spans the own-dest region too; a slab build commits those rows
    # straight to recvbuf and leaves it unwritten.
    out_total = my_region_rows.sum(axis=0)  # [d] incl. me
    contrib_base = jnp.cumsum(out_total) - out_total  # [d]
    grp_off = jnp.cumsum(my_region_rows, axis=0) - my_region_rows  # [g, d]

    # One expert per push, so an expert's contrib offset is its region's.
    contrib_off = contrib_base[None, :] + grp_off  # [G, d]

    push_src = contrib_base[None, :] + grp_off  # [g, d]
    push_len = my_region_rows
    # recv_base[d (receiver), me (src), g] for every d: [d, g] -> [g, d].
    my_recv_base = lax.dynamic_slice(recv_base, (0, me, 0), (ep, 1, g_local))[:, 0]
    push_dst = my_recv_base.T
    not_me_i = not_me.astype(my_region_rows.dtype)
    send_rows = (my_region_rows * not_me_i[None, :]).sum()
    self_rows = jnp.sum(aligned_rows * (1 - not_me_i)[None, :])
    recv_remote = lax.dynamic_slice(routing.recv_rows, (me,), (1,))[0] - self_rows
    totals = jnp.stack(
        [
            jnp.right_shift(send_rows, ROWBLK_SHIFT),
            jnp.right_shift(recv_remote, ROWBLK_SHIFT),
        ]
    ).astype(jnp.int32)

    def i32(a):
        """One table in block units: the row count's high bits."""
        return jnp.right_shift(a, ROWBLK_SHIFT).astype(jnp.int32)

    return (
        i32(run_start),
        i32(aligned_rows),
        i32(contrib_off),
        i32(push_src),
        i32(push_len),
        i32(push_dst),
        totals,
    )


# Rows of the count table, in the order the kernel reads them. The two
# transport rows are in ROWS; the kernel divides them into blocks, which
# is where that division is cheapest (see shard_count_vector).
COUNT_SEND_ROWS = 0
COUNT_RECV_ROWS = 1
COUNT_SEND_ALIGNED_ROWS = 2
COUNT_RECV_ALIGNED_ROWS = 3
COUNT_VISITS = 4
COUNT_SEND_MIRROR = 5
COUNT_RECV_MIRROR = 6
COUNT_SELF_MIRROR = 7
N_COUNTS = 8


def shard_count_vector(routing, expert_rows, me, *, e_total, ep):
    """Shard `me`'s five kernel counts, one per row, [N_COUNTS, ep] i32.

    The kernel needs five integers: the rows it sends and receives, the
    same two in block units, and how many local experts it visits. Built
    one at a time they are five separate reductions to a scalar, and a
    reduction that lands on a scalar is the expensive shape in this stage:
    the neighbouring reduction that keeps a vector reads a far larger
    array for a fraction of the time.

    So all five are built in one pass that stops one step early, keeping
    the expert-parallel axis, and the kernel closes them. Summing the last
    axis is free where it is finished: those tables live in scalar memory,
    `ep` is a build-time constant, and the sum is a fixed run of loads and
    adds with no loop.

    Two of the five used a dynamic index to pick this shard's own entry
    out of a per-destination vector. Here that is a mask instead, so the
    pick joins the same pass rather than standing as its own operation.
    `first` is what keeps such a per-destination total from being added
    once per local expert: it survives on one row and is zero on the rest.

    Two spellings of the same algebra are NOT the same cost, and the
    cheap one is not the obvious one.

    The rows are reduced first and joined afterwards. Stacking the five
    terms and reducing the stack materializes a [N_COUNTS, G, ep] array to
    read it once; reducing each term and joining the results concatenates
    five [1, ep] rows instead, which is a few dozen values. The compiler's
    own cost note prefers the second by more than the whole operation this
    is trying to remove.

    The block counts stay in ROW units here and the kernel divides. Every
    aligned run is a whole number of ROWBLK rows, so the quotient is the
    same taken before or after the sum, but taken here it is a floor
    division on a signed array, which carries its sign fixup on every
    element; taken in the kernel it is one scalar division by a build-time
    constant, on values that are already reduced.
    """
    g_local = e_total // ep
    all_run_rows = routing.run_rows  # [E, ep]
    true_rows = _pushed_rows(routing, me, g_local, ep).astype(jnp.int32)
    aligned = lax.dynamic_slice(
        routing.run_rows_aligned, (me * g_local, 0), (g_local, ep)
    ).astype(jnp.int32)
    mine = (jnp.arange(ep, dtype=jnp.int32) == me).astype(jnp.int32)  # [ep]
    other = 1 - mine
    first = (jnp.arange(g_local, dtype=jnp.int32) == 0).astype(jnp.int32)[
        :, None
    ]  # [G, 1]
    recv_rows_all = all_run_rows.sum(axis=0).astype(jnp.int32)  # [ep]
    recv_total = routing.recv_rows.astype(jnp.int32)  # [ep]
    all_tiles = routing.run_tiles.astype(jnp.int32)  # [E, ep]
    tiles = lax.dynamic_slice(all_tiles, (me * g_local, 0), (g_local, ep))
    recv_tiles_all = all_tiles.sum(axis=0)  # [ep]
    active = (expert_rows > 0).astype(jnp.int32)[:, None]  # [G, 1]

    def over_experts(term):
        """One count's reduction, keeping the expert-parallel axis."""
        return term.sum(axis=0, keepdims=True)  # [1, ep]

    return jnp.concatenate(
        [
            over_experts(true_rows * other[None, :]),
            over_experts(
                (_less_absorbed(recv_rows_all, routing) * mine)[None, :] * first
                - true_rows * mine[None, :]
            ),
            over_experts(aligned * other[None, :]),
            over_experts(
                (recv_total * mine)[None, :] * first - aligned * mine[None, :]
            ),
            over_experts(active * mine[None, :]),
            over_experts(tiles * other[None, :]),
            over_experts(
                (recv_tiles_all * mine)[None, :] * first - tiles * mine[None, :]
            ),
            over_experts(tiles * mine[None, :]),
        ],
        axis=0,
    ).astype(jnp.int32)  # [N_COUNTS, ep]


def vmem_limit(info=None):
    """VMEM budget for the kernel, read from this generation's capacity.

    Takes the device record the rest of the accounting already holds, so a
    caller sizing several candidate builds against one budget reads the
    device once rather than once per candidate.
    """
    if info is None:
        info = pltpu.get_tpu_info()
    return int(info.vmem_capacity_bytes * VMEM_FRACTION)


# The oldest chip generation this kernel has been built and measured on.
# Everything below reads its geometry off the device record, so an earlier
# generation produces a kernel that compiles and runs and has never been
# correctness-checked or timed anywhere. The number is written down here
# rather than at the serving adapter, because it is a statement about what
# this kernel has been run on.
MIN_GENERATION = 7


def chip_generation(info=None):
    """The generation of the chip this build is for.

    Read off the same device record the VMEM accounting reads, so a host
    with no chip to name raises here the way it raises there, and one
    guard in the caller answers for both.
    """
    if info is None:
        info = pltpu.get_tpu_info()
    return info.generation


def array_vmem_bytes(shape, dtype, info):
    """Bytes one VMEM array of this shape and dtype occupies.

    The minor dimension pads to the chip's lane count and the second-minor
    to this dtype's sublane tiling; both numbers come off the device record
    rather than being written down. A one-dimensional array is laid out as
    a single row of lanes. Padding is most of the difference between an
    array's element count and the memory it costs: a scale mirror four
    lanes wide still pays for a full row of lanes.
    """
    itemsize = jnp.dtype(dtype).itemsize
    if len(shape) == 1:
        return align_up(shape[0], info.num_lanes) * itemsize
    lanes = align_up(shape[-1], info.num_lanes)
    sublanes = align_up(shape[-2], info.get_sublane_tiling(dtype))
    return math.prod(shape[:-2]) * sublanes * lanes * itemsize


# A 32-bit array's second-minor dimension tiles to this many sublanes, so a
# packed four-bit k-block has to be a whole number of them deep. Written
# down rather than read off the device record, unlike everything else in
# this file's layout arithmetic, because the acceptance check that uses it
# answers before any device read and the serving adapter builds the same
# refusal string at import on a host with no chip attached.
# check_u32_sublane_tile is what keeps the literal honest.
U32_SUBLANE_TILE = 8


def check_u32_sublane_tile(info=None):
    """Refuse a chip whose 32-bit sublane tiling is not the one the packed
    four-bit weight layout is written for.

    array_vmem_bytes sizes the packed w1_vm and w2_vm buffers off the device
    record and the four-bit acceptance check decides whether the block size
    that indexes them is addressable from the constant above. The two are
    load-bearing for one layout, so on a generation where they disagree the
    accounting adapts and the acceptance check does not, and the
    disagreement surfaces as a Mosaic slice error inside the kernel body
    with nothing naming the constant. This names it.
    """
    if info is None:
        info = pltpu.get_tpu_info()
    queried = info.get_sublane_tiling(jnp.uint32)
    if queried != U32_SUBLANE_TILE:
        raise ValueError(
            f"the four-bit weight stream is packed as 32-bit words whose "
            f"second-minor dimension tiles to {U32_SUBLANE_TILE} sublanes, "
            f"and this chip tiles them to {queried}; the packed-weight row "
            f"tile the block size is checked against is written for "
            f"{U32_SUBLANE_TILE} and the buffers beside it are sized from "
            "the device record, so the two no longer describe one layout"
        )


def down_scale_slots(nbuf, weight_format):
    """Slots of the down scale table. A streamed four-bit build with one
    weight slot (prefetch distance zero) reads its down scales up to its
    last tile's last down block, so the next expert's could only be started
    behind that and waited at the next visit's head; a second slot lets them
    go out a whole visit ahead. Every other build stages them with the slab,
    nbuf deep."""
    return 2 if weight_format == WeightFormat.FP4 and nbuf == 1 else nbuf


def vmem_scratch_arrays(
    g_local,
    capacity,
    hidden,
    inter,
    *,
    nbuf,
    weight_format=WeightFormat.FP8,
    rhs_qb=QB4,
    has_w1_bias=False,
    has_w2_bias=False,
    wire_dtype=None,
    packed_scales=False,
    presum_rows=False,
):
    """The kernel's VMEM scratch buffers, as (name, shape, dtype).

    _build_fused_ep_moe_kernel declares its scratch from this list, in this
    order, and the VMEM accounting below sums this same list, so a buffer
    cannot be resized on one side only.

    Every element type here comes off the weight format's record: the
    weight slabs, the row staging the activations arrive in, the wire
    buffer results leave in, and whether the scale tables and the
    activation row scale exist at all.

    The staging buffers are three-dimensional on purpose. An eight-bit
    array's second-minor dimension tiles to 32 sublanes, so a flat
    [rows, hidden] buffer could only be sliced at row offsets that are
    multiples of 32; splitting a token row across the two minor dimensions
    leaves the row axis untiled, which is what makes an 8-row transport
    offset legal. It does that for every element type, which is why a
    sixteen-bit wire takes the same geometry at twice the bytes.
    """
    form = weight_form(weight_format, wire_dtype)
    lane_blocks = row_lane_blocks(hidden)
    # The tile height IS the capacity, and the out pair is in tile units.
    tile_m = capacity
    # A scale table rides the weight slots, not the expert list: it is read
    # only alongside the slab it scales, so it is staged with that slab and
    # is nbuf deep.
    pair, scale_dtype = (2, jnp.int32) if packed_scales else (1, jnp.float32)
    if weight_format == WeightFormat.FP4:
        # Four-bit weights stream as PACKED u32 words ([K/8, N]), so the
        # transfer moves half the bytes an eight-bit slab would.
        weights = [
            ("w1_vm", (nbuf, hidden // PACK4, 2 * inter), jnp.uint32),
            ("w2_vm", (nbuf, inter // PACK4, hidden), jnp.uint32),
            # bf16-pair words of half the columns with packed_scales.
            ("w1s_vm", (nbuf, hidden // rhs_qb, 2 * inter // pair), scale_dtype),
            (
                "w2s_vm",
                (
                    down_scale_slots(nbuf, weight_format),
                    inter // rhs_qb,
                    hidden // pair,
                ),
                scale_dtype,
            ),
        ]
    else:
        weights = [
            ("w1_vm", (nbuf, hidden, 2 * inter), form.weight_dtype),
            ("w2_vm", (nbuf, inter, hidden), form.weight_dtype),
        ]
        if form.has_scales:
            weights += [
                ("w1s_vm", (nbuf, 2 * inter), jnp.float32),
                ("w2s_vm", (nbuf, hidden), jnp.float32),
            ]
    # The optional expert biases are resident for every local expert, one
    # row per expert on each matmul's output channels. They carry no block
    # dimension, so they take the same shape on every weight format -- the
    # shape and the cost of the per-channel scale tables beside them.
    biases = []
    if has_w1_bias:
        biases.append(("w1b_vm", (g_local, 2 * inter), jnp.float32))
    if has_w2_bias:
        biases.append(("w2b_vm", (g_local, hidden), jnp.float32))
    # The activation row scale exists only where the rows were quantized.
    # It rides per tile, so it is sized by the OUT-PARITY count: a tile's
    # stream is issued into, waited on and read at the parity its results
    # will be staged in, and never at any other index. nbuf is the depth the
    # WEIGHT slabs need so a refill and the live readers of the prefetch
    # distance's worth of earlier experts occupy distinct slots, which is a
    # different question and a larger answer.
    act_scale = (
        [
            (
                "ls_vm",
                (OUT_PARITIES, act_scale_window_rows(capacity), HIDDEN_LANE_BLOCK),
                jnp.float32,
            )
        ]
        if form.quantized_activations
        else []
    )
    word_rows = lhs_word_rows(hidden, form.act_dtype)
    out_words = out_word_rows(hidden, form.wire_dtype)
    # The indirect form keeps each token row as one lane-block row (or, for
    # eight-bit rows, one word-row block: `lhs_word_rows`). Parity-deep for
    # the same reason ls_vm is.
    lhs = (
        (
            "lhs_vm",
            (OUT_PARITIES, capacity, lane_blocks, HIDDEN_LANE_BLOCK),
            form.act_dtype,
        )
        if word_rows is None
        else (
            "lhs_vm",
            (OUT_PARITIES, capacity * word_rows[1], HIDDEN_LANE_BLOCK),
            jnp.uint32,
        )
    )
    return [
        lhs,
        *weights,
        *biases,
        *act_scale,
        (
            (
                "out_vm",
                (OUT_PARITIES, tile_m, lane_blocks, HIDDEN_LANE_BLOCK),
                form.wire_dtype,
            )
            if out_words is None
            else (
                "out_vm",
                (OUT_PARITIES, tile_m, out_words, HIDDEN_LANE_BLOCK),
                jnp.uint32,
            )
        ),
        ("oscl_vm", (OUT_PARITIES, 1, capacity), jnp.float32),
        # Pre-summed returns stage a tile's partner rows here (word rows:
        # the kernel refuses them on any other wire).
        *(
            [
                (
                    "pbuf_vm",
                    (PRESUM_ROWS_PER_CHUNK, out_words, HIDDEN_LANE_BLOCK),
                    jnp.uint32,
                )
            ]
            if presum_rows
            else []
        ),
    ]


def vmem_tile_body_arrays(
    capacity,
    hidden,
    inter,
    *,
    weight_format=WeightFormat.FP8,
    rhs_qb=QB4,
    wire_dtype=None,
):
    """What one tile body keeps live, as (name, shape, dtype).

    These are not declared scratch: the compiler places them, in the same
    memory as the buffers above. In order, the first matmul's accumulator,
    the bf16 intermediate the activation chunk loop builds up before it is
    concatenated, that concatenation -- as an fp8 requantization where the
    format has one and as a second bf16 array where it does not -- the
    second matmul's accumulator, its bf16 result, and the wire row that
    result is quantized into where the wire is eight-bit.

    A format whose weights reach the matrix unit through a widening adds one
    widened contraction chunk, double-buffered; the two matmuls widen in
    turn and never overlap, so the peak is the wider of the two. Four-bit
    weights widen a scale block to fp8, integer weights a fixed contraction
    chunk to bf16.

    The operand the first matmul reads -- lhs_vm reshaped, or on the word
    path (`lhs_word_rows`) the bytes extracted from it -- is not counted:
    both forms are a value the compiler stages, not a buffer here.
    """
    form = weight_form(weight_format, wire_dtype)
    tile_m = capacity
    arrays: list[tuple[str, tuple[int, ...], Any]] = [
        ("acc1", (tile_m, 2 * inter), jnp.float32),
        ("mid_chunks", (tile_m, inter), jnp.bfloat16),
    ]
    # The second matmul takes the intermediate quantized only where its
    # weights are. The other formats contract the bf16 rows directly -- but
    # they still materialize a second copy: the non-requantizing path
    # concatenates the chunk list into one [tile_m, inter] bf16 array while
    # the chunks that feed it are still live. The requantizing path does not,
    # because it quantizes straight out of the chunk list into mid_q.
    if form.quantized_activations:
        arrays.append(("mid_q", (tile_m, inter), FP8))
    else:
        arrays.append(("mid_concat", (tile_m, inter), jnp.bfloat16))
    arrays += [
        ("acc2", (tile_m, hidden), jnp.float32),
        ("down_bf16", (tile_m, hidden), jnp.bfloat16),
    ]
    # An eight-bit wire quantizes the down projection into a fresh array
    # while down_bf16, the bf16 source it reduces over, is still live. A
    # sixteen-bit wire ships down_bf16 itself and materializes nothing.
    if form.wire_dtype is FP8:
        arrays.append(("wire_rows", (tile_m, hidden), FP8))
    if weight_format == WeightFormat.FP4:
        arrays.append(
            (
                "widened_weight_block",
                (WIDENED_BLOCK_BUFFERS, rhs_qb, max(2 * inter, hidden)),
                FP8,
            )
        )
    elif weight_format == WeightFormat.INT8:
        arrays.append(
            (
                "widened_weight_block",
                (WIDENED_BLOCK_BUFFERS, WIDEN_KCHUNK, max(2 * inter, hidden)),
                BF16,
            )
        )
    return arrays


def vmem_estimate_bytes(
    g_local,
    capacity,
    hidden,
    inter,
    nbuf,
    weight_format=WeightFormat.FP8,
    rhs_qb=QB4,
    has_w1_bias=False,
    has_w2_bias=False,
    info=None,
    wire_dtype=None,
    packed_scales=False,
    presum_rows=False,
):
    """VMEM one built kernel occupies, from the arrays it declares.

    An upper bound, and deliberately so: the declared scratch is live for
    the whole call, while the tile body's values are counted as though all
    of them were live at once even though several die before the next is
    born. Nothing is left out, which is what a caller asking "will this
    fit" needs; a caller wanting the exact high-water mark should read the
    figure the compiler reports for a built kernel.

    Reads the chip's lane count and per-dtype sublane tiling off the device
    record, so a host with no chip to name raises rather than answering.
    """
    if info is None:
        info = pltpu.get_tpu_info()
    arrays = vmem_scratch_arrays(
        g_local,
        capacity,
        hidden,
        inter,
        nbuf=nbuf,
        weight_format=weight_format,
        rhs_qb=rhs_qb,
        has_w1_bias=has_w1_bias,
        has_w2_bias=has_w2_bias,
        wire_dtype=wire_dtype,
        packed_scales=packed_scales,
        presum_rows=presum_rows,
    )
    arrays += vmem_tile_body_arrays(
        capacity,
        hidden,
        inter,
        weight_format=weight_format,
        rhs_qb=rhs_qb,
        wire_dtype=wire_dtype,
    )
    return sum(array_vmem_bytes(shape, dtype, info) for _, shape, dtype in arrays)


class WeightSlots(NamedTuple):
    """The weight-slot schedule one build runs at, and what it costs.

    `distance` is how far ahead of the computing expert a refill goes out,
    `nbuf` the slots that distance needs, `vmem_bytes` what the whole build
    comes to at that depth and `limit` the budget it was measured against.
    """

    distance: int
    nbuf: int
    vmem_bytes: int
    limit: int

    @property
    def fits(self):
        """Whether the build at this depth is inside the budget."""
        return self.vmem_bytes <= self.limit


def fit_weight_slots(
    g_local,
    capacity,
    hidden,
    inter,
    *,
    max_distance=MAX_WEIGHT_PREFETCH_DISTANCE,
    weight_format=WeightFormat.FP8,
    rhs_qb=QB4,
    has_w1_bias=False,
    has_w2_bias=False,
    info=None,
    limit=None,
    wire_dtype=None,
    packed_scales=False,
    presum_rows=False,
):
    """The deepest prefetch schedule this shape's VMEM leaves room for.

    The weight slabs are the only buffer sized by the schedule rather than
    by the model: they are `nbuf` copies of one expert, and `nbuf` is ours
    to pick. So a shape that misses at the ceiling often fits one slot
    shallower. Walk down a slot at a time rather than dropping to zero --
    even distance one keeps a refill in flight, which is most of the win.

    Distance zero has nothing left to give back. A shape still over budget
    there is returned NOT FITTING rather than raised on, carrying the
    distance-zero figures for the builder to quote in its refusal.

    Queries the device record once and reuses it for every candidate.
    """
    if max_distance < 0:
        raise ValueError(
            f"the maximum prefetch distance is {max_distance}; a negative "
            "distance is not a schedule, and zero already means no "
            "prefetching"
        )
    if info is None:
        info = pltpu.get_tpu_info()
    if limit is None:
        limit = vmem_limit(info)
    slots = None
    for distance in range(max_distance, -1, -1):
        nbuf = nbuf_for(distance)
        slots = WeightSlots(
            distance,
            nbuf,
            vmem_estimate_bytes(
                g_local,
                capacity,
                hidden,
                inter,
                nbuf=nbuf,
                weight_format=weight_format,
                rhs_qb=rhs_qb,
                has_w1_bias=has_w1_bias,
                has_w2_bias=has_w2_bias,
                info=info,
                wire_dtype=wire_dtype,
                packed_scales=packed_scales,
                presum_rows=presum_rows,
            ),
            limit,
        )
        if slots.fits:
            break
    # The first depth that fits, or distance zero over budget for the
    # caller to refuse by name.
    assert slots is not None
    return slots
