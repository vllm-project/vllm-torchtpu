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
"""Decode context parallelism (DCP) for Kimi-K3 MLA.

Without DCP every TP32 rank holds its 3 heads' expanded K|V for every token.
Under DCP the ``G`` ranks of a group (consecutive ranks, ``member = rank %
G``) each hold the compressed latent (576 of 640 lanes) of a disjoint 1/G of
the tokens and attend *all* the group's heads over them in latent space
(``q_abs = [q_nope @ W_UK^T | q_rope | 0]``, score scale folded in):

1. **q all-gather.** Each rank writes its ``[B, heads, 640]`` absorbed
   queries into slot ``member`` of every group peer's gather buffer.
2. **Local attention.** For each row, over the rank's own pages (global page
   ``j G + member`` is local page ``j``; tokens ``< position``), ``span``
   pages per step: ``Q @ C^T`` with each member's ``slots`` head slots
   (``packet_layout``) on sublanes, online softmax in FP32,
   ``O += P @ C[:, :512]``.
3. **Combine.** Each rank normalizes its partial (``o = O / l``, ``lse = m +
   log l``) and sends member ``d`` a BF16 ``[slots B, 640]`` packet of ``d``'s
   heads: row ``slots b + h``, ``o`` in lanes 0:512, ``lse`` as a high and a
   low BF16 part in lanes 512 and 513.
4. **Merge** on the owner: the log-sum-exp merge of the G partials plus the
   new token (replicated, so in no rank's pages yet), giving the latent-space
   output ``[B, heads, 512]`` (the caller applies W_UV).

Under attention DP (``heads`` = 6 for TP16 x DP2) the DCP group is the DP
group of ``32 / dp`` ranks, over that group's rows. Global page ``g`` lives on
member ``g % G``. Block tables are the same on every rank, in one of two
conventions (``KernelConfig.dcp_tables``):

* **local** (the default; vLLM's ``cp_kv_cache_interleave_size`` of one page):
  entry ``j`` covers G pages and every rank keeps its page in its block of that
  id; pools shrink by G, blocks are shared per G pages.
* **global**: entry ``g`` is page ``g``'s block, exactly vLLM's non-DCP table;
  only its owner fills that block, so every rank's pool has all the block ids.

The cache is vLLM's unified pools ``[blocks, 128, packing, 640]`` (packing 2 in
BF16, 4 in FP8); ``paged.commit_latent_rows`` commits new rows on their owners.
In-kernel pieces: :class:`DcpCache` (pool and table), :class:`DcpWorkspace`
(:func:`persistent_scratch`, which peers write into, so it must not alias other
scoped VMEM, and :func:`scoped_scratch`) and :class:`DcpAttention` (``prime``
the first page DMAs early, ``attend`` later).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.kimi_k3.config import VERIFY_DCP_MERGE_UNROLL
from vllm_torchtpu.megakernel.kimi_k3.config import active as _config
from vllm_torchtpu.megakernel.kimi_k3.dsa import INDEX_TOPK

PAGE_TOKENS = 256
LANES = 640  # latent 512 | rope 64 | zero 64
LATENT = 512
HEADS_PER_RANK = 3
NEG = -1e30  # finite "no tokens" log-sum-exp
MAX_ROWS = 8  # batch rows of an unchunked call; a larger batch runs in chunks (see _attend_chunked)
HOST_LANES = 8  # DCP ranks per host (rank = host * 8 + lane)
DP4_HEADS = 12  # attention DP4's held heads per rank (four TP32 shards)


def _lookup_rows(batch, heads=HEADS_PER_RANK):
    """Calls whose page steps find their row by a binary search over SMEM
    bounds (and stage rows one by one): 32, 48 and 64 rows; attention DP2's
    16, 24, 40, 96 and 128 group rows; attention DP4's 16, 24 and 32 group rows."""
    if heads == DP4_HEADS:
        return batch in (16, 24, 32)
    return (batch in (32, 48, 64) or batch in (16, 24, 40) and heads == 6
            or batch in (96, 128) and heads == 6)


def locate_after(batch, heads=HEADS_PER_RANK, sequence_rows=1) -> bool:
    """Whether a call of ``batch`` (group) rows finds its prefetched steps' rows by its sequences' next sequences
    with steps (``KernelConfig.dcp_locate_after_shapes``, :meth:`DcpAttention._locate_after`), held in
    ``lookup_bounds`` past the rows' bounds."""
    dp = _config().attention_dp
    return (dp == 2 and sequence_rows > 1 and _lookup_rows(batch, heads)
            and (batch * dp // sequence_rows, sequence_rows) in _config().dcp_locate_after_shapes)


def chunk_layout(batch: int, heads: int = HEADS_PER_RANK, *, chunk_rows: int | None = None) -> tuple[int, int]:
    """``(chunk rows, ring slots)`` of a chunked call (``batch > MAX_ROWS``):
    8-row chunks at B16/B32/B48/B64, attention DP2's 24 and 40 group rows and
    DP4's 24 (amortizing exchanges), else 4 (also attention DP2's B128 and DP4's: 64
    group rows of six heads, 32 of twelve, for VMEM); ring slots
    4 at B32 with three heads per rank, 3 for 8-row chunks, else 2
    (``persistent_scratch`` uses 4 for FP8 query packets, 5 at
    ``KernelConfig.dcp_five_ring_slots_shapes``). ``chunk_rows``
    overrides the width and keeps at least three slots for a staged combine."""
    bf16_wire = _config().dcp_query_wire == "bf16"
    wide = batch <= 16 or batch in (32, 40, 48, 64) and not (batch == 64 and heads == 6) and not (
        batch == 48 and heads == 6 and bf16_wire) or batch == 24 and heads == 6
    if heads == DP4_HEADS:
        wide = batch <= 24
    rows = chunk_rows if chunk_rows is not None else 8 if wide else 4
    ring = 4 if batch == 32 and heads == HEADS_PER_RANK else 3 if wide or chunk_rows is not None else 2
    if batch == 48 and heads == 6 and bf16_wire:
        ring = _config().dcp_ring_slots_b96
    if rows not in (4, 8) or batch % rows or rows > MAX_ROWS or ring not in (2, 3, 4):
        raise ValueError(f"DCP chunks: {rows} rows must divide the batch {batch} (<= {MAX_ROWS}), ring 2, 3 or 4")
    return rows, ring

GROUP = _config().dcp_group
GLOBAL_PAGES = _config().dcp_tables == "global"
SPAN = 4  # pages per step
SELECT_CALL_TOKENS = 1024  # dsa_select.TopkSelect.lanes' tokens a call (through IndexScorer.lanes)
BUFFERS = 4  # steps in flight
GATHER_ISSUE_UNROLL = 4  # listed sublane rows a trip of a gathered step's DMA issue loop
LSE_PAIR_ROWS = 2  # BF16 packet rows of a log-sum-exp row's DMA: the row and its pair in one packed sublane
FINISH_GROUP_ROWS = 32  # merged rows a trip of attend's ``finish`` (KernelConfig.dcp_finish_under_tail_shapes)


def div_mod(x, d: int):
    """``(x // d, x % d)`` of an int32 ``x``: a shift and a mask when ``x`` is traced and ``d`` a power of two
    (the same floor and remainder for every ``x``), else the division."""
    if isinstance(x, (int, np.integer)) or d & (d - 1):
        return x // d, x % d
    return jax.lax.shift_right_arithmetic(x, d.bit_length() - 1), x & (d - 1)


def issue_in_trips(first, end, one, unroll: int = GATHER_ISSUE_UNROLL) -> None:
    """``one(entry)`` for every ``entry`` in ``[first, end)`` (traced), in order: ``unroll`` independent entries a trip, so
    their SMEM reads and address arithmetic overlap, then the remainder one a trip."""
    trips = jnp.maximum(end - first, 0) // unroll

    @pl.loop(0, trips)
    def unrolled(t):
        for k in range(unroll):
            one(first + t * unroll + k)

    pl.loop(first + trips * unroll, end)(one)


def page_plan(batch: int, heads: int = HEADS_PER_RANK, sequence_rows: int = 1,
              cache_dtype=jnp.bfloat16, *, force_chunks=False) -> dict:
    """The decoder's page buffers for ``batch`` rows of ``heads`` heads per
    rank (``sequence_rows`` per sequence): ``span`` pages per step and
    ``buffers`` steps in flight, sized to fit VMEM. Up to four rows and plain
    decode: ``SPAN`` x ``BUFFERS`` (3 buffers chunked, except attention DP2's
    and DP4's FP8 B128, whose long-context page reads outrun three; FP8 B64 and B96
    stage twice the span, see ``staged_folds``). Verifies above four rows:
    half the span, twice the buffers (4 at B64 and attention DP's B32), 3/4
    chunked; two fewer at the 8-row verifies with the BF16 query wire."""
    if batch <= 4:
        return {"span": SPAN, "buffers": BUFFERS}
    if sequence_rows == 1:
        deep = (batch == 64 and heads == 6 or batch == 32 and heads == DP4_HEADS) and (
            cache_dtype == jnp.float8_e4m3fn)
        return {"span": SPAN, "buffers": 3 if chunked(batch) and not deep else BUFFERS}
    span = max(1, SPAN // 2)
    buffers = 4 if batch == 64 or (batch == 32 and heads != HEADS_PER_RANK) else BUFFERS * SPAN // span
    if batch == 8 and cache_dtype == jnp.float8_e4m3fn and _config().dcp_query_wire == "bf16":
        # The 8-row verifies' BF16 query slots take the VMEM of two page steps
        # (their register spills exceed the reserve otherwise).
        buffers -= 2
    return {"span": span, "buffers": buffers if not chunked(batch, force_chunks) else max(2, buffers * 3 // 4)}


# Page steps in flight of the DCP32 decoder stack's verifies of 8-row sequences
# with BF16 query packets, by rows a call (see target_page_plan).
BF16_VERIFY8_STEPS = {16: 4, 64: 2}
# Page steps in flight of its DCP32 B4x4 verify with one QK and one PV for a sequence's
# four rows (six miss VMEM).
GROUPED_VERIFY4_STEPS = 4
# Page steps in flight of its DCP32 B16x4 verify, with one score-and-select pass at 64
# rows (three miss VMEM).
ONE_PASS_VERIFY_STEPS = 2
# Page steps in flight of attention DP2's two-page verifies (two_page_verify): the VMEM of
# the six one-page steps they replace.
TWO_PAGE_VERIFY_STEPS = 3
# Of those (requests, rows per sequence), the verifies whose step folds its pages in one rolled loop
# (DcpAttention._fold_verify_pages): an unrolled copy a page outgrows their DCP chunk loop's instruction overlay.
ROLLED_PAGE_FOLD_SHAPES = ((48, 4), (64, 4))


def gathered_ring(batch: int, heads: int, sequence_rows: int, gathered: bool) -> bool:
    """Kimi-K3.1's gathered fold at attention DP2's 64 group rows (plain B128, B32 x 4 verifies): three
    query/partial ring slots instead of two (four with FP8 query packets, see ``persistent_scratch``), so each
    chunk's combine is waited a chunk after its send. The
    gathered fold reads few pages a row, so the decoder stack keeps fewer page steps in flight for the VMEM
    (:func:`target_page_plan`)."""
    return gathered and heads == 6 and batch == 64 and sequence_rows in (1, 4)


def target_page_plan(batch: int, heads: int = HEADS_PER_RANK, sequence_rows: int = 1,
                     cache_dtype=jnp.bfloat16, *, index_keys: bool = False, gathered: bool = False) -> dict:
    """:func:`page_plan` for the decoder stack. Its B2 x 8 and B8 x 8 verifies
    with BF16 query packets run out of VMEM at compile with page_plan's steps
    in flight, so they keep fewer (prefetch depth only: outputs are
    bit-identical); so do :func:`gathered_ring`'s calls (``gathered``: the
    call runs the gathered fold): three steps plain, two in verifies."""
    plan = page_plan(batch, heads, sequence_rows, cache_dtype)
    if gathered_ring(batch, heads, sequence_rows, gathered) and cache_dtype == jnp.float8_e4m3fn:
        return {**plan, "buffers": 3 if sequence_rows == 1 else 2}
    if (heads == HEADS_PER_RANK and sequence_rows == 8 and batch in BF16_VERIFY8_STEPS
            and cache_dtype == jnp.float8_e4m3fn and _config().dcp_query_wire == "bf16"):
        return {**plan, "buffers": BF16_VERIFY8_STEPS[batch]}
    if index_keys and cache_dtype == jnp.float8_e4m3fn and _grouped_indexed_verify(batch, GROUP, heads, sequence_rows):
        return {**plan, "buffers": GROUPED_VERIFY4_STEPS}
    if (index_keys and cache_dtype == jnp.float8_e4m3fn and heads == HEADS_PER_RANK
            and verify_shape(batch, sequence_rows) == (16, 4)):
        return {**plan, "buffers": ONE_PASS_VERIFY_STEPS}
    if two_page_verify(batch, heads, sequence_rows, cache_dtype, gathered):
        return {**plan, "buffers": TWO_PAGE_VERIFY_STEPS}
    return plan


MAX_GROUPS = 2  # row groups of a call (see packet_layout)


def packet_layout(batch: int, heads: int = HEADS_PER_RANK) -> tuple[int, int]:
    """``(head slots, row groups)`` of a call with ``batch`` rows of ``heads``
    heads per rank. Head slots are the packet rows per rank and batch row.
    B2 runs two groups whose exchanges overlap the other group's attention
    (used at B2 only; above it the DMA count doubles); a group's packet slice
    must be a multiple of 8 rows unless it has 4-row slots, so B2 pads its
    three heads with a zero slot. Otherwise one group of a slot per head."""
    return (4, 2) if batch == 2 and heads == HEADS_PER_RANK else (heads, 1)

def owner_index(table):
    """This rank's page-owner index from a static per-mesh-position table
    (``table[p]`` for mesh position ``p``, e.g. its vLLM TP rank); None: the
    mesh position. Works in a kernel or at the XLA level."""
    rank = jax.lax.axis_index("tp")
    if table is None:
        return rank
    owner = 0
    for position, value in enumerate(table):
        owner = jnp.where(rank == position, value, owner)
    return owner


@dataclasses.dataclass(frozen=True)
class DcpCache:
    """This rank's latent pages in HBM: ``pool_ref`` the per-MLA-layer tuple
    of vLLM's unified pools (``[blocks, 128, packing, 640]``, token ``t`` of a
    block at ``[t // packing, t % packing]``), picked by the traced layer index
    ``layer``. ``table_ref`` is the flat ``[rows * pages]`` int32 block table
    in SMEM (``pages`` entries per row), ``group`` the DCP group size,
    ``global_pages`` the table convention (see the module docstring).

    vLLM's pages hold stale bytes past a request's tokens and in lanes
    576:640 (freed blocks, KDA state that reads as NaN in bf16); the
    attention zeroes both before they reach the MXU."""

    pool_ref: Any
    table_ref: Any
    pages: int
    layer: Any = None
    group: int = GROUP
    global_pages: bool = GLOBAL_PAGES
    # Which pages this rank holds: global page g is on the rank whose owner
    # index is g % group. Default: its member index (mesh order); a P/D
    # decoder uses its vLLM TP rank (see owner_index), the order the KV
    # transfer's destination units follow.
    owner: Any = None
    # The table row of attention row ``b`` (default ``b``): attention DP
    # attends its group's rows of the batch-wide table.
    table_row: Callable[[Any], Any] | None = None

    @property
    def dtype(self):
        return self.pool_ref[0].dtype

    @property
    def page_tokens(self):
        ref = self.pool_ref[0]
        return ref.shape[-3] * ref.shape[-2]

    def start_page_copy(self, row, local, member, destination, semaphore):
        """Start the DMA of ``row``'s local page ``local`` on ``member``."""
        entry = local * self.group + member if self.global_pages else local
        if self.table_row is not None:
            row = self.table_row(row)
        block = self.table_ref[row * self.pages + entry]
        for index, ref in enumerate(self.pool_ref):
            @pl.when(self.layer == index)
            def start(ref=ref):
                tpu.make_async_copy(ref.at[block], destination, semaphore).start()

    def start_native_copies(self, row, locals_, member, destinations, semaphore):
        """Start the DMAs of ``row``'s local pages ``locals_`` on ``member``
        into ``[page_tokens, 640]`` ``destinations`` (see ``native_pages``):
        each DMA retiles a pool block into the buffer's native tile. Its
        descriptor setup is not predicated, so the layer's pool is picked by
        one binary tree of branches for all the pages, not per pool."""
        if self.table_row is not None:
            row = self.table_row(row)
        blocks = [self.table_ref[row * self.pages + (local * self.group + member if self.global_pages else local)]
                  for local in locals_]

        def pick(first, end):
            if end - first == 1:
                for block, destination in zip(blocks, destinations):
                    tpu.make_async_copy(self.pool_ref[first].at[block].reshape(self.page_tokens, LANES),
                                        destination, semaphore).start()
                return
            middle = (first + end) // 2
            pl.when(self.layer < middle)(lambda: pick(first, middle))
            pl.when(self.layer >= middle)(lambda: pick(middle, end))

        pick(0, len(self.pool_ref))


@dataclasses.dataclass(frozen=True)
class DcpWorkspace:
    # Persistent: peers' remote copies land here.
    gathered: Any  # BF16 queries, or FP8 query/scale packets as uint8
    send: Any  # [G, slots B, 640] bf16 (chunked calls with two send buffers: [2, G, ...])
    receive: Any  # [2, G, slots B, 640] bf16
    gather_semaphores: Any  # DMA [2 (send, receive), 2 (parity), MAX_GROUPS (row group)]
    combine_semaphores: Any  # DMA [2, 2, MAX_GROUPS]
    # Scoped to one MLA invocation.
    queries: Any  # [B, head_rows, 640], cache dtype; head slots padded to 16
    pages: Any  # [buffers, span * page_rows, packing, 640], cache dtype
    page_semaphores: Any  # DMA [buffers] (two per buffer at short_ring calls)
    maximum: Any  # [B, head_rows, 1] f32 (per head slot)
    denominator: Any  # [B, head_rows, 1] f32
    accumulator: Any  # [B, head_rows, 512] f32
    own_rows: Any  # [slots B, 640] f32 (chunked calls: chunk_rows_shape)
    new_rows: Any  # [slots B, 640] f32 (chunked calls: chunk_rows_shape)
    merged: Any  # chunked calls: chunk_rows_shape(512) or column_blocks_shape merged outputs (else a placeholder)
    lookup_bounds: Any  # each row's first step; at locate_after calls then each sequence row's next one with steps
    lookup_counts: Any
    query_scale: Any  # [held, heads, 1] FP32 dequantization scale for FP8 Q
    query_wires: Any = None  # HBM query_wire_shape: every chunk's query packets (KernelConfig.dcp_query_wire_shapes)


def chunked(batch, force=False) -> bool:
    """Whether a call of ``batch`` rows runs as chunks of ``MAX_ROWS``
    (``force``: even a single chunk, e.g. for the two-stage combine)."""
    return batch > MAX_ROWS or force


GROUPED_SPEC_SHAPES = ((4, 4), (8, 4), (8, 8), (16, 8), (32, 8), (32, 4), (64, 8), (64, 4))


def _grouped_spec(batch, group, heads, sequence_rows):
    """Verifier shapes (rows per call, rows per sequence) supported by grouped
    FP8 QK/PV and query transport: DCP32 with three heads per rank, or
    attention DP2's DCP16 with six (the same 96-row score tile)."""
    if group == 16 and heads == 6:
        return ((batch, sequence_rows) in (*GROUPED_SPEC_SHAPES, (16, 4))
                or (batch * 2 // sequence_rows, sequence_rows) in _config().dcp_grouped_verify_shapes)
    return group == 32 and heads == HEADS_PER_RANK and (batch, sequence_rows) in GROUPED_SPEC_SHAPES


def one_sequence_of_eight(rows, sequence_rows) -> bool:
    """A call of one sequence of 8 rows with no attention DP: Kimi-K3.1's B1x8 at DCP32, whose
    kernels take their own forms of the select, the attention, the commit and the experts."""
    return (rows, sequence_rows) == (8, 8) and _config().attention_dp == 1


def two_sequences_of_eight(rows, sequence_rows) -> bool:
    """A call of two sequences of 8 rows with no attention DP: Kimi-K3.1's B2x8 at DCP32, whose
    select takes the 8-row window form with ``KernelConfig.dsa_select_window_rows`` 0."""
    return (rows, sequence_rows) == (16, 8) and _config().attention_dp == 1


def verify_shape(rows, sequence_rows):
    """A verify call's (requests, rows a sequence) with no attention DP, which picks a kernel's
    form at Kimi-K3.1's DCP32 shapes; None for any other call."""
    return (rows // sequence_rows, sequence_rows) if sequence_rows > 1 and _config().attention_dp == 1 else None


# Kimi-K3.1's DCP32 verify shapes in serving (:func:`verify_shape`).
VERIFY_SHAPES = ((1, 8), (2, 4), (2, 8), (4, 4), (8, 4), (16, 4))
# The DCP32 verify shapes whose select takes the seeded window form (dsa_select.select_form).
SEEDED_SELECT_SHAPES = ((4, 4), (2, 8), (4, 8), (8, 4), (16, 4))
# The verify shapes whose rows read a page step's selection as its two mask tiles.
MASK_TILE_SHAPES = ((2, 4), (4, 4), (8, 4), (16, 4), (2, 8), (4, 8), (8, 8))


def _grouped_indexed_verify(batch, group, heads, sequence_rows):
    """Kimi-K3.1's DCP32 B4x4 verify: grouped QK and PV, as at :func:`_grouped_spec`'s shapes."""
    return group == 32 and heads == HEADS_PER_RANK and (batch, sequence_rows) == (16, 4)


def query_wire_rows(heads, chunk):
    """Rows of a ``[rows, 128]`` BF16 query packet that holds a chunk's rows but its padding row, whole tiles."""
    return -(-heads * (chunk - 1) * (LANES // 128) // 16) * 16


def query_wire_shape(batch, group=GROUP, heads=HEADS_PER_RANK):
    """A chunked call's HBM query wire: ``[chunks, G, packet rows, 640]`` FP8 query packets, a slot for every
    chunk's packet of every member."""
    chunk = chunk_layout(batch, heads)[0]
    return (batch // chunk, group, packet_layout(batch, heads)[0] * chunk, LANES)


# Partial-output ring slots of a chunked call with queries ahead (:func:`queries_ahead`) or with query wires at
# KernelConfig.dcp_query_wire_deep_ring_shapes: a chunk merges half of them later in the chunk loop, so each rank runs
# that many chunks ahead of the slowest peer before it waits.
QUERIES_AHEAD_COMBINE_SLOTS = 6


def queries_ahead(batch, group, heads, sequence_rows) -> bool:
    """Whether a chunked call with FP8 query packets keeps a query ring slot a chunk and sends every chunk's packets
    before the score (``KernelConfig.dcp_queries_ahead_shapes``; callers check the packets' dtype)."""
    return (group == 16 and heads == 6 and _config().attention_dp == 2 and chunked(batch)
            and (batch * 2 // sequence_rows, sequence_rows) in _config().dcp_queries_ahead_shapes)


def verify_chunk_rows(batch, heads, sequence_rows) -> int | None:
    """``chunk_layout``'s ``chunk_rows`` for an attention DP2 verify of ``batch`` group rows: 4 at
    ``KernelConfig.dcp_four_row_chunk_shapes``, else None (its default width)."""
    if (heads == 6 and _config().attention_dp == 2 and sequence_rows == 4 and chunked(batch)
            and (batch * 2 // sequence_rows, sequence_rows) in _config().dcp_four_row_chunk_shapes):
        return 4
    return None


def persistent_scratch(batch, group=GROUP, heads=HEADS_PER_RANK, *,
                       cache_dtype=jnp.bfloat16, sequence_rows=1, fp8_wire=False, force_chunks=False,
                       chunk_rows=None, bf16_operands=False, query_wire_tiles=False, query_relay=False,
                       combine_columns=False, four_slots=False, gathered=False, query_wires=False,
                       double_send=False):
    # KernelConfig.dcp_query_wire "fp8": send the receiver's identical FP8 operand and lossless FP32 scale
    # (``fp8_wire``: for any shape, e.g. the MLA DSpark draft's two heads). "bf16" (default): BF16 packets, the
    # receiver quantizing exactly as _pack_fp8_query would (``_store_query``).
    # Plain attention DP2 holds six heads for B/2 rows, DP4 twelve for B/4.
    # Speculative attention
    # retains full-precision owner queries for its causal new-token fold.
    plain = sequence_rows == 1 and (
        (batch in (32, 64) and heads == HEADS_PER_RANK)
        or (group == 16 and batch in (16, 32, 40, 48, 64, 128) and heads == 6)
        or (group == 8 and batch in (16, 24, 32) and heads == DP4_HEADS))
    # ``bf16_operands`` (DcpAttention.bf16_operands): BF16 query packets.
    # Attention DP2's 128 group rows (B256) always send FP8: with it the 4-slot ring hides the combine's wait (measured: the
    # B256 MLA attend 520 -> 282 us).
    fp8_default = group == 16 and heads == 6 and batch == 128 and sequence_rows in (1, 2, 4)  # (B256's plain decode, B128x2 and B64x4 verifies)
    # Attention DP2 at KernelConfig.dcp_fp8_query_shapes too, verifies included in the four-slot ring.
    listed = (group == 16 and heads == 6 and _config().attention_dp == 2
              and (batch * 2 // sequence_rows, sequence_rows) in _config().dcp_fp8_query_shapes)
    fp8_default = fp8_default or listed
    query_dtype = (jnp.uint8 if (_config().dcp_query_wire == "fp8" or fp8_default) and cache_dtype == jnp.float8_e4m3fn
                   and not bf16_operands and (plain or fp8_wire or fp8_default or _grouped_spec(batch, group, heads, sequence_rows))
                   else jnp.bfloat16)
    if chunked(batch, force_chunks):
        chunk, ring = chunk_layout(batch, heads, chunk_rows=chunk_rows)
        rows = packet_layout(batch, heads)[0] * chunk
        if query_dtype == jnp.uint8 and (listed or not (group == 16 and sequence_rows > 1 and batch != 128)):
            # The smaller query buffers make two-chunk lookahead fit at B64.
            # Attention DP's verifies keep one chunk ahead, except at 128 group rows
            # and at dcp_fp8_query_shapes.
            ring = 4
            if listed and (batch * 2 // sequence_rows, sequence_rows) in _config().dcp_five_ring_slots_shapes:
                ring = 5  # queries three chunks ahead
        elif gathered_ring(batch, heads, sequence_rows, gathered) and chunk_rows is None:
            ring = 3
        if four_slots or (group == 16 and heads == 6 and batch == 128 and sequence_rows in (2, 4) and query_dtype == jnp.bfloat16):
            ring = 4  # (B256's verifies: the plain B256's depth, with the BF16 wire)
        ahead = query_dtype == jnp.uint8 and not query_wires and queries_ahead(batch, group, heads, sequence_rows)
        # (Twice the chunks already defer every merge past the loop.)
        query_ring, combine_ring = ((batch // chunk, min(QUERIES_AHEAD_COMBINE_SLOTS, 2 * (batch // chunk))) if ahead
                                    else (ring, ring))
        if query_wires and (batch * 2 // sequence_rows, sequence_rows) in _config().dcp_query_wire_deep_ring_shapes:
            combine_ring = QUERIES_AHEAD_COMBINE_SLOTS
        queries = (tpu.VMEM((query_ring, group, query_wire_rows(heads, chunk), 128), jnp.bfloat16)
                   if query_wire_tiles and query_dtype == jnp.bfloat16
                   else tpu.VMEM((query_ring, group, rows, LANES), query_dtype))
        gather_semaphores = tpu.SemaphoreType.DMA((2, 2 * query_ring if query_relay else query_ring))
        if query_wires:
            # The wire holds the gathered packets (query_wire_shape): one slot a chunk's packets are staged in from
            # it, then this rank's packets of every chunk (group a slot); semaphores of each chunk's direct and
            # forwarded packets, then the staging copy's.
            count = batch // chunk
            if query_dtype != jnp.uint8 or not query_relay or chunk_rows is not None:
                raise ValueError("query wires take relayed FP8 query packets")
            queries = tpu.VMEM((1 + -(-count // group), group, rows, LANES), query_dtype)
            gather_semaphores = tpu.SemaphoreType.DMA((2, 2 * count + 1))
        # ``double_send``: two send buffers, alternate chunks' (_attend_chunked).
        sends = (2, ) if double_send else ()
        return (
            queries,
            tpu.VMEM((*sends, group, *(combine_packet_shape(rows) if combine_columns else (rows, LANES))), jnp.bfloat16),
            tpu.VMEM((combine_ring, group, *(combine_packet_shape(rows) if combine_columns else (rows, LANES))),
                     jnp.bfloat16),
            gather_semaphores,
            tpu.SemaphoreType.DMA((2, combine_ring)),
        )
    rows = packet_layout(batch, heads)[0] * batch
    return (
        tpu.VMEM((2, group, rows, LANES), query_dtype),
        tpu.VMEM((group, *(combine_packet_shape(rows) if combine_columns else (rows, LANES))), jnp.bfloat16),
        tpu.VMEM((2, group, *(combine_packet_shape(rows) if combine_columns else (rows, LANES))), jnp.bfloat16),
        tpu.SemaphoreType.DMA((2, 2, MAX_GROUPS)),
        tpu.SemaphoreType.DMA((2, 2, MAX_GROUPS)),
    )


# persistent_scratch's VMEM buffers, ahead of its semaphores.
PERSISTENT_BUFFERS = 3
PERSISTENT_NAMES = ("dcp gathered queries", "dcp send packets", "dcp received packets",
                    "dcp gather semaphores", "dcp combine semaphores")


def native_pages(batch, heads=HEADS_PER_RANK, sequence_rows=1, cache_dtype=jnp.bfloat16) -> bool:
    """Whether a call stages pages as ``[span * page_tokens, 640]`` in the
    MXU's native tile (retiled by the DMA) rather than as the pool's
    ``[span * 128, packing, 640]`` blocks, whose loads relayout every tile:
    attention DP2's plain B80, B96 and B128 (40, 48 and 64 group rows of six heads)
    and FP8 B32, B48 and B64 (16, 24 and 32; not under the opt-in ``mla_decode_ktile=2048``);
    attention DP4's plain B96 and B128 and FP8 B64 (24, 32 and 16 rows)."""
    if heads == DP4_HEADS:
        return sequence_rows == 1 and (
            batch in (24, 32) or batch == 16 and cache_dtype == jnp.float8_e4m3fn)
    return heads == 6 and sequence_rows == 1 and (
        batch in (40, 48, 64) or batch in (16, 24, 32) and cache_dtype == jnp.float8_e4m3fn
        and _config().mla_decode_ktile == 1024)


def native_dp2_verify(batch, heads, sequence_rows, cache_dtype) -> bool:
    """Whether attention DP2's FP8 verify of ``batch`` group rows stages pages as :func:`native_pages` does
    (``KernelConfig.dcp_native_verify_shapes``)."""
    dp = _config().attention_dp
    return (dp == 2 and heads == 6 and sequence_rows > 1 and cache_dtype == jnp.float8_e4m3fn
            and (batch * dp // sequence_rows, sequence_rows) in _config().dcp_native_verify_shapes)


def _static_zero(value) -> bool:
    """Whether ``value`` is the static 0 (not a traced value), so an offset by it is left out of the trace."""
    return isinstance(value, int) and value == 0


def two_page_verify(batch, heads, sequence_rows, cache_dtype, gathered) -> bool:
    """Whether attention DP2's gathered FP8 verify of ``batch`` group rows, whose steps would hold one 512-token page,
    stages two pages a step and folds each on its own (``KernelConfig.dcp_two_page_verify_shapes``,
    ``DcpAttention.page_folds``)."""
    dp = _config().attention_dp
    return (gathered and dp == 2 and heads == 6 and sequence_rows > 1 and cache_dtype == jnp.float8_e4m3fn
            and (batch * dp // sequence_rows, sequence_rows) in _config().dcp_two_page_verify_shapes)


def staged_folds(batch, heads=HEADS_PER_RANK, sequence_rows=1, cache_dtype=jnp.bfloat16) -> int:
    """Softmax folds per page step. Attention DP2's FP8 B48, B64, B80 and B96
    (24, 32, 40 and 48 group rows) and DP4's B64 and B96 (16 and 24) stage two: one page wait, row
    lookup, pool pick and QK per 2048 tokens, folded as two 1024-token parts
    in order (the normalization and FP8 probability boundaries of 1024-token
    steps, so outputs are unchanged). Their rows end with a static tail
    (``DcpAttention._staged_tail``), which B128 has no VMEM for."""
    if heads == DP4_HEADS:
        return 2 if (native_pages(batch, heads, sequence_rows, cache_dtype)
                     and batch in (16, 24) and cache_dtype == jnp.float8_e4m3fn) else 1
    return 2 if (native_pages(batch, heads, sequence_rows, cache_dtype) and batch in (24, 32, 40, 48)
                 and cache_dtype == jnp.float8_e4m3fn and _config().mla_decode_ktile == 1024) else 1


def short_ring(batch, heads=HEADS_PER_RANK, sequence_rows=1, cache_dtype=jnp.bfloat16) -> bool:
    """Whether a call's chunks of short rows keep two rows a page buffer (``KernelConfig.dcp_short_tail_ring_shapes``,
    ``DcpAttention._attend_short_ring``): staged calls, whose short rows fill only a buffer's first part. Each part
    then counts its DMAs on a semaphore of its own."""
    dp = _config().attention_dp
    return (dp == 2 and (batch * dp // sequence_rows, sequence_rows) in _config().dcp_short_tail_ring_shapes
            and staged_folds(batch, heads, sequence_rows, cache_dtype) == 2)


def scoped_scratch(batch, span=SPAN, buffers=BUFFERS, heads=HEADS_PER_RANK, group=GROUP,
                   cache_dtype=jnp.bfloat16, page_tokens=PAGE_TOKENS, *, sequence_rows=1,
                   force_chunks=False, chunk_rows=None, bf16_operands=False, native=False, compact_new_rows=False,
                   gathered=False, column_blocks=False):
    """``native``: pages staged as ``native_pages`` does, at a shape it does not list. ``compact_new_rows``
    (chunked verifies): each row's new-token latent once (``[chunks, 8, 640]``), not once a head slot.
    ``gathered``: the call runs the gathered fold (:func:`two_page_verify`). ``column_blocks`` (chunked calls):
    the merged rows as :func:`column_blocks_shape`."""
    rows = packet_layout(batch, heads)[0] * batch
    tile = head_rows(batch, group, heads)
    packing = 4 // jnp.dtype(cache_dtype).itemsize
    # FP8 doubles tokens per physical page. The opt-in mla_decode_ktile=2048
    # folds 2048 tokens per step for plain DP2 B64 (32 local rows).
    wide = _config().mla_decode_ktile == 2048
    if wide and (group != 16 or heads != 6 or cache_dtype != jnp.float8_e4m3fn
                 or page_tokens != 512):
        raise ValueError(
            "mla_decode_ktile=2048 requires DCP16, six heads per rank and "
            "FP8 e4m3fn KV with 512-token pages")
    if cache_dtype == jnp.float8_e4m3fn and (batch in (8, 16, 32, 64)
                                             or two_page_verify(batch, heads, sequence_rows, cache_dtype, gathered)):
        span = 4 if wide and batch == 32 and sequence_rows == 1 else min(span, SPAN * PAGE_TOKENS // page_tokens)
    else:
        span = span * PAGE_TOKENS // page_tokens
    span = max(1, span) * staged_folds(batch, heads, sequence_rows, cache_dtype)
    pages = ((buffers, span * page_tokens, LANES) if native or native_pages(batch, heads, sequence_rows, cache_dtype)
             else (buffers, span * page_tokens // packing, packing, LANES))
    held = chunk_layout(batch, heads, chunk_rows=chunk_rows)[0] if chunked(batch, force_chunks) else batch  # rows whose attention state is live at once
    return (
        tpu.VMEM((held, tile, LANES), jnp.bfloat16 if bf16_operands else cache_dtype),
        tpu.VMEM(pages, cache_dtype),
        tpu.SemaphoreType.DMA((buffers * (2 if short_ring(batch, heads, sequence_rows, cache_dtype) else 1), )),
        tpu.VMEM((held, tile, 1), jnp.float32),
        tpu.VMEM((held, tile, 1), jnp.float32),
        tpu.VMEM((held, tile, LATENT), jnp.float32),
        *((tpu.VMEM(chunk_rows_shape(batch, LANES, heads, chunk_rows=chunk_rows), jnp.float32),
           tpu.VMEM(_compact_rows_shape(batch, heads, chunk_rows) if compact_new_rows and sequence_rows > 1
                    else chunk_rows_shape(batch, LANES, heads, chunk_rows=chunk_rows), jnp.float32),
           tpu.VMEM(column_blocks_shape(batch, heads, chunk_rows=chunk_rows) if column_blocks
                    else chunk_rows_shape(batch, LATENT, heads, chunk_rows=chunk_rows), jnp.float32))
          if chunked(batch, force_chunks) else
          (tpu.VMEM((rows, LANES), jnp.float32),
           tpu.VMEM((rows, LANES), jnp.float32),
           tpu.VMEM((8, 128), jnp.float32))),
        tpu.SMEM(((2 if locate_after(batch, heads, sequence_rows) else 1) * batch if _lookup_rows(batch, heads)
                  else 1,), jnp.int32),
        tpu.SMEM((batch if _lookup_rows(batch, heads) else 1,), jnp.int32),
        tpu.VMEM((held, tile, 1), jnp.float32),
    )


def combine_packet_shape(rows):
    """``DcpAttention.combine_columns``: a peer's packet, the 512 latent lanes as four columns of 128 lanes, then
    the log-sum-exps' tile."""
    return (LATENT // 128 * rows + 8, 128)


def host_combine_scratch(batch, heads=HEADS_PER_RANK, *, index_keys, cache_dtype=jnp.bfloat16, sequence_rows=1) -> tuple:
    """The two-stage combine's buffers (``DcpAttention.host_combine``: stage-two
    receive, send, DMA semaphores) for a call of ``batch`` rows, or ``()`` where
    the call keeps the one-stage combine. Two stages: Kimi-K3.1 (``index_keys``)
    at DCP32, ``KernelConfig.dcp_host_combine_shapes``, chunked calls, plain rows
    or cached FP8 verify sequences."""
    cached = sequence_rows > 1 and cache_dtype == jnp.float8_e4m3fn
    if (not index_keys or _config().attention_dp != 1
            or (batch // sequence_rows, sequence_rows) not in _config().dcp_host_combine_shapes):
        return ()
    if not (GROUP == 4 * HOST_LANES and chunked(batch) and (sequence_rows == 1 or cached)):
        return ()
    ring = persistent_scratch(batch, heads=heads, cache_dtype=cache_dtype, sequence_rows=sequence_rows)[0].shape[0]
    rows = packet_layout(batch, heads)[0] * chunk_layout(batch, heads)[0]
    hosts = GROUP // HOST_LANES
    return (tpu.VMEM((ring, hosts, rows, LANES), jnp.bfloat16), tpu.VMEM((hosts, rows, LANES), jnp.bfloat16),
            tpu.SemaphoreType.DMA((2, ring)))


HOST_COMBINE_NAMES = ("dcp stage-two receive", "dcp stage-two send", "dcp stage-two semaphores")


def head_rows(batch, group=GROUP, heads=HEADS_PER_RANK):
    """Rows of a step's score tile: the group's head slots, rounded up to 16."""
    slots = packet_layout(batch, heads)[0] * group
    return -(-slots // 16) * 16


def _compact_rows_shape(batch, heads, chunk_rows):
    """``scoped_scratch``'s compact new-token latents: ``[chunks, rows padded to 8, 640]``."""
    chunk = chunk_layout(batch, heads, chunk_rows=chunk_rows)[0]
    return (batch // chunk, -(-chunk // 8) * 8, LANES)


def chunk_rows_shape(batch, lanes, heads=HEADS_PER_RANK, *, chunk_rows=None):
    """Chunked calls: per-chunk row buffers ``[chunks, rows padded to 8,
    lanes]`` (a chunk's packet rows, ``slots x chunk``, need not be a
    multiple of the f32 tile; chunks are indexed on the leading dim)."""
    chunk = chunk_layout(batch, heads, chunk_rows=chunk_rows)[0]
    rows = packet_layout(batch, heads)[0] * chunk
    return (batch // chunk, -(-rows // 8) * 8, lanes)


def column_blocks_shape(batch, heads=HEADS_PER_RANK, *, chunk_rows=None):
    """Chunked calls' merged rows in 128-lane column blocks (``scoped_scratch``'s ``column_blocks``):
    ``[512 / 128, chunks x packet rows, 128]``, packet row ``slots b + h`` of batch row ``b``'s head slot
    ``h``, so a head slot's rows are evenly strided in each block."""
    chunk = chunk_layout(batch, heads, chunk_rows=chunk_rows)[0]
    rows = packet_layout(batch, heads)[0] * chunk
    if rows % 8:
        raise ValueError(f"merged column blocks need whole f32 tiles of packet rows a chunk, not {rows}")
    return (LATENT // 128, batch // chunk * rows, 128)


def store_column_blocks(merged, c, merged_rows):
    """Chunk ``c``'s (may be traced) merged packet rows ``merged_rows`` [rows, 512] into ``merged``
    (``column_blocks_shape``), as four aligned [rows, 128] pieces."""
    rows = merged_rows.shape[0]
    first = c * rows if isinstance(c, int) else pl.multiple_of(c * rows, 8)
    for block in range(LATENT // 128):
        merged[block, pl.ds(first, rows), :] = merged_rows[:, 128 * block:128 * (block + 1)]


def column_block_head_rows(merged, slots, first, size, k):
    """Head slot ``k``'s merged ``[size, 512]`` of batch rows ``first ..`` (may be traced) from ``merged``
    (``column_blocks_shape``, ``slots`` head slots a row): a strided load a block."""
    return jnp.concatenate([merged[block, pl.ds(slots * first + k, size, stride=slots), :]
                            for block in range(LATENT // 128)], axis=1)


SCOPED_NAMES = ("dcp query columns", "dcp latent pages", "dcp page semaphores", "dcp maximum",
                "dcp denominator", "dcp accumulator", "dcp own rows", "dcp new rows", "dcp merged",
                "dcp lookup bounds", "dcp lookup counts", "dcp query scales")


class DcpAttention:
    """One DCP attention invocation for ``batch`` rows at ``position_ref``."""

    def __init__(self, cache: DcpCache, workspace: DcpWorkspace, position_ref, batch, *,
                 skip=(), sequence_rows=1, heads=HEADS_PER_RANK,
                 chunk_rows=None, cache_verify_rows=False, live_ref=None, gather=False):
        if batch > MAX_ROWS:
            chunk = chunk_layout(batch, heads, chunk_rows=chunk_rows)[0]  # validates
            if chunk % sequence_rows:
                raise ValueError(
                    f"DCP chunks of {chunk} rows must hold whole {sequence_rows}-row sequences")
        if sequence_rows < 1 or batch % sequence_rows:
            raise ValueError("sequence_rows must divide the batch")
        if cache.group not in (8, 16, 32):
            raise ValueError("DCP groups are 8, 16 or 32 consecutive ranks")
        self.cache, self.ws, self.position_ref, self.batch = cache, workspace, position_ref, batch
        # sequence_rows > 1 (speculative verify): each group of rows is one
        # sequence's consecutive tokens. All rows attend the pool below the
        # group's first position; its new tokens fold in causally after the merge.
        self.sequence_rows = sequence_rows
        self.chunk_rows = chunk_rows
        self.cache_verify_rows = cache_verify_rows
        # Serving slots (nonzero: a request; zero: a padding row): padding
        # sequences read no pages, and chunks after the last live row are skipped.
        self.live_ref = live_ref
        # Kimi-K3.1's indexer (dsa_decode.IndexScorer, set by the MLA layer):
        # index fields on the query packets (unchunked) or their own all-gather,
        # every row scored, then one select, before the attention; rows of more
        # than INDEX_TOPK tokens fold only their selected tokens (_sparse).
        self.index: Any = None
        # Kimi-K3.1's gathered fold (dsa_gather): long sparse rows fold their
        # listed sublane rows as virtual pages, planned after the select
        # (plan_gather), which also issues the first DMAs then.
        self.gather = gather
        if gather and (sequence_rows not in (1, 4) or cache.dtype != jnp.float8_e4m3fn
                       or (sequence_rows > 1 and not cache_verify_rows)):
            raise ValueError("the gathered fold takes plain FP8 rows or cached FP8 four-row verify sequences")
        # Resolved lists (dsa_gather.resolved): each word names its pool row.
        self.resolved = False
        if gather:
            from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_gather

            self.resolved = dsa_gather.resolved(batch, sequence_rows)
            if self.resolved and cache.pool_ref[0].shape[0] > 1 << (dsa_gather.ROW_BITS - 7):
                raise ValueError(f"resolved gather lists name at most {1 << (dsa_gather.ROW_BITS - 7)} pool blocks")
        self.heads = heads
        self.slots, self.groups = packet_layout(batch, heads)
        self.group = cache.group
        self.tile = workspace.queries.shape[1]  # score-tile rows (head_rows)
        if self.group * self.slots > self.tile:
            raise ValueError(f"{self.group} ranks x {self.slots} head slots exceed {self.tile} rows")
        self.buffers = workspace.pages.shape[0]
        self.page_tokens = cache.page_tokens
        self.fp8 = cache.dtype == jnp.float8_e4m3fn
        self.packing = 4 // jnp.dtype(cache.dtype).itemsize
        self.page_rows = self.page_tokens // self.packing
        self.native = workspace.pages.ndim == 3  # native_pages
        self.span = workspace.pages.shape[1] // (self.page_tokens if self.native else self.page_rows)
        self.folds = staged_folds(batch, heads, sequence_rows, cache.dtype)
        self.fold_tokens = self.span * self.page_tokens // self.folds
        # A cached verify step folds each page on its own (two_page_verify), as a step of one page would.
        self.page_folds = cache_verify_rows and two_page_verify(batch, heads, sequence_rows, cache.dtype, gather)
        if self.page_folds and self.span != 2:
            raise ValueError(f"a two-page verify stages two pages a step, not {self.span}")
        self.skip = set(skip)
        rank = jax.lax.axis_index("tp")
        self.member = rank % self.group
        self.base = rank - self.member
        self.owner = self.member if cache.owner is None else cache.owner
        # Local pages per row: global pages below ceil(limit / page_tokens)
        # congruent to ``owner``, ``span`` per step; the rows' steps form one
        # flat sequence. Shared (whole sequences per row group): a sequence's
        # first row owns its steps and each step folds into all its rows.
        self.shared = sequence_rows > 1 and all(
            first % sequence_rows == 0 and end % sequence_rows == 0 for first, end in self.row_groups())
        if cache_verify_rows and not (self.shared and self.fp8):
            raise ValueError("cached verify rows need shared FP8 sequences")
        self.counts, starts = [], [0]
        for b in range(batch):
            limit = self._limit(b) + (sequence_rows - 1 if cache_verify_rows else 0)
            needed = (limit + self.page_tokens - 1) // self.page_tokens
            count = jnp.maximum(needed - self.owner + self.group - 1, 0) // self.group
            if live_ref is not None:
                count = jnp.where(live_ref[b] != 0, count, 0)
            self.counts.append(count if not self.shared or b % sequence_rows == 0 else 0)
            starts.append(starts[-1] + (self.counts[-1] + self.span - 1) // self.span)
        self.starts, self.total = starts, starts[-1]
        self.locate_after = locate_after(batch, heads, sequence_rows) and self.shared
        self.unsigned_steps = self._dp2_shape() in _config().dcp_unsigned_step_shapes
        self._write_lookup()

    def _write_lookup(self):
        """``lookup_bounds`` and ``lookup_counts`` of ``starts`` and ``counts``; at :attr:`locate_after` calls
        then each sequence row's next one with steps (the last sequence's row past the last), for
        :meth:`_locate_after`."""
        if not _lookup_rows(self.batch, self.heads):
            return
        for b in range(self.batch):
            self.ws.lookup_bounds[b] = self.starts[b]
            self.ws.lookup_counts[b] = self.counts[b]
        if self.locate_after:
            S = self.sequence_rows
            following = jnp.int32(self.batch - S)
            for q in reversed(range(0, self.batch, S)):
                self.ws.lookup_bounds[self.batch + q] = following
                following = jnp.where(self.starts[q + 1] > self.starts[q], q, following)

    def _limit(self, row):
        """Pool tokens ``row`` may see: those below its position, or below
        its sequence's first position (``sequence_rows > 1``); ``row`` may be
        traced."""
        if self.sequence_rows == 1:
            return self.position_ref[row]
        return self.position_ref[row // self.sequence_rows * self.sequence_rows]

    def _sparse(self, row):
        """Whether ``row`` (traced) folds only its selected tokens: Kimi-K3.1's
        rows of more than ``INDEX_TOPK`` tokens (a traced bool; False for
        Kimi-K3)."""
        return self.index is not None and self.position_ref[row] + 1 > INDEX_TOPK

    def _locate(self, step):
        if _lookup_rows(self.batch, self.heads):
            row = jnp.int32(0)
            for bit in range((self.batch - 1).bit_length() - 1, -1, -1):
                candidate = jnp.minimum(row + (1 << bit), self.batch - 1)
                row = jnp.where(step >= self.ws.lookup_bounds[candidate], candidate, row)
            return row, step - self.ws.lookup_bounds[row], self.ws.lookup_counts[row]
        row, first, count = 0, 0, self.counts[0]
        for b in range(1, self.batch):
            later = step >= self.starts[b]
            row = jnp.where(later, b, row)
            first = jnp.where(later, self.starts[b], first)
            count = jnp.where(later, self.counts[b], count)
        return row, step - first, count

    def _slot(self, step):
        """Step ``step``'s page buffer, ``step % buffers`` (:attr:`unsigned_steps`: of a never negative step, an
        unsigned remainder)."""
        if not self.unsigned_steps:
            return step % self.buffers
        return jax.lax.rem(jnp.asarray(step).astype(jnp.uint32), jnp.uint32(self.buffers)).astype(jnp.int32)

    def _div(self, x, d: int):
        """``x // d`` (:attr:`unsigned_steps`: :func:`div_mod`'s, a shift for a power of two ``d``)."""
        return div_mod(x, d)[0] if self.unsigned_steps else x // d

    def _locate_after(self, step, row):
        """``_locate(step)`` (:attr:`locate_after`) for a step from the first of shared sequence row ``row``'s
        steps to ``buffers - 2`` past its last: ``row``'s own, else that of one of the next ``buffers - 1``
        sequences with steps, each holding at least one (their rows from ``lookup_bounds`` past the rows', their
        ends the bounds of their second rows)."""
        bounds, candidates = self.ws.lookup_bounds, [row]
        for _ in range(self.buffers - 1):
            candidates.append(bounds[self.batch + candidates[-1]])
        found = candidates[-1]
        for candidate in reversed(candidates[:-1]):
            found = jnp.where(step < bounds[candidate + 1], candidate, found)
        return found, step - bounds[found], self.ws.lookup_counts[found]

    def _rows_split(self) -> bool:
        """One sequence of eight with column packets (attention DP2: ``KernelConfig.dcp_verify_rows_split_shapes``):
        rows 0-3 attend every step and their partials leave while rows 4-7 attend the steps again; the page ring then
        numbers the second pass's steps from ``total``."""
        return self.combine_columns and (one_sequence_of_eight(self.batch, self.sequence_rows)
                                         or (self._dp2_shape() in _config().dcp_verify_rows_split_shapes
                                             and self.cache_verify_rows
                                             and not chunked(self.batch, self.force_chunked)))

    def _merge_row_halves(self) -> bool:
        """Rows split (``KernelConfig.dcp_rows_split_merge_halves_shapes``) or halves of a sequence each
        (``KernelConfig.dcp_halves_merge_halves_shapes``): each half's column block leaves with its own log-sum-exp
        row (packet row ``LSE_PAIR_ROWS h`` of the log-sum-exp tile) on semaphores ``h``, and rows 0-3 merge while
        rows 4-7's partials cross."""
        shape = self._dp2_shape()
        if self._rows_split():
            return shape in _config().dcp_rows_split_merge_halves_shapes
        return (self._halves() > 1 and self.cache_verify_rows and self.batch == 8
                and shape in _config().dcp_halves_merge_halves_shapes)

    def _start_step(self, step, located=None, ring_part=None):
        """The step's ``span`` page DMAs; pages past the row's last re-read its
        last page (masked by position). ``located``: the step's ``_locate``, computed earlier. ``ring_part``: a
        listed step's buffer part (:meth:`_attend_short_ring`)."""
        if located is not None:
            row, local_step, count = located
            slot = self._slot(step)
        elif self._rows_split():
            slot = step % self.buffers
            row, local_step, count = self._locate(jnp.where(step >= self.total, step - self.total, step))
        else:
            row, local_step, count = self._locate(step)
            slot = self._slot(step)
        if self.gather:
            listed = self._listed(row)
            pl.when(listed)(lambda: self._start_gather_step(row, local_step, count, slot, ring_part))
            pl.when(jnp.logical_not(listed))(lambda: self._start_page_step(row, local_step, count, slot))
            return
        self._start_page_step(row, local_step, count, slot)

    def _start_page_step(self, row, local_step, count, slot):
        if self.native:
            self.cache.start_native_copies(
                row, [jnp.minimum(local_step * self.span + index, count - 1) for index in range(self.span)],
                self.owner,
                [self.ws.pages.at[slot, pl.ds(index * self.page_tokens, self.page_tokens)]
                 for index in range(self.span)],
                self.ws.page_semaphores.at[slot])
            return
        for index in range(self.span):
            local = jnp.minimum(local_step * self.span + index, count - 1)
            self.cache.start_page_copy(
                row, local, self.owner,
                self.ws.pages.at[slot, pl.ds(index * self.page_rows, self.page_rows)],
                self.ws.page_semaphores.at[slot])

    def _wait_step(self, step, located=None, ring_part=None, listed=None):
        """``located``: the step's row and its local step, when the caller knows them. ``ring_part``: the buffer
        part a short ring step was issued to (:meth:`_attend_short_ring`)."""
        slot = self._slot(step)
        semaphore = self.ws.page_semaphores.at[slot if ring_part is None else slot + self.buffers * ring_part]

        def whole():
            tpu.make_async_copy(self.ws.pages.at[slot], self.ws.pages.at[slot], semaphore).wait()

        if not self.gather:
            whole()
            return
        row, local_step = located if located is not None else self._locate(step)[:2]

        def rows():  # a gathered step's listed sublane rows (_start_gather_step)
            from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_gather

            count = self._issued_rows(row, local_step)
            if self.native and self._dp2_shape() in _config().dsa_gather_wait_bytes_shapes:
                # One wait per bit of the count on a pool slice of those rows' bytes (a wait reads only the
                # byte count): the native buffer's own slices of several rows do not count the retiled rows'.
                pool, size = self.cache.pool_ref[0], self.span * dsa_gather.PAGE_ROWS
                while size:
                    part = (pool.at[0, pl.ds(0, size)] if size <= dsa_gather.PAGE_ROWS
                            else pool.at[pl.ds(0, size // dsa_gather.PAGE_ROWS)])
                    pl.when((count & size) != 0)(tpu.make_async_copy(part, part, semaphore).wait)
                    size //= 2
                return
            if self.native:  # one wait per row
                one = self.ws.pages.at[slot, pl.ds(0, self.packing)]
                copy = tpu.make_async_copy(one, one, semaphore)
                pl.loop(0, count)(lambda _: copy.wait())
                return
            size = self.span * dsa_gather.PAGE_ROWS
            while size:  # one wait per bit of their count
                part = self.ws.pages.at[slot, pl.ds(0, size)]
                pl.when((count & size) != 0)(
                    tpu.make_async_copy(part, part, semaphore).wait)
                size //= 2

        self._by_listed(self._listed(row) if listed is None else listed, rows, whole)

    def _by_listed(self, listed, gathered, paged):
        """``gathered()`` if ``listed`` (traced, or static when the caller knows it), else ``paged()``."""
        if listed is True:
            gathered()
        elif listed is False:
            paged()
        else:
            pl.when(listed)(gathered)
            pl.when(jnp.logical_not(listed))(paged)

    def _step_rows(self, row, local_step):
        """A gathered step's listed sublane rows (its DMAs)."""
        from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_gather

        rows = self._lists().smem_counts[self.index._slot(row), 0]
        step_rows = self.span * dsa_gather.PAGE_ROWS
        return jnp.clip(rows - local_step * step_rows, 0, step_rows)

    def _issue_unroll(self) -> int:
        """Listed rows a trip of a gathered step's DMA issue loop (``KernelConfig.dsa_gather_issue_unroll_shapes``)."""
        shape = self._dp2_shape()
        return next((u for r, s, u in _config().dsa_gather_issue_unroll_shapes if (r, s) == shape), 1)

    def _padded_issue(self) -> bool:
        """Whether a gathered step's last DMA trip issues whole (``KernelConfig.dsa_gather_padded_issue_shapes``):
        its words past the list's end are zero (lists built by pages), so they copy pool row 0 into slot rows past
        the listed ones, which the step waits for and then zeroes (_clean_gather_step)."""
        from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_gather

        if self._dp2_shape() not in _config().dsa_gather_padded_issue_shapes:
            return False
        if self._dp2_shape() in _config().dsa_gather_guarded_tail_shapes:
            raise ValueError("a gathered issue's last trip is either padded or guarded, not both")
        unroll = self._issue_unroll()
        if not (self.resolved and dsa_gather.page_lists(self.batch, self.sequence_rows) and unroll > 1
                and dsa_gather.capacity(self.sequence_rows) % unroll == 0):
            raise ValueError("a padded gather issue takes resolved lists built by pages, issued several rows a "
                             "trip, a whole number of trips a list")
        return True

    def _issued_rows(self, row, local_step):
        """A gathered step's row DMAs: its listed rows, up to a whole last trip (_padded_issue)."""
        rows = self._step_rows(row, local_step)
        if not self._padded_issue():
            return rows
        unroll = self._issue_unroll()
        return self._div(rows + unroll - 1, unroll) * unroll

    def _attend_step(self, step, base=0, located=None, listed=None):
        """One step of the local attention: wait for its pages, prefetch
        ahead, and fold the pages' scores into its row's running softmax
        (held at row - ``base``: the chunk's first row). ``located``: the step's ``_locate``, when the caller
        knows it; ``listed``: whether its row folds its list, when the caller knows it (static)."""
        if located is None:
            located = self._locate(step)  # once: the wait, the clean and the fold take it
        ahead = step + self.buffers - 1
        # Verify: the prefetched step's row search (a chain of SMEM reads) ahead of the wait, which can hide it.
        # Plain decode keeps it in the prefetch branch (hoisted, plain B128 measured +0.3%).
        hoist = self.sequence_rows > 1 and not self._rows_split()
        if not hoist:
            ahead_located = None
        elif self.locate_after:
            ahead_located = self._locate_after(jnp.minimum(ahead, self.total - 1), located[0])
        else:
            ahead_located = self._locate(jnp.minimum(ahead, self.total - 1))

        def prefetch():
            # Into step - 1's slot, whose fold is done.
            pl.when(ahead < self.total)(lambda: self._start_step(ahead, ahead_located))

        # Verify: the refill's branches (listed form, layer pool, DMA trips) run while the step's own pages land,
        # not between their wait and the fold.
        if hoist:
            prefetch()
        self._wait_step(step, located[:2], listed=listed)
        if not hoist:
            prefetch()

        if "pagecompute" in self.skip:
            return
        row, visible, load = self._step_pages(step, located, listed)
        if self.cache_verify_rows:
            self._attend_cached_verify(step, row, load, base, located, listed)
        elif self.shared and self.fp8 and self.group_fold and self.sequence_rows in (4, 8):
            active = self.sequence_rows - (1 if self.lse_in_padding else 0)
            first_rows = min(4, active)
            first = self._group_scores(load, visible, row - base, first_rows)
            if active > 4:
                second = self._group_scores(load, visible, row - base + 4, active - 4)
                self._group_fold(first, load, row - base, first_rows)
                self._group_fold(second, load, row - base + 4, active - 4)
            else:
                self._group_fold(first, load, row - base, first_rows)
        elif self.shared and self.fp8 and _grouped_spec(self.batch, self.group, self.heads, self.sequence_rows):
            # Four independent queries fill the matrix row dimension together.
            # Preserve each query's softmax reduction and FP8 conversion; only
            # QK/PV dispatch is grouped. One/two groups cover four/eight rows.
            def fold_group(g, score):
                upcoming = self._group_scores(load, visible, row - base + (g + 1) * 4, 4)
                self._group_fold(score, load, row - base + g * 4, 4)
                return upcoming
            final = jax.lax.fori_loop(0, self.sequence_rows // 4 - 1, fold_group,
                                     self._group_scores(load, visible, row - base, 4))
            self._group_fold(final, load, row - base + self.sequence_rows - 4, 4)
        elif self.shared and (self.fp8 or self.batch in (16, 32)):
            # Each query has independent softmax state. Issue the next QK
            # before folding the current scores so its MXU work can overlap
            # softmax/PV. Keep this page buffer live until the final query's
            # PV completes; the caller refills it only in a later page step.
            # Peeling the last fold avoids an unused extra QK per page tile.
            def fold_row(r, score):
                upcoming = self._scores(load, visible, row - base + r + 1)
                self._fold_scores(score, load, row - base + r)
                return upcoming

            # ``lse_in_padding``: the sequence's last row is padding; skip it.
            active = self.sequence_rows - (1 if self.lse_in_padding else 0)
            final = jax.lax.fori_loop(0, active - 1, fold_row, self._scores(load, visible, row - base))
            self._fold_scores(final, load, row - base + active - 1)
        elif self.shared:
            # BF16 verifier: fold rows one at a time (no QK lookahead).
            @pl.loop(0, self.sequence_rows - (1 if self.lse_in_padding else 0))
            def fold_row(r):
                self._fold_pages(load, visible, row - base + r)
        else:
            self._fold_pages(load, visible, row - base)

    def _cache_verify_row(self, slot, local_step, row):
        position = self.position_ref[row]
        page = position // self.page_tokens
        local_page = page // self.group - local_step * self.span

        @pl.when((page % self.group == self.owner) & (local_page >= 0) & (local_page < self.span))
        def write():
            if chunked(self.batch, self.force_chunked):
                chunk = chunk_layout(self.batch, self.heads, chunk_rows=self.chunk_rows)[0]
                latent = self.ws.new_rows[row // chunk, self._new_slot(row % chunk)]
            else:
                latent = self.ws.new_rows[self.slots * row]
            offset = local_page * self.page_tokens + position % self.page_tokens
            tile_tokens = 8 * self.packing
            first = pl.multiple_of(offset // tile_tokens * 8, 8)
            words = (self.ws.pages.bitcast(jnp.uint32).at[slot] if self.native
                     else self.ws.pages.bitcast(jnp.uint32).at[slot].reshape(self.span * self.page_rows, LANES))
            block = pltpu.bitcast(words[pl.ds(first, 8)], self.cache.dtype)
            token = jax.lax.broadcasted_iota(jnp.int32, block.shape, 0)
            block = jnp.where(token == offset % tile_tokens, latent[None, :].astype(self.cache.dtype), block)
            words[pl.ds(first, 8)] = pltpu.bitcast(block, jnp.uint32)

    def _cache_rows_it_holds(self, step, row, local_step):
        """A sequence's earlier rows' new tokens into page step ``step``, read only when it holds
        one of their pages: they lie on its first and last new rows' pages."""
        def holds(r):
            page = self.position_ref[row + r] // self.page_tokens
            local_page = page // self.group - local_step * self.span
            return (page % self.group == self.owner) & (local_page >= 0) & (local_page < self.span)

        @pl.when(holds(0) | holds(self.sequence_rows - 2))
        def cache_rows():
            @pl.loop(0, self.sequence_rows - 1)
            def cache(r):
                self._cache_verify_row(step % self.buffers, local_step, row + r)

    def _attend_cached_verify(self, step, row, load, base, located, listed=None):
        # Earlier verify tokens use the cache's FP8 QK/PV, like sequential decode.
        _, local_step, count = located
        if self.gather and listed is None:
            listed = self._listed(row)

        def cache_dense():
            @pl.loop(0, self.sequence_rows - 1)
            def cache(r):
                self._cache_verify_row(self._slot(step), local_step, row + r)

        if self.gather:
            self._by_listed(listed, lambda: self._cache_gathered_rows(self._slot(step), local_step, row),
                            cache_dense)
        elif self.index is not None and verify_shape(self.batch, self.sequence_rows) in ((2, 4), (8, 4), (16, 4)):
            self._cache_rows_it_holds(step, row, local_step)
        else:
            cache_dense()
        if self._masked_operands():
            load = self._masked_verify_pages(self._slot(step), row, local_step, listed)

        offset = jax.lax.broadcasted_iota(jnp.int32, (1, self.span * self.page_tokens), 1)
        page = (local_step * self.span + offset // self.page_tokens) * self.group + self.owner
        token = page * self.page_tokens + offset % self.page_tokens

        def chosen(q):  # verify row q's visible tokens: its list's tokens on a gathered step
            return self._verify_visible(row, local_step, count, [q], listed)

        if _grouped_spec(self.batch, self.group, self.heads, self.sequence_rows) or (
                self.index is not None and _grouped_indexed_verify(self.batch, self.group, self.heads, self.sequence_rows)):
            scores_first = self.index is not None and (
                verify_shape(self.batch, self.sequence_rows) in ((2, 4), (2, 8))
                or self._dp2_shape() in _config().dcp_verify_scores_first_shapes)
            group_rows = 4
            if scores_first and self.sequence_rows == 4:
                group_rows = 2
            def grouped(pages):
                """The groups' QK and fold over the step's first ``pages`` pages (fewer than ``span``: a gathered
                step's listed ones, every later token unlisted and so of probability 0)."""
                width = self.span * self.page_tokens
                part = load if pages == self.span else (
                    lambda lanes: load(lanes, pl.ds(0, pages * self.page_tokens)))
                scores = {}
                # Groups of a sequence whose list lanes are taken at once (_sequence_list_lanes): all its rows' once.
                split_lanes = (group_rows < self.sequence_rows and self.index is not None
                               and self._lane_spread_lists())
                if split_lanes and pages < self.span:
                    sequence_tail = self._sequence_list_lanes(row, local_step, count, pages)
                elif split_lanes:
                    sequence_visible = self._verify_visible(row, local_step, count, range(self.sequence_rows), listed)
                for first in range(0, self.sequence_rows, group_rows):
                    if self.index is None:
                        query = jax.lax.broadcasted_iota(jnp.int32, (4 * self.tile, 1), 0) // self.tile
                        visible = token < self.position_ref[row] + first + query
                    elif pages < self.span:
                        if split_lanes:
                            tail = sequence_tail
                        else:
                            tail = (self._sequence_list_lanes(row, local_step, count, pages)
                                    if self._lane_spread_lists() else None)
                        visible = jnp.concatenate([jnp.broadcast_to(
                            (tail[first + q:first + q + 1] if tail is not None else
                             self._gather_visible(row + first + q, local_step, 0, pages, count)) != 0,
                            (self.tile, pages * self.page_tokens)) for q in range(group_rows)], axis=0)
                    else:  # Kimi-K3.1: each verify row its own selection
                        rows_visible = (sequence_visible[first:first + group_rows] if split_lanes else
                                        self._verify_visible(row, local_step, count, range(first, first + group_rows),
                                                             listed))
                        visible = jnp.concatenate([jnp.broadcast_to(rows_visible[q:q + 1], (self.tile, token.shape[1]))
                                                   for q in range(group_rows)], axis=0)
                    score = self._group_scores(part, visible, row - base + first, group_rows)
                    if scores_first:
                        scores[first] = score
                    else:
                        self._group_fold(score, part, row - base + first, group_rows, width)
                # Every group's QK before any fold, so the later QK's matrix work overlaps the earlier group's softmax and PV.
                for first, score in scores.items():
                    self._group_fold(score, part, row - base + first, group_rows, width)

            if self.page_folds:
                self._fold_verify_pages(load, row, local_step, count, base, group_rows, listed)
            elif self.gather:
                # A gathered step of fewer listed pages than the span folds only those (_group_fold keeps the
                # whole step's softmax sum).
                pages = count - local_step * self.span
                if listed is False:
                    grouped(self.span)
                else:
                    pl.when(jnp.logical_not(listed) | (pages >= self.span))(lambda: grouped(self.span))
                    for tail_pages in range(1, self.span):
                        pl.when(listed & (pages == tail_pages))(lambda tail_pages=tail_pages: grouped(tail_pages))
            else:
                grouped(self.span)
        else:
            @pl.loop(0, self.sequence_rows)
            def query(r):
                visible = chosen(r) if self.index is not None else token < self.position_ref[row + r]
                self._fold_pages(load, visible, row - base + r)

    def _fold_verify_pages(self, load, row, local_step, count, base, group_rows, listed=None):
        """A two-page verify step (:attr:`page_folds`): each page's grouped QK and fold on its own, at its own width,
        as a one-page step folds it; a page past the row's last (a step's repeated last page) folds nothing.
        ``listed``: as :meth:`_verify_visible` takes it (at ROLLED_PAGE_FOLD_SHAPES)."""
        if self.index is None:
            raise ValueError("a two-page verify folds Kimi-K3.1's selections")
        width = self.page_tokens
        if self._dp2_shape() in ROLLED_PAGE_FOLD_SHAPES:
            @pl.loop(0, jnp.minimum(count - local_step * self.span, self.span))
            def fold_page(page):
                tokens = pl.ds(pl.multiple_of(page * width, width), width)
                part = lambda lanes: load(lanes, tokens)  # noqa: E731
                page_visible = self._verify_visible(row, local_step, count, range(self.sequence_rows), listed,
                                                    first_page=page, pages=1)
                for first in range(0, self.sequence_rows, group_rows):
                    visible = jnp.concatenate([jnp.broadcast_to(page_visible[q:q + 1], (self.tile, width))
                                               for q in range(first, first + group_rows)], axis=0)
                    score = self._group_scores(part, visible, row - base + first, group_rows)
                    self._group_fold(score, part, row - base + first, group_rows)
            return
        rows_visible = self._verify_visible(row, local_step, count, range(self.sequence_rows))
        for page in range(self.span):
            def fold(page=page):
                tokens = pl.ds(page * width, width)
                part = lambda lanes: load(lanes, tokens)  # noqa: E731
                for first in range(0, self.sequence_rows, group_rows):
                    visible = jnp.concatenate([jnp.broadcast_to(rows_visible[q:q + 1, page * width:(page + 1) * width],
                                                                (self.tile, width))
                                               for q in range(first, first + group_rows)], axis=0)
                    score = self._group_scores(part, visible, row - base + first, group_rows)
                    self._group_fold(score, part, row - base + first, group_rows)

            if page == 0:
                fold()
            else:
                pl.when(local_step * self.span + page < count)(fold)

    def _verify_visible(self, row, local_step, count, rows, listed=None, *, first_page=0, pages=None):
        """Kimi-K3.1: ``[len(rows), pages * page_tokens]`` bool, the visible tokens of local step ``local_step``'s
        pages ``first_page ..`` (traced or static; default every page of the step) of verify rows ``row + q``, ``q`` in
        ``rows``: a gathered (listed) sequence's list tokens, else each row's selection below its position. One branch
        takes them all, so their list reads and token spreads overlap."""
        chosen_pages, pages = pages, self.span if pages is None else pages
        offset = jax.lax.broadcasted_iota(jnp.int32, (1, pages * self.page_tokens), 1)
        step_page = local_step * self.span if _static_zero(first_page) else local_step * self.span + first_page
        page = (step_page + offset // self.page_tokens) * self.group + self.owner
        token = page * self.page_tokens + offset % self.page_tokens

        def stacked(visible):
            return lambda: jnp.concatenate([visible(q) for q in rows], axis=0)

        dense = stacked(lambda q: ((token < self.position_ref[row + q])
                                   & self._chosen(row + q, local_step, first_page, chosen_pages)).astype(jnp.int32))
        if not self.gather or listed is False:
            return dense() != 0
        if self._lane_spread_lists():
            if tuple(rows) != tuple(range(self.sequence_rows)):
                raise ValueError("a sequence's list lanes take all its rows")
            gathered = lambda: self._sequence_list_lanes(row, local_step, count, pages, first_page)  # noqa: E731
        else:
            gathered = stacked(lambda q: self._gather_visible(row + q, local_step, first_page, pages, count))
        if listed is True:
            return gathered() != 0
        return jax.lax.cond(self._listed(row) if listed is None else listed, gathered, dense) != 0

    def _lane_spread_lists(self) -> bool:
        """Whether a cached verify's gathered step takes its rows' listed tokens at once
        (:meth:`_sequence_list_lanes`, ``KernelConfig.dsa_gather_verify_lane_spread_shapes``)."""
        return (self.gather and self.cache_verify_rows
                and self._dp2_shape() in _config().dsa_gather_verify_lane_spread_shapes)

    def _sequence_list_lanes(self, row, local_step, count, pages, first_page=0):
        """Int32 ``[sequence_rows, pages * page_tokens]`` 0/1: :meth:`_gather_visible` of each row of the verify
        sequence whose first row is ``row``, over the step's ``pages`` virtual pages ``first_page ..``: the rows' slots share
        an 8-slot list tile, read once a page, and every row's and page's token bits spread to lanes in one
        :func:`dsa_gather.token_lanes_rows`."""
        from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_gather

        rows, tile, words_a_page = self.sequence_rows, dsa_gather.SUBLANES, dsa_gather.PAGE_ROWS
        if (rows != tile // 2 or self.span not in (1, 2) or self.index.order is not None or not self.resolved
                or self.page_tokens != 4 * words_a_page):
            raise ValueError("a sequence's list lanes take resolved lists of unsorted rows, sequences of half a "
                             "tile's rows, one or two pages a step, and four tokens a list word")
        slot = self.index._slot(row)  # a multiple of rows: its sequence's slots fill one half of their tile
        slots = pl.ds(pl.multiple_of(slot // tile * tile, tile), tile)
        sub = jax.lax.broadcasted_iota(jnp.int32, (tile, words_a_page), 0)
        words = jnp.zeros((tile, words_a_page), jnp.int32)
        for k in range(pages):  # page k's rows into sublanes k rows ..
            page = local_step * self.span + k if _static_zero(first_page) else local_step * self.span + first_page + k
            held = self._lists().codes[slots, pl.ds(pl.multiple_of(jnp.minimum(page, count - 1) * words_a_page,
                                                                   words_a_page), words_a_page)]
            placed = jnp.where(slot % tile == k * rows, held, pltpu.roll(held, rows, 0))
            words = jnp.where((sub // rows == k) & (page < count), placed, words)
        lanes = dsa_gather.token_lanes_rows(jax.lax.shift_right_logical(words, dsa_gather.ROW_BITS))
        return jnp.concatenate([lanes[k * rows:(k + 1) * rows] for k in range(pages)], axis=1)

    def _chosen(self, row, local_step, first_page=0, pages=None):
        """Kimi-K3.1: ``[1, pages * page_tokens]`` bool, whether ``row`` (traced) folds
        each token of local step ``local_step``'s pages ``first_page ..`` (default every page of the step): its
        selection on a sparse row, every token otherwise. The select reads at most ``SELECT_CALL_TOKENS``
        a call (a staged 2048-token step reads two)."""
        step_tokens = (self.span if pages is None else pages) * self.page_tokens
        call = min(step_tokens, SELECT_CALL_TOKENS)
        if call == step_tokens:
            first = (local_step * self.span * self.page_tokens if _static_zero(first_page)
                     else (local_step * self.span + first_page) * self.page_tokens)
            if self.sequence_rows > 1 and verify_shape(self.batch, self.sequence_rows) in MASK_TILE_SHAPES:
                chosen = self.index.lanes(row, first, step_tokens, whole_tiles=True)
            else:
                chosen = self.index.lanes(row, first, step_tokens)
        else:
            if pages is not None:
                raise ValueError("a step's pages over several select calls are chosen whole")
            start = local_step * step_tokens
            chosen = jnp.concatenate(
                [self.index.lanes(row, start + first, call) for first in range(0, step_tokens, call)], axis=1)
        return (chosen != 0) | jnp.logical_not(self._sparse(row))

    def _step_pages(self, step, located=None, listed=None):
        """Step ``step``'s row, the mask of its visible tokens and a reader of
        its pages (their stale bytes zeroed first). ``located``: the step's ``_locate``, computed earlier."""
        row, local_step, count = self._locate(step) if located is None else located

        def dense():
            offset = jax.lax.broadcasted_iota(jnp.int32, (1, self.span * self.page_tokens), 1)  # tokens on lanes
            global_page = (local_step * self.span + offset // self.page_tokens) * self.group + self.owner
            token = global_page * self.page_tokens + offset % self.page_tokens
            visible = token < self._limit(row)
            if self.index is not None and not self.cache_verify_rows:  # cached verify rows mask their own
                visible = visible & self._chosen(row, local_step)
            return visible

        if self.gather and not self.cache_verify_rows:  # cached verify rows mask their own
            visible = jax.lax.cond(self._listed(row),
                                   lambda: self._gather_visible(row, local_step, 0, self.span, count),
                                   lambda: dense().astype(jnp.int32)) != 0
        else:
            visible = dense()
        slot = self._slot(step)
        self._clean_step(slot, row, local_step, count=count, listed=listed)
        return row, visible, self._pages(slot)

    # Kimi-K3.1's gathered fold (dsa_gather).

    def _dp2_shape(self):
        """This call's (requests, rows per sequence) under attention DP2, the key of the gathered fold's
        shape-gated forms (None at other layouts)."""
        dp = _config().attention_dp
        return (self.batch * dp // self.sequence_rows, self.sequence_rows) if dp == 2 else None

    def _lists(self):
        return self.index.s.gather

    def _listed(self, row):
        """Whether ``row`` (traced) folds its listed sublane rows (plan_gather)."""
        return self._lists().smem_counts[self.index._slot(row), 1] != 0

    def plan_gather(self):
        """After the select: each sparse row of at least
        ``dsa_gather_min_pages`` local pages whose list holds 1 ..
        ``CAPACITY`` sublane rows folds its list, ``ceil(rows / PAGE_ROWS)``
        virtual pages; the steps follow, and their first DMAs start."""
        if not self.gather:
            return
        from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_gather

        lists, index = self._lists(), self.index
        starts = [0]
        for b in range(self.batch):
            slot = index._slot(b)
            rows = lists.smem_counts[slot, 0]
            listed = (index.runs & self._sparse(b) & (self.counts[b] >= _config().dsa_gather_min_pages)
                      & (rows > 0) & (rows <= lists.codes.shape[1]))
            lists.smem_counts[slot, 1] = listed.astype(jnp.int32)
            self.counts[b] = jnp.where(listed, (rows + dsa_gather.PAGE_ROWS - 1) // dsa_gather.PAGE_ROWS,
                                       self.counts[b])
            starts.append(starts[-1] + (self.counts[b] + self.span - 1) // self.span)
        self.starts, self.total = starts, starts[-1]
        self._write_lookup()
        if not self.index.defer_lists:  # else the chunk loop starts them once their lists are built
            self.start_first_steps()

    def start_first_steps(self):
        """The first ``buffers - 1`` steps' DMAs (plan_gather)."""
        pl.loop(0, jnp.minimum(self.buffers - 1, self.total))(self._start_step)  # rolled: one copy of the DMA code

    def _list_bits(self, row, page):
        """Int32 ``[1, PAGE_ROWS]``: the token masks of ``row``'s virtual page
        ``page`` (both traced)."""
        from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_gather

        slot = self.index._slot(row)
        tile = self._lists().codes[pl.ds(pl.multiple_of(slot // 8 * 8, 8), 8),
                                  pl.ds(pl.multiple_of(page * dsa_gather.PAGE_ROWS, dsa_gather.PAGE_ROWS),
                                        dsa_gather.PAGE_ROWS)]
        sub = jax.lax.broadcasted_iota(jnp.int32, tile.shape, 0)
        words = jnp.sum(jnp.where(sub == slot % 8, tile, 0), axis=0, keepdims=True)
        return jax.lax.shift_right_logical(words, dsa_gather.ROW_BITS if self.resolved else dsa_gather.CODE_BITS)

    def _pool_row(self, row, token):
        """Resolved lists: whether this rank holds token ``token`` of ``row``'s table, and the word naming its
        pool row (``block << 7 | sublane row``)."""
        page, offset = div_mod(token, self.page_tokens)
        local, member = div_mod(page, self.group)
        table = local * self.group + self.owner if self.cache.global_pages else local
        table_row = self.cache.table_row(row) if self.cache.table_row is not None else row
        block = self.cache.table_ref[table_row * self.cache.pages + jnp.minimum(table, self.cache.pages - 1)]
        return member == self.owner, jnp.left_shift(block, 7) | div_mod(offset, self.packing)[0]

    def _gather_page_bits(self, row, local_step, index, count):
        """Virtual page ``local_step * span + index``'s token masks, zero past
        the row's ``count`` virtual pages (a step's repeated last page)."""
        page = local_step * self.span + index
        bits = self._list_bits(row, jnp.minimum(page, count - 1))
        return jnp.where(page < count, bits, 0)

    def _row_count(self, row):
        if _lookup_rows(self.batch, self.heads):
            return self.ws.lookup_counts[row]
        count = self.counts[0]
        for b in range(1, self.batch):
            count = jnp.where(row == b, self.counts[b], count)
        return count

    def _gather_visible(self, row, local_step, first_page, pages, count):
        """``[1, pages * page_tokens]`` int32 0/1: the listed tokens of the
        step's virtual pages ``first_page ..``."""
        from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_gather

        lanes = [dsa_gather.token_lanes(self._gather_page_bits(row, local_step, first_page + k, count))
                 for k in range(pages)]
        return lanes[0] if pages == 1 else jnp.concatenate(lanes, axis=1)

    def _start_gather_step(self, row, local_step, count, slot, ring_part=None):
        """The step's listed sublane rows, one DMA each into the step's slot in
        list order (_wait_step waits for each; _clean_gather_step zeroes the
        slot's other rows). ``ring_part``: a short ring step's buffer part (:meth:`_attend_short_ring`)."""
        from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_gather

        lists = self._lists()
        list_slot = self.index._slot(row)
        rows = lists.smem_counts[list_slot, 0]
        table_row = self.cache.table_row(row) if self.cache.table_row is not None else row
        semaphore = self.ws.page_semaphores.at[slot if ring_part is None else slot + self.buffers * ring_part]
        part_rows = self.fold_tokens if self.native else self.fold_tokens // self.packing  # a part's buffer rows

        def in_part(start):  # buffer row ``start`` of the step's part
            return start if ring_part is None else start + pl.multiple_of(ring_part * part_rows, part_rows)
        page_rows = dsa_gather.PAGE_ROWS

        def block_of(local):
            table = local * self.group + self.owner if self.cache.global_pages else local
            return self.cache.table_ref[table_row * self.cache.pages + table]


        def copy(pool, block, sublane, size, at, offset=0, aligned=None):
            # ``aligned``: ``at`` is a multiple of it and the rows land ``offset`` rows past it.
            if self.native:
                start = (pl.multiple_of(at * self.packing, size * self.packing) if aligned is None
                         else pl.multiple_of(at * self.packing, aligned * self.packing) + offset * self.packing)
                destination = self.ws.pages.at[slot, pl.ds(in_part(start), size * self.packing)]
                source = pool.at[block, pl.ds(sublane, size)].reshape(size * self.packing, LANES)
            else:
                start = at if aligned is None else pl.multiple_of(at, aligned) + offset
                destination = self.ws.pages.at[slot, pl.ds(in_part(start), size)]
                source = pool.at[block, pl.ds(sublane, size)]
            tpu.make_async_copy(source, destination, semaphore).start()

        def copy_row(pool_rows, pool_row, at, offset=0, aligned=None):
            # Resolved lists: pool row ``pool_row`` of ``pool_rows`` ([blocks * PAGE_ROWS, packing, 640]).
            if self.native:
                start = (pl.multiple_of(at * self.packing, self.packing) if aligned is None
                         else pl.multiple_of(at * self.packing, aligned * self.packing) + offset * self.packing)
                destination = self.ws.pages.at[slot, pl.ds(in_part(start), self.packing)]
                source = pool_rows.at[pl.ds(pool_row, 1)].reshape(self.packing, LANES)
            else:
                start = at if aligned is None else pl.multiple_of(at, aligned) + offset
                destination = self.ws.pages.at[slot, pl.ds(in_part(start), 1)]
                source = pool_rows.at[pl.ds(pool_row, 1)]
            tpu.make_async_copy(source, destination, semaphore).start()

        unroll = self._issue_unroll()

        def issue(pool):
            # Every listed row of the step's pages, one DMA each: the only code under the layer's pool pick.
            first = local_step * self.span * page_rows
            end = jnp.minimum(rows, first + self.span * page_rows)

            if self.resolved:
                pool_rows = pool.reshape(pool.shape[0] * page_rows, *pool.shape[2:])

                def row_dma(entry, at, offset=0, aligned=None):
                    copy_row(pool_rows, lists.pool_row(list_slot, entry), at, offset, aligned)

                if unroll == 1:
                    pl.loop(first, end)(lambda entry: row_dma(entry, entry - first))
                    return
                rows_per = self.packing if self.native else 1  # buffer rows a listed row
                padded = self._padded_issue()
                groups = self._div(end - first + (unroll - 1 if padded else 0), unroll)

                def group(at, live=None):
                    # The group's words and slot rows as windows, one dynamic offset each: its rows sit at
                    # static offsets in them. ``live`` (traced): only its first ``live`` rows.
                    words, row_of = lists.row_words(list_slot, first + at, unroll)
                    window = self.ws.pages.at[slot, pl.ds(pl.multiple_of(in_part(at * rows_per), unroll * rows_per),
                                                          unroll * rows_per)]
                    for k in range(unroll):
                        def start(k=k):
                            source = pool_rows.at[pl.ds(row_of(words[k]), 1)]
                            if self.native:
                                source = source.reshape(self.packing, LANES)
                            tpu.make_async_copy(source, window.at[pl.ds(k * rows_per, rows_per)], semaphore).start()
                        if live is None:
                            start()
                        else:
                            pl.when(k < live)(start)

                pl.loop(0, groups)(lambda g: group(pl.multiple_of(unroll * g, unroll)))
                if padded:
                    pass
                elif self._dp2_shape() in _config().dsa_gather_guarded_tail_shapes:
                    # The rows past the last whole group as one more group, each row under its own guard: one
                    # straight block rather than a loop trip a row (the windows stay inside the list and the
                    # slot, which hold whole groups).
                    if lists.codes.shape[1] % unroll or self.span * page_rows % unroll:
                        raise ValueError(f"a guarded tail needs lists and steps of whole {unroll}-row groups")
                    at = pl.multiple_of(unroll * groups, unroll)
                    pl.when(first + at < end)(lambda: group(at, end - first - at))
                else:
                    pl.loop(first + unroll * groups, end)(lambda entry: row_dma(entry, entry - first))
                return
            else:
                def row_dma(entry, at, offset=0, aligned=None):
                    code = lists.smem_codes[list_slot, entry] & ((1 << dsa_gather.CODE_BITS) - 1)
                    copy(pool, block_of(code >> 7), code & (page_rows - 1), 1, at, offset, aligned)

            if unroll > 1:  # independent rows (no carried page), so their scalar work interleaves
                groups = (end - first) // unroll

                @pl.loop(0, groups)
                def unrolled(g):
                    at = pl.multiple_of(unroll * g, unroll)
                    entry = pl.multiple_of(first + at, unroll)
                    for k in range(unroll):
                        row_dma(entry + k, at, k, unroll)

                pl.loop(first + unroll * groups, end)(lambda entry: row_dma(entry, entry - first))
                return

            def one(entry):
                code = lists.smem_codes[list_slot, entry] & ((1 << dsa_gather.CODE_BITS) - 1)
                copy(pool, block_of(code >> 7), code & (page_rows - 1), 1, entry - first)

            issue_in_trips(first, end, one)

        pools = self.cache.pool_ref

        def pick(first, end):
            if end - first == 1:
                issue(pools[first])
                return
            middle = (first + end) // 2
            pl.when(self.cache.layer < middle)(lambda: pick(first, middle))
            pl.when(self.cache.layer >= middle)(lambda: pick(middle, end))

        pick(0, len(pools))

    def _clean_gather_step(self, words, row, local_step, count, tokens=None, end=None):
        """A gathered step's lanes 576:640 zeroed, its rows past the listed
        ones zeroed, and the stale tokens of the listed sublane row holding
        the row's position (the only listed row with tokens at or past it: its
        last entry). Every other gathered token is a written latent, so the
        unlisted ones fold with probability 0. ``tokens`` (static) and ``end``
        (traced, at most ``tokens``): a partial step's folded tokens, the only
        ones cleaned."""
        from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_gather

        page_rows = dsa_gather.PAGE_ROWS
        rows = self.span * page_rows
        cleaned = rows if end is None else tokens // self.packing
        pad_shape = (cleaned, LANES - LATENT)
        pad_lane = jax.lax.broadcasted_iota(jnp.int32, pad_shape, 1)
        tpu.store(words.at[:, pl.ds(LATENT, LANES - LATENT)] if end is None
                  else words.at[pl.ds(0, cleaned), pl.ds(LATENT, LANES - LATENT)],
                  jnp.zeros(pad_shape, jnp.uint32), mask=pad_lane >= 64)
        listed = self._step_rows(row, local_step)
        tiles = rows // 8 if end is None else end // self.packing // 8

        @pl.when(self._div(listed, 8) < tiles)
        def boundary():  # the tile holding the first unlisted row: zero from it
            tile = pl.ds(pl.multiple_of(self._div(listed, 8) * 8, 8), 8)
            sub = self._div(listed, 8) * 8 + jax.lax.broadcasted_iota(jnp.int32, (8, LANES), 0)
            words[tile, :] = jnp.where(sub < listed, words[tile, :], jnp.zeros((), jnp.uint32))

        @pl.loop(self._div(listed, 8) + 1, tiles)
        def unlisted(t):  # rows no DMA wrote this step: zero
            words[pl.ds(pl.multiple_of(t * 8, 8), 8), :] = jnp.zeros((8, LANES), jnp.uint32)

        for stale, at, keep in self._stale_rows(row, local_step):
            @pl.when(stale)
            def fix(at=at, keep=keep):
                tile = pl.ds(pl.multiple_of(at // 8 * 8, 8), 8)
                block = words[tile, :]
                sub = jax.lax.broadcasted_iota(jnp.int32, block.shape, 0)
                words[tile, :] = jnp.where(sub == at % 8, block & keep(), block)

    def _stale_rows(self, row, local_step, *, gathered=None, written=()):
        """A gathered step's slot rows that may hold stale tokens (at or past the row's limit), each as (whether
        it does, its slot row, ``keep()``: the uint32 mask of its word's bytes below the limit). ``gathered``
        (traced): whether the row folds its list (none stale otherwise). ``written``: ``(held, pool row,
        token)`` of tokens written into the slot after the clean (:meth:`_cache_gathered_rows`), whose bytes
        ``keep()`` also takes on their rows."""
        from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_gather

        if written and not self.resolved:
            raise ValueError("written tokens are matched by their resolved pool rows")
        page_rows = dsa_gather.PAGE_ROWS
        rows = self.span * page_rows
        lists = self._lists()
        slot = self.index._slot(row)
        last = lists.smem_counts[slot, 0] - 1
        if gathered is not None:
            last = jnp.where(gathered, last, -1)  # a row past its list's capacity reads no word
        limit = self._limit(row)
        first = local_step * rows
        ends, held = [], []
        if self.resolved:  # the listed rows holding a token at or past the limit: those of tokens limit ..
            ends = [limit] if self.sequence_rows == 1 else [limit, limit + self.sequence_rows - 2]
            held = [self._pool_row(row, token) for token in ends]
        # Codes ascend: only the last two listed rows can hold tokens at or past the limit (a verify
        # sequence's earlier tokens span at most two sublane rows; _cache_gathered_rows writes them after).
        found = []
        for back in (1, 0):
            entry = last - back
            if self.resolved:
                code = lists.pool_row(slot, jnp.maximum(entry, 0))
                start = limit - self.packing  # an unmatched row ends below the limit: not stale
                for token, (owned, pool_row) in zip(ends, held):
                    start = jnp.where(owned & (code == pool_row), token - token % self.packing, start)
            else:
                code = lists.smem_codes[slot, jnp.maximum(entry, 0)] & ((1 << dsa_gather.CODE_BITS) - 1)
                start = (((code >> 7) * self.group + self.owner) * self.page_tokens
                         + (code & (page_rows - 1)) * self.packing)
            at = entry - first

            def keep(start=start, code=code):
                bytes_below = jax.lax.bitcast_convert_type(
                    jnp.left_shift(jnp.int32(1), 8 * jnp.maximum(limit - start, 0)) - 1, jnp.uint32)
                for owned, pool_row, token in written:
                    byte = jnp.left_shift(jnp.uint32(0xFF), (8 * (token % self.packing)).astype(jnp.uint32))
                    bytes_below = bytes_below | jnp.where(owned & (code == pool_row), byte, jnp.uint32(0))
                return bytes_below

            found.append(((entry >= 0) & (start + self.packing > limit) & (at >= 0) & (at < rows), at, keep))
        return found

    def _cache_gathered_rows(self, slot, local_step, row):
        """A gathered verify step: the latents of the sequence's earlier verify
        rows (cached_verify_rows) at their listed slot rows, when listed."""
        from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_gather

        lists = self._lists()
        list_slot = self.index._slot(row)
        last = lists.smem_counts[list_slot, 0] - 1
        rows = self.span * dsa_gather.PAGE_ROWS
        words = self.ws.pages.bitcast(jnp.uint32).at[slot].reshape(rows, LANES)

        if self.resolved:
            listed_code = lists.pool_row
        else:
            listed_code = lambda s, e: lists.smem_codes[s, e] & ((1 << dsa_gather.CODE_BITS) - 1)  # noqa: E731
        # Only the list's last two entries can name an earlier row's token (_stale_rows): their codes are read once,
        # and every row's tests are straight-line code, so their SMEM reads overlap; one branch skips all the writes.
        entries = [(last - back, listed_code(list_slot, jnp.maximum(last - back, 0))) for back in (1, 0)]
        writes = []
        for r in range(self.sequence_rows - 1):
            position = self.position_ref[row + r]
            page = position // self.page_tokens
            if self.resolved:
                owned, code = self._pool_row(row, position)
            else:
                code = jnp.left_shift(page // self.group, 7) | (position % self.page_tokens // self.packing)
                owned = page % self.group == self.owner
            for entry, entry_code in entries:
                at = entry - local_step * rows
                writes.append((r, position, at,
                               owned & (entry >= 0) & (at >= 0) & (at < rows) & (entry_code == code)))

        def write(r, position, at):
            if chunked(self.batch, self.force_chunked):
                chunk = chunk_layout(self.batch, self.heads, chunk_rows=self.chunk_rows)[0]
                latent = self.ws.new_rows[(row + r) // chunk, self._new_slot((row + r) % chunk)]
            else:
                latent = self.ws.new_rows[self.slots * (row + r)]
            first = pl.multiple_of(at // 8 * 8, 8)
            block = pltpu.bitcast(words[pl.ds(first, 8)], self.cache.dtype)
            token = jax.lax.broadcasted_iota(jnp.int32, block.shape, 0)
            block = jnp.where(token == at % 8 * self.packing + position % self.packing,
                              latent[None, :].astype(self.cache.dtype), block)
            words[pl.ds(first, 8)] = pltpu.bitcast(block, jnp.uint32)

        any_write = writes[0][3]
        for *_, hit in writes[1:]:
            any_write = any_write | hit

        @pl.when(any_write)
        def cache():
            for r, position, at, hit in writes:
                pl.when(hit)(lambda r=r, position=position, at=at: write(r, position, at))

    def _pages(self, slot):
        """``load(lanes, tokens=None)``: buffer ``slot``'s pages in the cache
        dtype (``tokens``, a range of them: whole sublane rows of packed buffers)."""
        if self.native:
            def native(lanes, tokens=None):
                return self.ws.pages[slot, slice(None) if tokens is None else tokens, lanes]
            return native
        words = self.ws.pages.bitcast(jnp.uint32).at[slot].reshape(self.span * self.page_rows, LANES)

        def packed(lanes, tokens=None):
            if tokens is None:
                return pltpu.bitcast(words[:, lanes], self.cache.dtype)
            rows = pl.ds(tokens.start // self.packing, tokens.size // self.packing)
            return pltpu.bitcast(words[rows, lanes], self.cache.dtype)
        return packed

    def _row_tails(self):
        # FP8-operand plain decode at B32/B64 (and DP2's 16 and 32 local rows, and its 64 with gathered lists),
        # and staged steps: rows with a partial last step fold its 1 .. span - 1 pages with
        # static tail shapes.
        tail_rows = (self.heads == HEADS_PER_RANK and self.batch in (32, 64)
                     or self.group == 16 and self.heads == 6
                     and (self.batch in (16, 32) or self.batch == 64 and self.gather))
        return not (self.folds == 1 and (
            self.sequence_rows != 1 or not tail_rows or not self._fp8_operands
            or (self.span != 2 and not (_config().mla_decode_ktile == 2048 and self.span == 4))))

    def _attend_range(self, first, end, base, rows=None):
        """Steps ``first .. end - 1``: those of the chunk's rows ``base + lo .. base + hi`` (``rows`` = (lo, hi),
        default the whole chunk), whose form is chosen over every row of the chunk."""
        skipped = "attend" in self.skip or "pagecompute" in self.skip
        if skipped or not self._row_tails():
            if not skipped and self._short_tails():
                # Short tails without row tails (unstaged, e.g. plain B128): a chunk of short listed rows pipelines
                # as at B32, any other chunk as whole steps.
                chunk = chunk_layout(self.batch, self.heads, chunk_rows=self.chunk_rows)[0]
                short = self._short_chunk(base, chunk)
                pl.when(short)(lambda: self._attend_short_tails(first, end, base, 0 if rows is None else rows[0]))
                pl.when(jnp.logical_not(short))(lambda: self._attend_pipeline(first, end, base))
                return
            one_row = rows is None and self._sequence_chunks()
            return self._attend_pipeline(first, end, base, row=base if one_row else None)
        chunk = chunk_layout(self.batch, self.heads, chunk_rows=self.chunk_rows)[0]
        lo, hi = rows if rows is not None else (0, chunk)

        def split():
            @pl.loop(lo, hi)
            def row_loop(j):
                row = base + j
                begin = self.ws.lookup_bounds[row]
                count = self.ws.lookup_counts[row]
                full_end = begin + count // self.span
                if self._masked_operands() and self.folds == 1:
                    masked_rows(row, begin, count, full_end)
                    return
                self._attend_pipeline(begin, full_end, base, peel=True)
                if self.folds > 1:
                    pl.when(count % self.span != 0)(lambda: self._staged_tail(full_end, row, count, base))
                    return

                for tail_pages in range(1, self.span):
                    @pl.when(count % self.span == tail_pages)
                    def tail(tail_pages=tail_pages):
                        self._wait_step(full_end, (row, count // self.span))  # the row's last step: no row search

                        @pl.when(full_end + self.buffers - 1 < self.total)
                        def prefetch():
                            self._start_step(full_end + self.buffers - 1)

                        _, visible, load = self._step_pages(full_end)
                        score = self._scores(load, visible, row - base, tail_tokens=tail_pages * self.page_tokens)
                        self._fold_scores(score, load, row - base)

        def masked_rows(row, begin, count, full_end):
            # A listed row of one step (a partial or a whole one) folds it from operands masked as they load, in a
            # block of its own; other rows and tails fold as above.
            listed = self._listed(row)
            one = listed & (count <= self.span)
            self._attend_pipeline(begin, jnp.where(one, begin, full_end), base, peel=True)
            last = jnp.where(one, begin, full_end)  # the step folded below

            @pl.when(one | (count % self.span != 0))
            def last_step():
                self._wait_step(last, (row, jnp.where(one, 0, count // self.span)))  # no row search

                @pl.when(last + self.buffers - 1 < self.total)
                def prefetch():
                    self._start_step(last + self.buffers - 1)

                for pages in range(1, self.span + 1):
                    pl.when(one & (count == pages))(
                        lambda pages=pages: self._masked_tail(last, row, 0, count, pages, base))
                for tail_pages in range(1, self.span):
                    @pl.when(jnp.logical_not(one) & (count % self.span == tail_pages))
                    def tail(tail_pages=tail_pages):
                        _, visible, load = self._step_pages(full_end)
                        score = self._scores(load, visible, row - base, tail_tokens=tail_pages * self.page_tokens)
                        self._fold_scores(score, load, row - base)

        if self.folds > 1 or self.heads == 6 and self.batch in (16, 64):
            # Staged chunks and DP2's 16 and 64 local rows (gathered lists of one or
            # two pages) pipeline a chunk of short listed rows (_short_tails)
            # and run others row by row (one inlined page loop): a chunk's rows
            # rarely all end on a whole step.
            if self._short_tails():
                short = self._short_chunk(base, chunk)
                pl.when(short)(lambda: (self._attend_short_ring if self._short_ring() else self._attend_short_tails)(
                    first, end, base, lo))
                pl.when(jnp.logical_not(short))(split)
                return
            split()
            return
        # Branch once per chunk so QK/PV shapes in the page loop stay static.
        remainder = jnp.int32(0)
        for j in range(chunk):
            remainder = remainder | (self.ws.lookup_counts[base + j] % self.span)

        @pl.when(remainder == 0)
        def whole():
            self._attend_pipeline(first, end, base)

        pl.when(remainder != 0)(split)

    def _short_chunk(self, base, chunk):
        """Whether every row of the chunk at ``base`` folds a list of 1 .. ``span // folds`` virtual pages (traced)."""
        short = jnp.bool_(True)
        for j in range(chunk):
            count = self.ws.lookup_counts[base + j]
            short = short & self._listed(base + j) & (count >= 1) & (count <= self.span // self.folds)
        return short

    def _short_tails(self) -> bool:
        """Whether a chunk whose rows each fold a list of at most one part's virtual pages pipelines them
        (``KernelConfig.dcp_short_tail_shapes``, :meth:`_attend_short_tails`): plain rows with gathered lists,
        staged or (unstaged) from masked operands."""
        return (self._dp2_shape() in _config().dcp_short_tail_shapes and self.gather
                and (self.folds > 1 or self._masked_operands())
                and self.sequence_rows == 1 and _lookup_rows(self.batch, self.heads))

    def _masked_operands(self) -> bool:
        """Whether a listed row's gathered step skips :meth:`_clean_gather_step`
        (``KernelConfig.dsa_gather_masked_operand_shapes``): its QK and P V operands take the slot's bytes masked
        as they load (:meth:`_masked_latent`, :meth:`_masked_values`), vector work in the fold's straight-line
        code instead of stores and branches before it. Cached verify rows: :meth:`_masked_verify_pages`."""
        return (self.gather and (self.sequence_rows == 1 or self.cache_verify_rows)
                and self._dp2_shape() in _config().dsa_gather_masked_operand_shapes)

    def _slot_words(self, slot, rows, lanes, first=0):
        ref = (self.ws.pages.bitcast(jnp.uint32).at[slot] if self.native else
               self.ws.pages.bitcast(jnp.uint32).at[slot].reshape(self.span * self.page_rows, LANES))
        return ref[pl.ds(first, rows), lanes]

    def _masked_latent(self, slot, rows, first=0):
        """``load(lanes)`` of a gathered step's first ``rows`` sublane rows as the QK operand: lanes 576:640 zeroed,
        as :meth:`_clean_gather_step` zeroes them (vLLM's stale bytes there would reach every token's score). Its
        unlisted and stale tokens' scores are masked by the list's token bits, as after the clean."""
        def load(lanes):
            if (lanes.start, lanes.size) != (0, LANES):
                raise ValueError("the masked QK operand loads every lane")
            pad = self._slot_words(slot, rows, pl.ds(LATENT, LANES - LATENT), first)
            pad_lane = jax.lax.broadcasted_iota(jnp.int32, pad.shape, 1)
            words = jnp.concatenate([self._slot_words(slot, rows, pl.ds(0, LATENT), first),
                                     jnp.where(pad_lane < 64, pad, jnp.zeros((), jnp.uint32))], axis=1)
            return pltpu.bitcast(words, self.cache.dtype)
        return load

    def _masked_values(self, slot, rows, row, local_step, *, gathered=None, written=(), first=0, step_first=0):
        """``load()`` of a gathered step's first ``rows`` sublane rows as the P V operand, with the bytes
        :meth:`_clean_gather_step` zeroes zeroed (rows past the listed ones, the stale tokens of the row holding
        the limit): those tokens fold with probability 0, but their bytes need not be finite. ``gathered`` and
        ``written``: as :meth:`_stale_rows` takes them (a step not gathered keeps every row). ``step_first``: the
        step's row the loaded rows start at (a two-page step's page), from which its listed rows count."""
        listed = self._step_rows(row, local_step)
        if gathered is not None:
            listed = jnp.where(gathered, listed, step_first + rows)
        stale_rows = self._stale_rows(row, local_step, gathered=gathered, written=written)

        def load():
            sub = jax.lax.broadcasted_iota(jnp.int32, (rows, 128), 0)
            if not _static_zero(step_first):
                sub = sub + step_first
            keep = jnp.where(sub < listed, jnp.uint32(0xFFFFFFFF), jnp.zeros((), jnp.uint32))
            for stale, at, kept in stale_rows:
                keep = jnp.where(stale & (sub == at), kept(), keep)
            words = (self._slot_words(slot, rows, pl.ds(0, LATENT), first)
                     & jnp.concatenate([keep] * (LATENT // 128), axis=1))
            return pltpu.bitcast(words, self.cache.dtype)
        return load

    def _masked_verify_pages(self, slot, row, local_step, gathered):
        """:meth:`_pages`' ``load(lanes)`` of a cached verify step, the QK and P V operands masked as they load
        (:meth:`_masked_operands`): a listed row's step is not cleaned in place, so the latents of the sequence's
        earlier rows that :meth:`_cache_gathered_rows` wrote into it are kept beside its listed bytes."""
        positions = [self.position_ref[row + r] for r in range(self.sequence_rows - 1)]
        written = [(*self._pool_row(row, position), position) for position in positions]

        def load(lanes, tokens=None):
            rows = self.span * self.page_rows if tokens is None else tokens.size // self.packing
            # A rolled two-page step's page (ROLLED_PAGE_FOLD_SHAPES) starts at a traced multiple of page_tokens.
            traced = tokens is not None and not isinstance(tokens.start, int)
            first = (0 if tokens is None else pl.multiple_of(tokens.start // self.packing, self.page_rows) if traced
                     else tokens.start // self.packing)
            page = (tokens is not None and self.page_folds and (traced or tokens.start % self.page_tokens == 0)
                    and tokens.size == self.page_tokens)
            if (tokens is not None and (traced or tokens.start != 0) and not page
                    or lanes.start != 0 or lanes.size not in (LANES, LATENT)):
                raise ValueError("a masked verify step loads its first tokens' (or a two-page step's page's) QK (all "
                                 "lanes) or P V (latent lanes)")
            if lanes.size == LANES:
                return self._masked_latent(slot, rows, first)(lanes)
            return self._masked_values(slot, rows, row, local_step, gathered=gathered, written=written, first=first,
                                       step_first=first)()
        return load

    def _masked_tail(self, step, row, local_step, count, pages, base):
        """A listed row's step ``step`` (its local step ``local_step``, waited for) folded over its first ``pages``
        virtual pages as :meth:`_attend_range` folds a whole step or a row-by-row tail, from operands masked as they
        load (:meth:`_masked_operands`)."""
        slot, rows = step % self.buffers, pages * self.page_rows
        visible = self._gather_visible(row, local_step, 0, pages, count) != 0
        score = self._scores(self._masked_latent(slot, rows), visible, row - base)
        self._fold_part(score, self._masked_values(slot, rows, row, local_step), row - base,
                        self.span * self.page_tokens)

    def _attend_short_tails(self, first, end, base, lo=0):
        """A chunk's steps ``first .. end - 1``, one a row (rows ``base + lo ..``), each a listed row's 1 ..
        ``span // folds`` virtual pages: every row folds its first part as a whole one (a page past its list has
        probability 0, as :meth:`_staged_tail`'s one-page remainder sums it), and the next row's scores are issued
        before this row's fold, so its QK overlaps the softmax and P V, as :meth:`_attend_pipeline` does."""
        tokens = pl.ds(0, self.fold_tokens)
        folded = self.fold_tokens if self._dp2_shape() in _config().dsa_gather_folded_clean_shapes else None
        masked = self._masked_operands()
        rows = self.fold_tokens // self.packing  # the part's word rows

        def scores(step):
            row, slot = base + lo + step - first, step % self.buffers
            count = self.ws.lookup_counts[row]
            if not masked:
                words = (self.ws.pages.bitcast(jnp.uint32).at[slot] if self.native else
                         self.ws.pages.bitcast(jnp.uint32).at[slot].reshape(self.span * self.page_rows, LANES))
                self._clean_gather_step(words, row, 0, count, self.fold_tokens, folded)
            visible = self._gather_visible(row, 0, 0, self.fold_tokens // self.page_tokens, count) != 0
            load = self._pages(slot)
            latent = self._masked_latent(slot, rows) if masked else lambda lanes: load(lanes, tokens)
            return self._scores(latent, visible, row - base)

        def fold(step, score):
            slot = step % self.buffers
            load = self._pages(slot)
            values = (self._masked_values(slot, rows, base + lo + step - first, 0) if masked
                      else lambda: load(pl.ds(0, LATENT), tokens))
            self._fold_part(score, values, lo + step - first)

        self._wait_step(first)

        @pl.when(first + self.buffers - 1 < self.total)
        def prefetch_first():
            self._start_step(first + self.buffers - 1)

        def step_pair(step, score):
            self._wait_step(step + 1, (base + lo + step + 1 - first, 0))  # a step a row: no row lookup
            upcoming = scores(step + 1)
            # The prefetched step's row lookup (a chain of SMEM reads) before the fold, whose vector work hides it.
            ahead = step + self.buffers
            located = self._locate(ahead)
            fold(step, score)

            @pl.when(ahead < self.total)
            def prefetch():
                self._start_step(ahead, located)

            return upcoming

        fold(end - 1, jax.lax.fori_loop(first, end - 1, step_pair, scores(first)))

    def _short_ring(self) -> bool:
        """Whether a chunk of short rows pipelines them as :meth:`_attend_short_ring` does (:func:`short_ring`)."""
        if not (self._short_tails() and self._masked_operands()
                and short_ring(self.batch, self.heads, self.sequence_rows, self.cache.dtype)):
            return False
        if not self.native or self.ws.page_semaphores.shape[0] != 2 * self.buffers:
            raise ValueError("a short ring takes native page buffers and a DMA semaphore for each buffer part")
        return True

    def _attend_short_ring(self, first, end, base, lo=0):
        """:meth:`_attend_short_tails` with the chunk's steps from ``first + buffers`` on issued ``2 buffers`` steps
        ahead, not ``buffers``: a short row fills only its buffer's first ``fold_tokens`` (``span // folds`` virtual
        pages), so those steps alternate between the buffers' two parts, ``buffers`` steps a part, each part's DMAs
        counted on its own semaphore. A step after the chunk's is issued as before (part 0, at the buffer's
        start)."""
        part_rows = self.fold_tokens // self.packing  # a part's word rows

        def row_of(step):
            return base + lo + step - first

        def part(step):  # the chunk's first ``buffers`` steps were issued before it, to part 0
            return jnp.where(step < end, (step - first) // self.buffers % 2, 0)

        def first_row(step):
            return pl.multiple_of(part(step) * part_rows, part_rows)

        def scores(step):
            row, slot = row_of(step), step % self.buffers
            visible = self._gather_visible(row, 0, 0, self.fold_tokens // self.page_tokens,
                                           self.ws.lookup_counts[row]) != 0
            return self._scores(self._masked_latent(slot, part_rows, first_row(step)), visible, row - base)

        def fold(step, score):
            values = self._masked_values(step % self.buffers, part_rows, row_of(step), 0, first=first_row(step))
            self._fold_part(score, values, lo + step - first)

        self._wait_step(first)

        # Rolled (one copy of the DMA code): the step ``buffers - 1`` on as before, then the chunk's next
        # ``buffers`` steps into every buffer's part 1.
        @pl.loop(first + self.buffers - 1,
                 jnp.maximum(first + self.buffers, jnp.minimum(first + 2 * self.buffers, end)))
        def prefetch_first(step):
            @pl.when(step < self.total)
            def start():
                self._start_step(step, ring_part=part(step))

        def step_pair(step, score):
            self._wait_step(step + 1, (row_of(step + 1), 0), part(step + 1))  # a step a row: no row lookup
            upcoming = scores(step + 1)
            # The step whose DMAs start in the folded step's buffer part: the chunk's 2 buffers steps on, or a later
            # chunk's buffers steps on (its buffer's other part was folded a buffer's steps earlier).
            in_chunk = step + 2 * self.buffers < end
            ahead = jnp.where(in_chunk, step + 2 * self.buffers, step + self.buffers)
            # Its row lookup (a chain of SMEM reads) before the fold, whose vector work hides it.
            located = self._locate(ahead)
            fold(step, score)

            @pl.when((in_chunk | (ahead >= end)) & (ahead < self.total))
            def prefetch():
                self._start_step(ahead, located, part(ahead))

            return upcoming

        fold(end - 1, jax.lax.fori_loop(first, end - 1, step_pair, scores(first)))

    def _staged_tail(self, step, row, count, base):
        """A staged row's partial last step ``step`` (its first
        ``count % span`` pages): a whole 1024-token part if it has one, then a
        one-page remainder, each folded as a 1024-token step folds it (two
        static shapes for the 1 .. span - 1 pages)."""
        self._wait_step(step)

        @pl.when(step + self.buffers - 1 < self.total)
        def prefetch():
            self._start_step(step + self.buffers - 1)

        held, slot = row - base, step % self.buffers
        local_step, pages = count // self.span, count % self.span
        part_pages = self.span // self.folds
        self._clean_step(slot, row, local_step, (self.span - 1) * self.page_tokens, end=pages * self.page_tokens,
                         count=count)
        load = self._pages(slot)
        limit = self._limit(row)

        def visible(first_page, tokens, listed=None):
            # ``listed`` (static) True / False: the row is known to fold its list / its pages.
            if listed:
                return self._gather_visible(row, local_step, first_page, tokens // self.page_tokens, count) != 0
            offset = jax.lax.broadcasted_iota(jnp.int32, (1, tokens), 1)
            global_page = (local_step * self.span + first_page + offset // self.page_tokens) * self.group + self.owner
            seen = global_page * self.page_tokens + offset % self.page_tokens < limit
            if self.index is not None:
                # Kimi-K3.1: a sparse row folds only its selected tokens, as _step_pages masks a whole step.
                chosen = self.index.lanes(row, (local_step * self.span + first_page) * self.page_tokens, tokens)
                seen = seen & ((chosen != 0) | jnp.logical_not(self._sparse(row)))
            if not self.gather or listed is False:
                return seen
            return jax.lax.cond(self._listed(row),
                                lambda: self._gather_visible(row, local_step, first_page, tokens // self.page_tokens,
                                                             count),
                                lambda: seen.astype(jnp.int32)) != 0

        def tails(listed=None):
            @pl.when(pages >= part_pages)
            def whole():
                tokens = pl.ds(0, self.fold_tokens)
                score = self._scores(lambda lanes: load(lanes, tokens), visible(0, self.fold_tokens, listed), held)
                self._fold_part(score, lambda: load(pl.ds(0, LATENT), tokens), held)

            @pl.when(pages % part_pages != 0)
            def remainder():
                first = pages - 1
                tokens = pl.ds(pl.multiple_of(first * self.page_tokens, self.page_tokens), self.page_tokens)
                score = self._scores(lambda lanes: load(lanes, tokens), visible(first, self.page_tokens, listed), held)
                self._fold_part(score, lambda: load(pl.ds(0, LATENT), tokens), held, self.fold_tokens)

        if self.gather and self._dp2_shape() in _config().dsa_gather_listed_tail_shapes:
            # A listed row's tail in a block of its own: its list's token mask and its QK in one straight
            # schedule (no join of the two masks before the QK), and no page mask computed for it.
            listed = self._listed(row)
            pl.when(listed)(lambda: tails(True))
            pl.when(jnp.logical_not(listed))(lambda: tails(False))
            return
        tails()

    def _sequence_chunks(self) -> bool:
        """Whether each chunk holds one shared sequence, so a chunk's steps are all its first row's. Not at the
        DCP32 B2x8 verify, where holding the row and count spills the stack past its VMEM."""
        return (self.shared and chunked(self.batch, self.force_chunked)
                and chunk_layout(self.batch, self.heads, chunk_rows=self.chunk_rows)[0] == self.sequence_rows
                and not (self.cache_verify_rows and two_sequences_of_eight(self.batch, self.sequence_rows)))

    def _attend_pipeline(self, first, end, base, *, peel=False, row=None):
        """Steps ``first .. end - 1`` of a chunk whose state rows start at row
        ``base``. Plain decode pipelines them: step s + 1's scores are issued
        before step s's softmax and P V, so the next QK overlaps them, and a
        step's buffer is refilled only after its P V. Normally the last step
        recomputes its own scores (unused), avoiding a branch before QK.
        ``peel`` is static: the split-tail path finishes PV outside the loop
        instead, before issuing the separate half-width QK/PV. ``row``: the
        one row whose steps ``first ..`` are (:meth:`_sequence_chunks`), located
        without the row search."""
        if self.sequence_rows > 1 or "pagecompute" in self.skip:
            if (self.cache_verify_rows and self.index is not None and "pagecompute" not in self.skip
                    and verify_shape(self.batch, self.sequence_rows) == (8, 4)
                    and not self.gather):  # the pairs fold whole pages, not gathered lists
                self._attend_step_pairs_of_four(first, end, base)
                return
            if row is None:
                pl.loop(first, end)(lambda step: self._attend_step(step, base=base))
                return
            count = self._row_count(row)

            def steps(listed=None):
                pl.loop(first, end)(lambda step: self._attend_step(step, base=base, located=(row, step - first, count),
                                                                    listed=listed))

            if not self.gather:
                steps()
                return
            # The row's form chosen once for its steps: no branch on it in the step loop.
            self._by_listed(self._listed(row), lambda: steps(True), lambda: steps(False))
            return

        def scores(step):
            row, visible, load = self._step_pages(step)
            return self._scores(load, visible, row - base), row

        @pl.when(first < end)
        def attend():
            self._wait_step(first)

            @pl.when(first + self.buffers - 1 < self.total)
            def prefetch_first():
                self._start_step(first + self.buffers - 1)

            def fold(step, carry):
                score, row = carry
                more = step + 1 < end
                if peel:
                    self._wait_step(step + 1)
                    upcoming = scores(step + 1)
                else:
                    @pl.when(more)
                    def wait_next():
                        self._wait_step(step + 1)

                    upcoming = scores(jnp.minimum(step + 1, end - 1))
                self._fold_scores(score, self._pages(step % self.buffers), row - base)

                @pl.when((True if peel else more) & (step + self.buffers < self.total))
                def prefetch():
                    self._start_step(step + self.buffers)

                return upcoming

            carry = jax.lax.fori_loop(first, end - int(peel), fold, scores(first))
            if peel:
                score, row = carry
                self._fold_scores(score, self._pages((end - 1) % self.buffers), row - base)

    def _attend_step_pairs_of_four(self, first, end, base):
        """B8x4's cached verify rows, two page steps a loop iteration: the second step's QK is issued before the
        first step's fold, so its matrix work overlaps that softmax and P V; a remaining step on its own."""
        def score(step):
            row, _, load = self._step_pages(step)
            _, local_step, _ = self._locate(step)
            self._cache_rows_it_holds(step, row, local_step)
            offset = jax.lax.broadcasted_iota(jnp.int32, (1, self.span * self.page_tokens), 1)
            page = (local_step * self.span + offset // self.page_tokens) * self.group + self.owner
            token = page * self.page_tokens + offset % self.page_tokens
            visible = jnp.concatenate([jnp.broadcast_to(
                (token < self.position_ref[row] + q) & self._chosen(row + q, local_step),
                (self.tile, token.shape[1])) for q in range(4)], axis=0)
            return self._group_scores(load, visible, row - base, 4), row, load

        def fold(scored):
            value, row, load = scored
            self._group_fold(value, load, row - base, 4)

        @pl.loop(0, (end - first) // 2)
        def two_steps(iteration):
            step = first + 2 * iteration
            self._wait_step(step)

            @pl.when(step + self.buffers - 1 < self.total)
            def prefetch_first():
                self._start_step(step + self.buffers - 1)

            self._wait_step(step + 1)
            earlier = score(step)
            later = score(step + 1)
            fold(earlier)
            fold(later)

            @pl.when(step + self.buffers < self.total)
            def prefetch_second():
                self._start_step(step + self.buffers)

        @pl.when((end - first) % 2 == 1)
        def last_step():
            self._attend_step(end - 1, base=base)

    def _attend_step_pairs(self, first, end, base, between):
        """One sequence's cached verify rows, steps ``first .. end - 1``: rows 0-3 over every step, then
        ``between``, then rows 4-7 over every step again (ring steps ``total`` on, :meth:`_start_step`). Two steps
        a loop iteration, so each fold but the last overlaps the next step's QK; a remaining step on its own."""
        ring = 2 * self.total

        def prepare(step, at):
            row, local_step, _ = self._locate(step)
            self._clean_step(at % self.buffers, row, local_step)

            def holds(r):
                page = self.position_ref[row + r] // self.page_tokens
                local_page = page // self.group - local_step * self.span
                return (page % self.group == self.owner) & (local_page >= 0) & (local_page < self.span)

            @pl.when(holds(0) | holds(self.sequence_rows - 2))
            def cache_rows():
                @pl.loop(0, self.sequence_rows - 1)
                def cache(r):
                    self._cache_verify_row(at % self.buffers, local_step, row + r)

        def score(step, at, first_row):
            row, local_step, _ = self._locate(step)
            offset = jax.lax.broadcasted_iota(jnp.int32, (1, self.span * self.page_tokens), 1)
            page = (local_step * self.span + offset // self.page_tokens) * self.group + self.owner
            token = page * self.page_tokens + offset % self.page_tokens
            chosen = self.index.step_lanes(local_step * self.span * self.page_tokens)
            visible = jnp.concatenate([jnp.broadcast_to(
                (token < self.position_ref[row] + first_row + q)
                & ((chosen[first_row + q:first_row + q + 1] != 0) | jnp.logical_not(self._sparse(row + first_row + q))),
                (self.tile, token.shape[1])) for q in range(4)], axis=0)
            return self._group_scores(self._pages(at % self.buffers), visible, row - base + first_row, 4)

        def fold(step, at, first_row, value):
            row, _, _ = self._locate(step)
            self._group_fold(value, self._pages(at % self.buffers), row - base + first_row, 4)

        def rows_pass(first_row, shift):
            @pl.loop(0, (end - first) // 2)
            def two_steps(iteration):
                step = first + 2 * iteration
                at = step + shift
                self._wait_step(at)

                @pl.when(at + self.buffers - 1 < ring)
                def prefetch_first():
                    self._start_step(at + self.buffers - 1)

                self._wait_step(at + 1)
                prepare(step, at)
                prepare(step + 1, at + 1)
                first_scores = score(step, at, first_row)
                second_scores = score(step + 1, at + 1, first_row)
                fold(step, at, first_row, first_scores)
                fold(step + 1, at + 1, first_row, second_scores)

                @pl.when(at + self.buffers < ring)
                def prefetch_second():
                    self._start_step(at + self.buffers)

            @pl.when((end - first) % 2 == 1)
            def last_step():
                step = end - 1
                at = step + shift
                self._wait_step(at)

                @pl.when(at + self.buffers - 1 < ring)
                def prefetch_first():
                    self._start_step(at + self.buffers - 1)

                prepare(step, at)
                fold(step, at, first_row, score(step, at, first_row))

        rows_pass(0, 0)
        between()
        rows_pass(4, self.total)

    def _initial_maximum(self):
        # A sparse row's step may select none of its tokens: a finite start
        # keeps exp(score - maximum) at 0 there rather than NaN.
        return -jnp.inf if self.index is None else NEG

    def _new_selected_rows(self, first, rows: int):
        """Kimi-K3.1: ``[slots rows, 1]`` bool, packet row ``slots j + h`` the
        new-token flag of batch row ``first + j`` (``first`` may be traced;
        ``dsa_decode.IndexScorer.rows_selected_new``)."""
        packet_row = jax.lax.broadcasted_iota(jnp.int32, (self.slots * rows, 1), 0) // self.slots
        index = self.index
        assert index is not None
        selected = index.rows_selected_new(first, rows)
        flags = jnp.zeros((self.slots * rows, 1), jnp.int32)
        for j in range(rows):
            flags = jnp.where(packet_row == j, selected[j:j + 1], flags)
        return flags != 0

    def _store_query(self, held, query):
        """Quantize once per query, outside the streamed page loop.

        Scale each absorbed head independently; its latent/RoPE columns share
        one scale, so the QK dot needs only one FP32 multiply per score row.
        Padding heads are zero and get scale one. KV uses scale one.
        """
        if self._fp8_operands:
            maximum = jnp.max(jnp.abs(query), axis=1, keepdims=True)
            scale = jnp.where(maximum > 0, maximum / 448.0, 1.0)
            self.ws.queries[held] = (query / scale).astype(jnp.float8_e4m3fn)
            self.ws.query_scale[held] = scale
        else:
            self.ws.queries[held] = query.astype(jnp.bfloat16)

    @property
    def _fp8_operands(self):
        return self.fp8 and not self.bf16_operands

    def _operand(self, pages):
        """FP8 pages as the BF16 operand of BF16 queries (exact)."""
        return pages.astype(jnp.bfloat16) if self.fp8 and self.bf16_operands else pages

    def _clean(self, query):
        """A query from BF16 packets without Kimi-K3.1's index fields."""
        return query if self.index is None else self.index.clean(query)

    def _group_scores(self, load, visible, held, count):
        """QK for adjacent queries, with independent head rows and scales."""
        query = jnp.concatenate([self.ws.queries[held + i] for i in range(count)], axis=0)
        latent = self._operand(load(pl.ds(0, LANES)))
        score = jax.lax.dot_general(query, latent, (((1,), (1,)), ((), ())),
                                    preferred_element_type=jnp.float32)
        if self._fp8_operands:
            score = score * jnp.concatenate([self.ws.query_scale[held + i] for i in range(count)], axis=0)
        return jnp.where(visible, score, -jnp.inf)

    def _group_fold(self, score, load, held, count, width=None):
        """Fold grouped PV back into each query's own online state. ``width``: the step's tokens, of which
        ``score`` holds the first (the rest of probability 0), summed at that width (the same bits)."""
        ws = self.ws
        previous = jnp.concatenate([ws.maximum[held + i] for i in range(count)], axis=0)
        new_maximum = jnp.maximum(previous, jnp.max(score, axis=1, keepdims=True))
        scale = jnp.exp(previous - new_maximum)
        probabilities = jnp.exp(score - new_maximum)
        padding = (width or score.shape[1]) - score.shape[1]
        totals = jnp.sum(jnp.pad(probabilities, ((0, 0), (0, padding))) if padding else probabilities,
                         axis=1, keepdims=True)
        values = self._operand(load(pl.ds(0, LATENT)))
        if self._fp8_operands:
            weighted = jax.lax.dot_general((probabilities * 256).astype(jnp.float8_e4m3fn), values,
                                           (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32) * (1.0 / 256)
        else:
            weighted = jax.lax.dot_general(probabilities.astype(jnp.bfloat16), values, (((1,), (0,)), ((), ())),
                                           preferred_element_type=jnp.float32)
        for i in range(count):
            rows = slice(i * self.tile, (i + 1) * self.tile)
            ws.denominator[held + i] = ws.denominator[held + i] * scale[rows] + totals[rows]
            ws.maximum[held + i] = new_maximum[rows]
            ws.accumulator[held + i] = ws.accumulator[held + i] * scale[rows] + weighted[rows]

    def _fold_pages(self, load, visible, held):
        """Fold a step's pages (``load(lanes)`` reads them) into the running
        softmax of state row ``held``."""
        self._fold_scores(self._scores(load, visible, held), load, held)

    def _scores(self, load, visible, held, *, tail_tokens=0):
        """State row ``held``'s masked scores of a step's pages."""
        # Heads-major (flash-attention layout): scores [head_rows head slots,
        # span * page_tokens tokens] = Q C^T, so the probabilities feed P V as is.
        latent = self._operand(load(pl.ds(0, LANES)))
        if tail_tokens:
            latent = latent[:tail_tokens]
        score = jax.lax.dot_general(self.ws.queries[held], latent, (((1, ), (1, )), ((), ())),
                                    preferred_element_type=jnp.float32)
        if self._fp8_operands:
            score = score * self.ws.query_scale[held]
        if tail_tokens:  # the tail's tokens only (_fold_part sums them at the step's width)
            visible = visible[:, :tail_tokens]
        return jnp.where(visible, score, -jnp.inf)

    def _fold_scores(self, score, load, held):
        """Fold a step's ``score`` into the running softmax of state row
        ``held``; the values are loaded after the softmax (a load, not a
        live 320-vreg value across it). A staged step folds its parts in
        order; a tail's ``score`` holds its first tokens (``_scores``)."""
        if self.folds == 1:
            self._fold_part(score, lambda: load(pl.ds(0, LATENT)), held, self.span * self.page_tokens)
            return
        for first in range(0, self.span * self.page_tokens, self.fold_tokens):
            tokens = pl.ds(first, self.fold_tokens)
            self._fold_part(score[:, first:first + self.fold_tokens],
                            lambda tokens=tokens: load(pl.ds(0, LATENT), tokens), held)

    def _fold_part(self, score, values, held, width=None):
        """``_fold_scores`` of one fold; ``values()`` loads its values. ``width``: the fold's tokens, of which
        ``score`` holds the first (a tail; the rest of probability 0), summed at that width (the same bits)."""
        ws = self.ws
        previous = ws.maximum[held]  # [head_rows, 1]
        new_maximum = jnp.maximum(previous, jnp.max(score, axis=1, keepdims=True))
        scale = jnp.exp(previous - new_maximum)
        probabilities = jnp.exp(score - new_maximum)  # [head_rows, tokens]
        padding = (width or score.shape[1]) - score.shape[1]
        totals = jnp.sum(jnp.pad(probabilities, ((0, 0), (0, padding))) if padding else probabilities,
                         axis=1, keepdims=True)
        ws.denominator[held] = ws.denominator[held] * scale + totals
        ws.maximum[held] = new_maximum
        # Keep FP32 probabilities for the denominator; use scaled E4M3 for PV.
        high = ((probabilities * 256).astype(jnp.float8_e4m3fn) if self._fp8_operands
                else probabilities.astype(jnp.bfloat16))
        values = self._operand(values())
        if padding:
            values = values[:score.shape[1]]
        weighted = jax.lax.dot_general(high, values, (((1, ), (0, )), ((), ())),
                                       preferred_element_type=jnp.float32)
        if self._fp8_operands:
            weighted = weighted * (1.0 / 256)
        ws.accumulator[held] = ws.accumulator[held] * scale + weighted

    def _clean_step(self, slot, row, local_step, tokens=None, end=None, count=None, listed=None):
        """A step's pages as 32-bit rows ``[span * page_rows, 640]`` (a word
        packs ``packing`` tokens), with vLLM's stale bytes zeroed in place:
        lanes 576:640 of every token and every token at or past the row's
        limit (a step's visible offsets are a prefix). Stores into the buffer,
        not a masked copy of the whole tile as a value (which spills).
        ``tokens`` (static) and ``end`` (traced, at most ``tokens``) bound the
        zeroing to the tokens a tail reads."""
        ws = self.ws
        words = (ws.pages.bitcast(jnp.uint32).at[slot] if self.native
                 else ws.pages.bitcast(jnp.uint32).at[slot].reshape(self.span * self.page_rows, LANES))
        if self.gather:
            row_count = self._row_count(row) if count is None else count
            folded = end if self._dp2_shape() in _config().dsa_gather_folded_clean_shapes else None
            if self.cache_verify_rows and self._masked_operands():  # masked as they load
                def gathered():
                    pass
            else:
                def gathered():
                    self._clean_gather_step(words, row, local_step, row_count, tokens, folded)

            def paged():
                self._clean_page_step(words, row, local_step, tokens, end)

            self._by_listed(self._listed(row) if listed is None else listed, gathered, paged)
            return words
        return self._clean_page_step(words, row, local_step, tokens, end)

    def _clean_page_step(self, words, row, local_step, tokens=None, end=None):
        rows = tokens or self.span * self.page_tokens
        if (self.batch in (16, 32, 48, 64) or self.heads != HEADS_PER_RANK
                or (self.batch, self.sequence_rows) == (8, 1)):
            pad_shape = (rows // self.packing, LANES - LATENT)
            pad_lane = jax.lax.broadcasted_iota(jnp.int32, pad_shape, 1)
            tpu.store(words.at[:, pl.ds(LATENT, LANES - LATENT)] if tokens is None
                      else words.at[pl.ds(0, rows // self.packing), pl.ds(LATENT, LANES - LATENT)],
                      jnp.zeros(pad_shape, jnp.uint32), mask=pad_lane >= 64)
        else:
            pad = words[:, pl.ds(LATENT, LANES - LATENT)]  # a word's two tokens share its lane
            pad_lane = jax.lax.broadcasted_iota(jnp.int32, pad.shape, 1)
            words[:, pl.ds(LATENT, LANES - LATENT)] = jnp.where(pad_lane < 64, pad, jnp.zeros((), pad.dtype))
        limit = self._limit(row)
        cut = 0  # visible offsets
        for k in range(rows // self.page_tokens):
            first_token = ((local_step * self.span + k) * self.group + self.owner) * self.page_tokens
            cut = cut + jnp.clip(limit - first_token, 0, self.page_tokens)
        tile_tokens = 8 * self.packing
        tile = cut // tile_tokens  # one native eight-word-row tile

        @pl.when(tile < rows // tile_tokens)
        def boundary():  # the tile holding the cut
            at = pl.ds(pl.multiple_of(tile * 8, 8), 8)
            block = pltpu.bitcast(words[at, :], self.cache.dtype)
            offset = tile * tile_tokens + jax.lax.broadcasted_iota(jnp.int32, block.shape, 0)
            words[at, :] = pltpu.bitcast(jnp.where(offset < cut, block, jnp.zeros((), block.dtype)), jnp.uint32)

        @pl.loop(tile + 1, (rows if end is None else end) // tile_tokens)
        def invisible(t):
            words[pl.ds(pl.multiple_of(t * 8, 8), 8), :] = jnp.zeros((8, LANES), jnp.uint32)

        return words

    def _halves(self):
        """B2x4 (attention DP2: ``KernelConfig.dcp_verify_halves_shapes``): the local attention and the combine in
        two halves, a sequence each, so the first half's partials cross while the second half attends; the column
        packet holds each half's four columns in its own row block, and the log-sum-exp row leaves with the second
        half (each half its own: :meth:`_merge_row_halves`)."""
        return 2 if (self.combine_columns and self.index is not None and not chunked(self.batch, self.force_chunked)
                     and (verify_shape(self.batch, self.sequence_rows) == (2, 4)
                          or self._dp2_shape() in _config().dcp_verify_halves_shapes)) else 1

    def _column_row(self, column, held, packet_rows):
        """The column packet's first row of row ``held``'s head slots in ``column``."""
        half_rows = packet_rows // self._halves()
        half, within = divmod(self.slots * held, half_rows)
        return half * (LATENT // 128) * half_rows + column * half_rows + within

    def _first_send_rows(self) -> int:
        """Packet rows of a chunk's first send block, 0 for one send a chunk (``KernelConfig.dcp_split_last_send_shapes``:
        plain rows of the one-stage combine): the whole BF16 tiles that leave some of the chunk's rows behind."""
        split = (self._dp2_shape() in _config().dcp_split_last_send_shapes and chunked(self.batch, self.force_chunked)
                 and self.sequence_rows == 1 and self.host_combine is None and not self.lse_in_padding
                 and not self.lse_row)
        if not split:
            return 0
        chunk = chunk_layout(self.batch, self.heads, chunk_rows=self.chunk_rows)[0]
        first = (self.slots * chunk - 1) // 16 * 16
        return first if -(-first // self.slots) < chunk else 0  # some rows left for the second block

    def _column_pieces(self, column, held, packet_rows):
        """``(packet row, first slot, end slot)``: where row ``held``'s head slots go in ``column``. A packet with a
        first send block (``_first_send_rows``) holds the columns of that block's rows, then those of the rest."""
        if self._rows_split():
            return [(held // 4 * (LATENT // 128 * self.slots * 4) + column * self.slots * 4 + self.slots * (held % 4),
                     0, self.slots)]
        split = self._first_send_rows()
        if not split:
            return [(self._column_row(column, held, packet_rows), 0, self.slots)]
        pieces = []
        for block_first, block_end in ((0, split), (split, packet_rows)):
            first, end = max(self.slots * held, block_first), min(self.slots * (held + 1), block_end)
            if first < end:
                at = LATENT // 128 * block_first + column * (block_end - block_first) + first - block_first
                pieces.append((at, first - self.slots * held, end - self.slots * held))
        return pieces

    def _pack_partials(self, first, end, *, earlier=None, log_sum_exps=True, send=None):
        """Rows ``first..end``: normalized outputs and log-sum-exps into each
        peer's send packet (BF16; the lse as a high and a low part).
        ``earlier``: rows ``earlier..first`` are packed, and the log-sum-exp row
        takes theirs too; ``log_sum_exps`` False leaves that row to a later call.
        ``send``: the packets' buffer (``ws.send`` if None)."""
        ws, group = self.ws, self.group
        send = ws.send if send is None else send
        split = self._rows_split() or self._halves() > 1
        lses = {}
        whole_lse_row = split and end == self.batch and not self._merge_row_halves()
        lse_first = earlier if earlier is not None else 0 if whole_lse_row else first
        for held in range(lse_first, end):
            if held < first:
                total_weight = ws.denominator[held]
                has = total_weight > 0
                lse = jnp.where(has, ws.maximum[held] + jnp.log(jnp.where(has, total_weight, 1.0)), NEG)
                lse_high = lse.astype(jnp.bfloat16).astype(jnp.float32)
                lses[held] = (lse_high, lse - lse_high)
                continue
            total_weight = ws.denominator[held]  # [head_rows, 1]
            row_maximum = ws.maximum[held]
            has = total_weight > 0
            normalized = jnp.where(has, ws.accumulator[held] / jnp.where(has, total_weight, 1.0), 0.0)
            lse = jnp.where(has, row_maximum + jnp.log(jnp.where(has, total_weight, 1.0)), NEG)
            target = pl.ds(self.slots * held, self.slots)
            lse_high = lse.astype(jnp.bfloat16).astype(jnp.float32)
            lane = jax.lax.broadcasted_iota(jnp.int32, (lse.shape[0], LANES - LATENT), 1)
            lse_lanes = jnp.where(lane == 0, lse_high, jnp.where(lane == 1, lse - lse_high, 0.0))
            lses[held] = (lse_high, lse - lse_high)
            for peer in range(group):
                heads_of_peer = slice(self.slots * peer, self.slots * (peer + 1))
                if self.combine_columns:
                    packet_rows = (send.shape[1] - 8) // (LATENT // 128)
                    for column in range(LATENT // 128):
                        for at, slot_first, slot_end in self._column_pieces(column, held, packet_rows):
                            send[peer, pl.ds(at, slot_end - slot_first), :] = normalized[heads_of_peer][
                                slot_first:slot_end, column * 128:(column + 1) * 128].astype(jnp.bfloat16)
                elif self.lse_row:
                    send[self._send_index(peer), target, pl.ds(0, LATENT)] = (
                        normalized[heads_of_peer].astype(jnp.bfloat16))
                else:
                    send[self._send_index(peer), target, :] = jnp.concatenate(
                        (normalized[heads_of_peer], lse_lanes[heads_of_peer]), axis=1).astype(jnp.bfloat16)
        if self.lse_in_padding:
            self._pack_lse_rows(lses, first, end, send)
        if self._merge_row_halves():
            self._pack_lse_after(lses, first, end, send, packet_row=send.shape[1] - 8 + LSE_PAIR_ROWS * (first // 4))
        elif (self.combine_columns or self.lse_row) and log_sum_exps and not (split and end != self.batch):
            self._pack_lse_after(lses, lse_first, end, send)

    def _pack_lse_after(self, lses, first, end, send, packet_row=None):
        """``combine_columns``: every row's log-sum-exps into one packet row after the columns, packet row ``r``
        at lane ``r`` (high) and ``64 + r`` (low); ``lse_row``: the same into the first row's lanes 512:640.
        ``packet_row``: where (``combine_columns``; the log-sum-exp tile's first row if None)."""
        group, slots = self.group, self.slots
        head_rows = lses[first][0].shape[0]
        slot_row = jax.lax.broadcasted_iota(jnp.int32, (head_rows, 128), 0)
        lane = jax.lax.broadcasted_iota(jnp.int32, (head_rows, 128), 1)
        index = jax.lax.broadcasted_iota(jnp.int32, (group, head_rows), 0)
        if self._lane_major:
            hosts = group // HOST_LANES
            index = (index % hosts) * HOST_LANES + index // hosts  # the slot's peer
        owner = (jax.lax.broadcasted_iota(jnp.int32, (group, head_rows), 1) // slots == index).astype(jnp.bfloat16)
        spread = jnp.zeros((head_rows, 128), jnp.float32)
        for held in range(first, end):
            at = slots * held + slot_row % slots
            spread = jnp.where(lane == at, lses[held][0], jnp.where(lane == 64 + at, lses[held][1], spread))
        vectors = jax.lax.dot_general(owner, spread.astype(jnp.bfloat16), (((1, ), (0, )), ((), ())),
                                      preferred_element_type=jnp.float32)  # [group, 128]
        if self.lse_row:
            send[:, pl.ds(0, 1), pl.ds(LATENT, 128)] = vectors[:, None, :].astype(jnp.bfloat16)
            return
        packet_row = send.shape[1] - 8 if packet_row is None else packet_row
        send[:, pl.ds(packet_row, 1), :] = vectors[:, None, :].astype(jnp.bfloat16)

    def _pack_lse_rows(self, lses, first, end, send):
        """``lse_in_padding``: each whole sequence's log-sum-exps (rows but its
        last, a padding row) into that last row's two packet rows: packet row
        ``r = slots j + h`` of the sequence at lane ``r``, the high parts in
        the first, the low parts in the second (BF16, as lanes 512:514 hold
        them). Each peer's [1, 128] lane vector is a 0/1 product, exact."""
        group, slots, rows = self.group, self.slots, self.sequence_rows
        if slots < 2 or slots * (rows - 1) > 128 or (end - first) % rows:
            raise ValueError("lse_in_padding takes two or more head slots, one lane each, and whole sequences")
        head_rows = lses[first][0].shape[0]
        slot_row = jax.lax.broadcasted_iota(jnp.int32, (head_rows, 128), 0)
        lane = jax.lax.broadcasted_iota(jnp.int32, (head_rows, 128), 1)
        index = jax.lax.broadcasted_iota(jnp.int32, (group, head_rows), 0)  # send slot
        if self._lane_major:
            hosts = group // HOST_LANES
            index = (index % hosts) * HOST_LANES + index // hosts  # the slot's peer
        owner = (jax.lax.broadcasted_iota(jnp.int32, (group, head_rows), 1) // slots == index).astype(jnp.bfloat16)
        for start in range(first, end, rows):
            for part in range(2):  # high, low
                spread = jnp.zeros((head_rows, 128), jnp.float32)
                for j in range(rows - 1):
                    value = lses[start + j][part]  # [head_rows, 1]
                    spread = jnp.where(lane == slots * j + slot_row % slots, value, spread)
                vectors = jax.lax.dot_general(owner, spread.astype(jnp.bfloat16), (((1, ), (0, )), ((), ())),
                                              preferred_element_type=jnp.float32)  # [group, 128]
                row = slots * (start + rows - 1) + part
                send[:, pl.ds(row, 1), pl.ds(0, 128)] = vectors[:, None, :].astype(jnp.bfloat16)

    # Chunked calls of 24-row query packets: rows 16:24 keep their RoPE lanes in rows 8:16's zero lanes 576:640,
    # so the query sends carry lanes 0:512 and rows 0:16's lanes 512:640.
    rope_rows: bool = False
    # Profiling: named scopes inside attend (``trace`` their prefix; None: none).
    trace: str | None = "dcp_" if _config().phase_scopes else None
    # The query all-gather crosses to each other chip once; the chip's other rank forwards it
    # (chunked calls' scratch: query_relay).
    query_relay: bool = False
    # Explicit-keys sequences whose last row is padding (the MLA DSpark
    # draft): partials carry their log-sum-exps in that row, and the combine
    # moves only the 512 latent lanes (a fifth fewer bytes).
    lse_in_padding: bool = False
    # A call's packet to a peer holds the 512 latent lanes column by column, 128 lanes at a time, then
    # one tile with the log-sum-exps (high parts at lane r, low parts at lane 64 + r): 13 tiles, not 15.
    combine_columns: bool = False
    # Two-stage combine: a packet's log-sum-exps in its first row's lanes 512:640 (high parts at lane r, low parts
    # at lane 64 + r); the sends carry lanes 0:512 and that row's BF16 pair.
    lse_row: bool = False

    def _combine_lanes(self):
        if self.combine_columns:
            return pl.ds(0, 128)
        return pl.ds(0, LATENT if self.lse_in_padding or self.lse_row else LANES)

    def _compact_new_rows(self):
        """Chunked new-token latents held once a row (``scoped_scratch``'s ``compact_new_rows``)."""
        chunk = chunk_layout(self.batch, self.heads, chunk_rows=self.chunk_rows)[0]
        return self.ws.new_rows.shape[-2] < -(-self.slots * chunk // 8) * 8

    def merged_column_blocks(self) -> bool:
        """Whether a chunked call keeps its merged rows as ``column_blocks_shape`` (``scoped_scratch``'s
        ``column_blocks``)."""
        return self.ws.merged.ndim == 3 and self.ws.merged.shape[::2] == (LATENT // 128, 128)

    def merged_head_rows(self, first, size: int) -> Callable[[int], Any]:
        """A chunked call with merged column blocks, once its merges are done: ``rows(k)`` is head slot ``k``'s
        merged ``[size, 512]`` FP32 of batch rows ``first ..`` (``first`` may be traced), a strided load a block."""
        if not self.merged_column_blocks():
            raise ValueError("merged head rows read the merged column blocks")
        return lambda k: column_block_head_rows(self.ws.merged, self.slots, first, size, k)

    def _new_slot(self, j):
        """Row ``j`` of a chunk in the chunked new-token latents."""
        return j if self._compact_new_rows() else self.slots * j

    def _new_rows_of(self, c, chunk):
        """Chunk ``c``'s new-token latent of every packet row, ``[slots x chunk, 640]``."""
        if not self._compact_new_rows():
            return self.ws.new_rows[c, :self.slots * chunk, :]
        rows = self.ws.new_rows[c, :chunk, :]
        return jnp.concatenate([jnp.broadcast_to(rows[j:j + 1], (self.slots, LANES)) for j in range(chunk)], axis=0)

    # Chunked explicit-keys calls (lse_in_padding, DCP32): the combine in two
    # stages, (stage-2 receive [ring, hosts, rows, 640], stage-2 send [hosts,
    # rows, 640], DMA semaphores [2, ring]) or None. Stage one stays on the
    # host: each rank sends a host-mate the partials of the owners on its
    # lane (one per host) and merges the eight it receives per owner; stage
    # two sends each merged partial to its owner across hosts, which merges
    # four. Cross-host combine bytes drop eightfold (the cross-host links
    # bound the exchange); the merged partials round to BF16 once more.
    host_combine: Any = None
    force_chunked = False  # run even one chunk through _attend_chunked (scratch: force_chunks)
    # FP8 explicit-keys sequences: QK/PV for several rows in one
    # dot (the grouped path's arithmetic, per row as the ungrouped fold).
    group_fold = False
    # FP8 caches: BF16 queries and probabilities against the pages converted
    # to BF16 (scratch: bf16_operands), not E4M3 operands.
    bf16_operands = False
    _lane_major = False  # packing for host_combine: send packet of peer p at (p % 8) hosts + p // 8

    def _send_index(self, peer):
        if not self._lane_major:
            return peer
        hosts = self.group // HOST_LANES
        return (peer % HOST_LANES) * hosts + peer // HOST_LANES

    def _scope(self, name):
        import contextlib

        return jax.named_scope(self.trace + name) if self.trace else contextlib.nullcontext()

    def prime(self):
        """Issue the first page DMAs (call as early as the positions allow;
        a gathered fold issues them in plan_gather)."""
        if self.gather:
            return
        self._prime()

    def _prime(self):
        ring = 2 * self.total if self._rows_split() else self.total
        for step in range(self.buffers - 1):
            @pl.when(step < ring)
            def prime(step=step):
                self._start_step(step)

    def row_groups(self):
        """``[(first row, end row)]``: the batch in ``packet_layout``'s groups."""
        groups = self.groups
        bounds = [self.batch * g // groups for g in range(groups + 1)]
        return [(bounds[g], bounds[g + 1]) for g in range(groups)]

    def finishes_under_tail(self) -> bool:
        """Whether ``attend`` takes a ``finish`` (``KernelConfig.dcp_finish_under_tail_shapes``): a chunked call's,
        or one merged by halves (:meth:`_merge_row_halves`)."""
        return (self._dp2_shape() in _config().dcp_finish_under_tail_shapes
                and (chunked(self.batch, self.force_chunked) and self.host_combine is None or self._merge_row_halves()))

    def attend(self, queries, new_latents, parity, between: Callable[[], None] | None = None,
               *, keys=None, key_valid=None, finish: Callable[[Any, Any], None] | None = None):
        """``queries`` [B, heads, 640] FP32 absorbed (scale folded in),
        ``new_latents`` [B, 640] FP32, ``parity`` alternating per invocation
        (MLA layer). ``between`` (work independent of the attention) runs while
        the query gather is in flight, or while the last chunk's partials cross
        (``KernelConfig.dcp_between_under_last_combine_shapes``; merged by halves: rows 4-7's).
        Returns the merged latent-space output [B, heads, 512] FP32 (None
        with merged column blocks: ``merged_head_rows`` reads them).

        ``keys`` / ``key_valid`` (``sequence_rows > 1`` only) replace the
        sequences' causal new tokens: sequence ``s``'s rows all attend its
        ``K`` new keys ``keys[s]`` ([sequences, K, 640] FP32 values, every
        rank holding all of them) where ``key_valid[s]`` ([sequences, 1, K]
        int32) is nonzero (``new_latents`` is then unused). A row sees at
        least one valid key.

        The rows run in groups (``row_groups``): every group's queries go out
        first; then per group, in order, its gather is awaited, its pages
        attended and its partials sent -- so a group's local attention runs
        while the next group's queries and the previous group's partials are
        in flight -- and the merge follows the last combine.

        ``finish(head_rows, first)`` (only where ``finishes_under_tail``): the
        caller's work on merged rows ``first ..`` (``head_rows(k)`` head slot
        ``k``'s [FINISH_GROUP_ROWS, 512] FP32, ``first`` traced), run for every
        group of rows the chunk loop merged while the last chunks' partials
        cross, then for the rest (a call merged by halves: each half's 4 rows as
        it merges; a chunked call whose chunks all merge after the loop: each
        chunk's rows, ``first`` static, as it merges; one whose batch is short of
        a group: the loop-merged chunks' rows before the tail, then the others'
        as they merge); ``attend`` then returns None."""
        if keys is not None and self.sequence_rows == 1:
            raise ValueError("explicit new keys need multi-row sequences")
        if finish is not None and not self.finishes_under_tail():
            raise ValueError("finish takes a chunked one-stage combine, or a call merged by halves, at "
                             "dcp_finish_under_tail_shapes")
        if chunked(self.batch, self.force_chunked):
            return self._attend_chunked(queries, new_latents, between, keys=keys, key_valid=key_valid,
                                        finish=finish)
        ws, group, member, base, batch = self.ws, self.group, self.member, self.base, self.batch
        heads = group * self.slots
        groups = self.row_groups()
        # B2x4's column packet: the merge reads the columns and the first log-sum-exp row (sent with its BF16 pair).
        packet_rows = (pl.ds(0, LATENT // 128 * self.slots * batch + 2)
                       if self.index is not None and verify_shape(batch, self.sequence_rows) == (2, 4) else slice(None))
        ws.own_rows[...] = jnp.zeros(ws.own_rows.shape, jnp.float32)
        ws.new_rows[...] = jnp.zeros(ws.new_rows.shape, jnp.float32)
        for b in range(batch):
            ws.own_rows[pl.ds(self.slots * b, self.heads), :] = queries[b]
            ws.new_rows[pl.ds(self.slots * b, self.heads), :] = jnp.broadcast_to(
                new_latents[b][None, :], (self.heads, LANES))

        def rows_of(g):
            first, end = groups[g]
            return pl.ds(self.slots * first, self.slots * (end - first))

        # 1. q all-gather into slot `member` of every peer, group by group.
        if self.index is None:
            ws.gathered[parity, member] = (_pack_fp8_query(ws.own_rows[...]) if ws.gathered.dtype == jnp.uint8
                                           else ws.own_rows[...].astype(jnp.bfloat16))
        else:
            self.index.send_packet(ws.gathered.at[parity, member], ws.own_rows[...], 0, batch)
        relayed = self.query_relay and len(groups) == 1 and "gather" not in self.skip
        if relayed and (self.index is None or self.index.packet_fields):
            raise ValueError("the relayed query all-gather forwards during the score and select on the fields' own all-gather")
        for g in range(len(groups)):
            for peer in range(0 if "gather" in self.skip else group):
                # Relayed: to one rank of each other chip and the chip's other rank, which forwards it there.
                direct = peer != member
                if relayed:
                    direct = direct & ((((peer ^ member) & 1) == 0) | (peer == member ^ 1))

                @pl.when(direct)
                def send_query(peer=peer, g=g):
                    tpu.make_async_remote_copy(
                        ws.gathered.at[parity, member, rows_of(g)], ws.gathered.at[parity, member, rows_of(g)],
                        ws.gather_semaphores.at[0, parity, g], ws.gather_semaphores.at[1, parity, g],
                        device_id=(base + peer, ), device_id_type=pl.DeviceIdType.MESH,
                    ).start()

        def relay_queries():
            """Every other chip's packets on this rank's side to the chip's other rank (the
            second row group's semaphores: the shapes here have one group)."""
            direct = ws.gathered.at[parity, pl.ds(0, group // 2), rows_of(0)]
            tpu.make_async_copy(direct, direct, ws.gather_semaphores.at[1, parity, 0]).wait()
            tpu.make_async_copy(direct, direct, ws.gather_semaphores.at[0, parity, 0]).wait()
            for peer in range(group):
                @pl.when((peer != member) & (((peer ^ member) & 1) == 0))
                def relay(peer=peer):
                    tpu.make_async_remote_copy(
                        ws.gathered.at[parity, peer, rows_of(0)], ws.gathered.at[parity, peer, rows_of(0)],
                        ws.gather_semaphores.at[0, parity, 1], ws.gather_semaphores.at[1, parity, 1],
                        device_id=(base + (member ^ 1), ), device_id_type=pl.DeviceIdType.MESH,
                    ).start()

        # A call merged by halves at dcp_between_under_last_combine_shapes runs it while rows 4-7's partials cross.
        between_last = (between is not None and self._merge_row_halves()
                        and self._dp2_shape() in _config().dcp_between_under_last_combine_shapes)
        if between is not None and not between_last:
            between()
        ws.maximum[...] = jnp.full(ws.maximum.shape, self._initial_maximum(), jnp.float32)
        ws.denominator[...] = jnp.zeros(ws.denominator.shape, jnp.float32)
        ws.accumulator[...] = jnp.zeros(ws.accumulator.shape, jnp.float32)

        def receive(g):
            first, end = groups[g]
            others = ws.gathered.at[parity, pl.ds(0, group - 1), rows_of(g)]
            if "gather" not in self.skip:
                with self._scope("gather_wait"):
                    if relayed:
                        forwarded = ws.gathered.at[parity, pl.ds(0, group // 2 - 1), rows_of(0)]
                        tpu.make_async_copy(forwarded, forwarded, ws.gather_semaphores.at[1, parity, 1]).wait()
                        tpu.make_async_copy(forwarded, forwarded, ws.gather_semaphores.at[0, parity, 1]).wait()
                    else:
                        tpu.make_async_copy(others, others, ws.gather_semaphores.at[0, parity, g]).wait()
                        tpu.make_async_copy(others, others, ws.gather_semaphores.at[1, parity, g]).wait()
            if self.index is not None and self.index.packet_fields:
                self.index.take_fields(ws.gathered.at[parity], first, end - first)

        def build(g):
            for b in range(*groups[g]):
                # [G, slots, 640] -> [slots G, 640] (slot `slots` d + h is member
                # d's head h), padded to the tile's rows.
                gathered = ws.gathered[parity, :, pl.ds(self.slots * b, self.slots), :].reshape(heads, LANES)
                padding = ((0, self.tile - heads), (0, 0))
                if ws.gathered.dtype == jnp.uint8:
                    query, scale = _unpack_fp8_query(gathered)
                    ws.queries[b] = jnp.pad(query, padding)
                    ws.query_scale[b] = jnp.pad(scale, padding, constant_values=1)
                else:
                    self._store_query(b, jnp.pad(self._clean(gathered.astype(jnp.float32)), padding))

        halves = self._halves()
        # The column packets' sends, peer ``member ^ offset``: the farthest first (dcp_combine_far_first_shapes).
        offsets = (range(group - 1, 0, -1) if self._dp2_shape() in _config().dcp_combine_far_first_shapes
                   else range(1, group))
        block_rows = LATENT // 128 * self.slots * batch // halves
        # A half's sends: its column block, and after the last half the log-sum-exp row with its BF16 pair.
        half_parts = [[pl.ds(h * block_rows, block_rows)] + ([pl.ds(halves * block_rows, 2)] if h == halves - 1 else [])
                      for h in range(halves)]

        merge_halves = self._merge_row_halves()
        # With merge_halves: a half's sends, its column block and its log-sum-exp row with its BF16 pair.
        split_rows = LATENT // 128 * self.slots * 4
        lse_tile_row = LATENT // 128 * self.slots * batch
        row_half_parts = [[pl.ds(h * split_rows, split_rows), pl.ds(lse_tile_row + LSE_PAIR_ROWS * h, LSE_PAIR_ROWS)]
                          for h in range(2)]

        def attend_halves(first, end):
            # 2-3. Each half's local attention, then its partials to every peer (semaphores of row group h).
            for h in range(halves):
                lo, hi = first + (end - first) * h // halves, first + (end - first) * (h + 1) // halves

                @pl.loop(self.starts[lo], self.starts[lo] if "attend" in self.skip else self.starts[hi])
                def attend(step):
                    self._attend_step(step)

                self._pack_partials(lo, hi)
                for offset in (() if "combine" in self.skip else offsets):
                    peer = member ^ offset
                    for part in row_half_parts[h] if merge_halves else half_parts[h]:
                        tpu.make_async_remote_copy(
                            ws.send.at[peer, part], ws.receive.at[parity, member, part],
                            ws.combine_semaphores.at[0, parity, h], ws.combine_semaphores.at[1, parity, h],
                            device_id=(base + peer, ), device_id_type=pl.DeviceIdType.MESH,
                        ).start()
            ws.receive[parity, member] = ws.send[member]

        def attend_and_send(g):
            first, end = groups[g]
            if halves > 1:
                attend_halves(first, end)
                return
            if self._rows_split():
                half_rows = LATENT // 128 * self.slots * 4

                def send_rows(half):
                    self._pack_partials(4 * half, 4 * half + 4)
                    if "combine" in self.skip:
                        return
                    if merge_halves:
                        parts, semaphore = row_half_parts[half], half
                    else:
                        parts = [pl.ds(0, half_rows) if half == 0 else pl.ds(half_rows, ws.send.shape[1] - half_rows)]
                        semaphore = g
                    for offset in range(group - 1, 0, -1):
                        peer = member ^ offset
                        for rows in parts:
                            tpu.make_async_remote_copy(
                                ws.send.at[peer, rows], ws.receive.at[parity, member, rows],
                                ws.combine_semaphores.at[0, parity, semaphore],
                                ws.combine_semaphores.at[1, parity, semaphore],
                                device_id=(base + peer, ), device_id_type=pl.DeviceIdType.MESH,
                            ).start()

                self._attend_step_pairs(self.starts[first], self.starts[first] if "attend" in self.skip
                                        else self.starts[end], 0, lambda: send_rows(0))
                send_rows(1)
                ws.receive[parity, member] = ws.send[member]
                return
            # 2. Local attention over this rank's pages (the group's steps).
            # Attention DP's group rows pipeline the fold as chunked calls do.
            if self.heads != HEADS_PER_RANK:
                self._attend_pipeline(self.starts[first], self.starts[first] if "attend" in self.skip
                                      else self.starts[end], 0)
            else:
                @pl.loop(self.starts[first], self.starts[first] if "attend" in self.skip else self.starts[end])
                def attend(step):
                    self._attend_step(step)

            # 3. Normalize and send each owner its heads' rows.
            self._pack_partials(first, end)
            if self.combine_columns and "combine" not in self.skip:
                for offset in offsets:
                    peer = member ^ offset
                    tpu.make_async_remote_copy(
                        ws.send.at[peer, packet_rows], ws.receive.at[parity, member, packet_rows],
                        ws.combine_semaphores.at[0, parity, g], ws.combine_semaphores.at[1, parity, g],
                        device_id=(base + peer, ), device_id_type=pl.DeviceIdType.MESH,
                    ).start()
            for peer in range(0 if "combine" in self.skip or self.combine_columns else group):
                @pl.when(peer != member)
                def send_partial(peer=peer, g=g):
                    tpu.make_async_remote_copy(
                        ws.send.at[peer, rows_of(g), self._combine_lanes()],
                        ws.receive.at[parity, member, rows_of(g), self._combine_lanes()],
                        ws.combine_semaphores.at[0, parity, g], ws.combine_semaphores.at[1, parity, g],
                        device_id=(base + peer, ), device_id_type=pl.DeviceIdType.MESH,
                    ).start()
            if self.combine_columns:
                ws.receive[parity, member] = ws.send[member]
            else:
                ws.receive[parity, member, rows_of(g)] = ws.send[member, rows_of(g)]

        early = (self.index is not None and not self.index.packet_fields and len(groups) == 1
                 and (one_sequence_of_eight(self.batch, self.sequence_rows)
                      or self._dp2_shape() in _config().dcp_select_overlap_shapes))
        if self.index is not None and not self.index.packet_fields:
            # Kimi-K3.1 with the fields on their own all-gather: the score and the select overlap the query all-gather.
            self.index.receive_fields()
            round_hook = None
            if early:
                def receive_and_build():
                    if relayed:
                        relay_queries()
                    receive(0)
                    with self._scope("local"):
                        build(0)

                # One sequence of eight (and dcp_select_overlap_shapes): the queries land and build during the
                # select's first exchange.
                round_hook = receive_and_build
                self.index.set_round_hooks(round_hook)
            self.index.score_and_select(relay_queries if relayed and not early else None)
            self.plan_gather()
            if round_hook is not None:
                pl.when(jnp.logical_not(self.index.round_hook_runs()))(round_hook)
        if self.index is None or not self.index.packet_fields:
            for g in range(len(groups)):
                if not early:
                    receive(g)
                with self._scope("local"):
                    if not early:
                        build(g)
                    attend_and_send(g)
        else:
            # Kimi-K3.1: every group's queries land and every row scores, then one select over all rows, before the
            # first group attends.
            for g in range(len(groups)):
                receive(g)
                with self._scope("local"):
                    build(g)
            self.index.score_and_select()
            self.plan_gather()
            for g in range(len(groups)):
                with self._scope("local"):
                    attend_and_send(g)
        if between_last:
            between()
        if merge_halves:
            merged = []
            for half in range(2):
                rows = self._merge_received_half(parity, half, row_half_parts[half])
                if finish is None:
                    merged.append(rows)
                else:  # rows 0-3's while rows 4-7's partials cross
                    finish(lambda k, rows=rows: rows[:, k], 4 * half)
            return None if finish is not None else jnp.concatenate(merged, axis=0)
        with self._scope("combine_wait"):
            for h in range(halves if halves > 1 and "combine" not in self.skip else 0):
                for part in half_parts[h]:
                    others = ws.receive.at[parity, pl.ds(0, group - 1), part]
                    tpu.make_async_copy(others, others, ws.combine_semaphores.at[0, parity, h]).wait()
                    tpu.make_async_copy(others, others, ws.combine_semaphores.at[1, parity, h]).wait()
            for g in range(len(groups) if halves == 1 else 0):
                others = (ws.receive.at[parity, pl.ds(0, group - 1), packet_rows] if self.combine_columns
                          else ws.receive.at[parity, pl.ds(0, group - 1), rows_of(g), self._combine_lanes()])
                if "combine" not in self.skip:
                    tpu.make_async_copy(others, others, ws.combine_semaphores.at[0, parity, g]).wait()
                    tpu.make_async_copy(others, others, ws.combine_semaphores.at[1, parity, g]).wait()
        merge_scope = self._scope("merge")
        merge_scope.__enter__()

        # 4. Log-sum-exp merge of the G partials and the new token.
        if self.combine_columns:
            rows = self.slots * batch
            packet = ws.receive[parity]  # [G, 4 rows + 8, 128]
            if halves > 1 or self._rows_split():
                quarter = self.slots * 4
                partials = jnp.concatenate([jnp.concatenate(
                    [packet[:, (4 * half + column) * quarter:(4 * half + column + 1) * quarter].astype(jnp.float32)
                     for column in range(LATENT // 128)], axis=2) for half in range(2)], axis=1)
            else:
                partials = jnp.concatenate(
                    [packet[:, column * rows:(column + 1) * rows].astype(jnp.float32)
                     for column in range(LATENT // 128)], axis=2)  # [G, rows, 512]
            vector = packet[:, LATENT // 128 * rows].astype(jnp.float32)  # [G, 128]
            vector = vector + tpu.roll(vector, 64, 1)
            packet_row = jax.lax.broadcasted_iota(jnp.int32, (group, rows, 128), 1)
            packet_lane = jax.lax.broadcasted_iota(jnp.int32, (group, rows, 128), 2)
            lse = jnp.sum(jnp.where(packet_lane == packet_row, vector[:, None, :], 0.0), axis=2, keepdims=True)
        else:
            partials = ws.receive[parity].astype(jnp.float32)  # [G, rows, 640]
            lse = partials[:, :, LATENT:LATENT + 1] + partials[:, :, LATENT + 1:LATENT + 2]
        if keys is not None:
            assert key_valid is not None
            sequences = batch // self.sequence_rows
            rows = self.slots * self.sequence_rows
            tile = 8 * 4 // ws.receive.dtype.itemsize

            def sequence_partials(first):
                # A sequence that starts inside a tile of the receive buffer (six head slots: 24 rows) is read
                # from that tile's start and sliced in FP32.
                off = first % tile
                if not off:
                    return ws.receive.at[parity, :, pl.ds(first, rows)]
                return ws.receive[parity, :, pl.ds(first - off, off + rows)].astype(jnp.float32)[:, off:off + rows]

            merged = jnp.concatenate([
                _merge_received_keys(sequence_partials(rows * s),
                                     ws.own_rows[pl.ds(rows * s, rows), :], keys[s], key_valid[s], group,
                                     lse_rows=self.slots if self.lse_in_padding else 0)
                for s in range(sequences)], axis=0)
        elif self.sequence_rows == 1 or self.cache_verify_rows:
            new_score = jnp.sum(ws.own_rows[...] * ws.new_rows[...], axis=1, keepdims=True)  # [rows, 1]
            flag = None if self.index is None else self._new_selected_rows(0, batch)
            merged = _merge_partials(partials, lse, new_score, ws.new_rows, flag)
        else:
            # Row b's head slots also attend the new tokens of rows j <= b of
            # its sequence (every rank holds all rows' new latents).
            latents = new_latents  # [B, 640]
            scores = jax.lax.dot_general(ws.own_rows[...], latents, (((1, ), (1, )), ((), ())),
                                         precision=jax.lax.Precision.HIGHEST,
                                         preferred_element_type=jnp.float32)  # [rows, B]
            slot_row = jax.lax.broadcasted_iota(jnp.int32, scores.shape, 0) // self.slots
            key_row = jax.lax.broadcasted_iota(jnp.int32, scores.shape, 1)
            causal = ((key_row // self.sequence_rows == slot_row // self.sequence_rows)
                      & (key_row <= slot_row))
            scores = jnp.where(causal, scores, -jnp.inf)
            top = jnp.maximum(jnp.max(lse, axis=0), jnp.max(scores, axis=1, keepdims=True))
            weights = jnp.exp(lse - top[None])
            new_weights = jnp.exp(scores - top)  # [rows, B]
            new_values = jax.lax.dot_general(new_weights, latents[:, :LATENT], (((1, ), (0, )), ((), ())),
                                             precision=jax.lax.Precision.HIGHEST,
                                             preferred_element_type=jnp.float32)
            merged = ((jnp.sum(weights * partials[:, :, :LATENT], axis=0) + new_values)
                      / (jnp.sum(weights, axis=0) + jnp.sum(new_weights, axis=1, keepdims=True)))
        result = jnp.stack([merged[self.slots * b:self.slots * b + self.heads] for b in range(batch)])
        merge_scope.__exit__(None, None, None)
        return result

    def _merge_received_half(self, parity, half, parts):
        """:meth:`_merge_row_halves`: wait for row half ``half``'s packets (``parts``) and merge its rows with
        their new tokens as the whole call's merge does: ``[4, heads, 512]``."""
        ws, group = self.ws, self.group
        if "combine" not in self.skip:
            with self._scope("combine_wait"):
                for part in parts:
                    others = ws.receive.at[parity, pl.ds(0, group - 1), part]
                    tpu.make_async_copy(others, others, ws.combine_semaphores.at[0, parity, half]).wait()
                    tpu.make_async_copy(others, others, ws.combine_semaphores.at[1, parity, half]).wait()
        with self._scope("merge"):
            quarter = self.slots * 4
            held = pl.ds(half * quarter, quarter)
            columns = ws.receive[parity, :, parts[0]]  # [G, 4 quarter, 128]
            partials = jnp.concatenate([columns[:, column * quarter:(column + 1) * quarter].astype(jnp.float32)
                                        for column in range(LATENT // 128)], axis=2)  # [G, quarter, 512]
            lse_tile = ws.receive[parity, :, pl.ds(LATENT // 128 * self.slots * self.batch, 8)]
            vector = lse_tile[:, LSE_PAIR_ROWS * half].astype(jnp.float32)  # [G, 128]
            vector = vector + tpu.roll(vector, 64, 1)
            packet_row = jax.lax.broadcasted_iota(jnp.int32, (group, quarter, 128), 1) + half * quarter
            packet_lane = jax.lax.broadcasted_iota(jnp.int32, (group, quarter, 128), 2)
            lse = jnp.sum(jnp.where(packet_lane == packet_row, vector[:, None, :], 0.0), axis=2, keepdims=True)
            new_score = jnp.sum(ws.own_rows[held] * ws.new_rows[held], axis=1, keepdims=True)  # [quarter, 1]
            flag = None if self.index is None else self._new_selected_rows(0, self.batch)[half * quarter:][:quarter]
            merged = _merge_partials(partials, lse, new_score, ws.new_rows[held], flag)
            return jnp.stack([merged[self.slots * b:self.slots * b + self.heads] for b in range(4)])


def _merge_partials(partials, lse, new_score, new_rows, new_selected=None):
    """Log-sum-exp merge of the peers' partials ``partials`` [G, rows, 640]
    (``lse`` [G, rows, 1]) with the new token (``new_score`` [rows, 1] its
    score, ``new_rows`` [rows, 640] its latent per head slot): [rows, 512].
    ``new_selected`` ([rows, 1] bool, Kimi-K3.1): a sparse row's new token
    only where set."""
    if new_selected is None:
        top = jnp.maximum(jnp.max(lse, axis=0), new_score)
        weights = jnp.exp(lse - top[None])
        new_weight = jnp.exp(new_score - top)
    else:
        top = jnp.maximum(jnp.max(lse, axis=0), jnp.where(new_selected, new_score, NEG))
        weights = jnp.exp(lse - top[None])
        new_weight = jnp.where(new_selected, jnp.exp(new_score - top), 0.0)
    return (jnp.sum(weights * partials[:, :, :LATENT], axis=0)
            + new_weight * new_rows[:, :LATENT]) / (jnp.sum(weights, axis=0) + new_weight)


def _peer_merge_factor(lse_row, maximum):
    """One peer's factors of the online log-sum-exp merge: ``lse_row`` [1, 128] its log-sum-exps (row r's high part
    at lane r, low part at lane 64 + r), ``maximum`` [rows, 1] the running maximum over the merge's start and the
    earlier peers. Returns exp(m_{p-1} - m_p), exp(lse_p - m_p) and m_p, as a peer-by-peer fold computes them. Row
    r's lse is one lane reduction of its two parts (the other terms are zeros, so the sum is exact), which leaves
    each row's lane-broadcast factor ready for the multiply-adds without a transpose or lane broadcasts."""
    rows = maximum.shape[0]
    row = jax.lax.broadcasted_iota(jnp.int32, (rows, 128), 0)
    lane = jax.lax.broadcasted_iota(jnp.int32, (rows, 128), 1)
    parts = (lane == row) | (lane == row + 64)
    lse = jnp.sum(jnp.where(parts, lse_row.astype(jnp.float32), 0.0), axis=1, keepdims=True)
    new_maximum = jnp.maximum(maximum, lse)
    return jnp.exp(maximum - new_maximum), jnp.exp(lse - new_maximum), new_maximum


def _merge_received(received, own_rows, new_rows, group, *, unroll=1, new_selected=None, columns=False,
                    lse_row=False, first_rows=0):
    """Log-sum-exp merge of the ``group`` peers' partials in ``received``
    [G, rows, 640] (a ref: normalized outputs, lse hi/lo in lanes 512:514)
    with the new token (``own_rows`` the rows' queries, ``new_rows`` its
    latent per head slot): [rows, 512]. Row and lse-row packets fold online
    over the peers in a loop (``unroll`` peers a step), so few peers' [rows, 640]
    are live at a time (bounds register pressure). Column packets fold every
    peer unrolled, its factors from its lse row (:func:`_peer_merge_factor`).
    ``new_selected`` ([rows, 1] bool, Kimi-K3.1): the new token only where set.
    ``first_rows``: column packets hold the columns of their first
    ``first_rows`` rows, then those of the rest."""
    top = jnp.sum(own_rows * new_rows, axis=1, keepdims=True)  # [rows, 1]: the new token's score
    accumulator = new_rows[:, :LATENT]
    denominator = jnp.ones_like(top)
    if new_selected is not None:
        top = jnp.where(new_selected, top, NEG)
        accumulator = jnp.where(new_selected, accumulator, 0.0)
        denominator = jnp.where(new_selected, denominator, 0.0)
    rows = top.shape[0]

    def column_rows(peer, column):
        if not first_rows:
            return received[peer, pl.ds(column * rows, rows)]
        return jnp.concatenate(
            [received[peer, pl.ds(LATENT // 128 * first + column * (end - first), end - first)]
             for first, end in ((0, first_rows), (first_rows, rows))], axis=0)

    if columns:
        maximum = top
        for peer in range(group):
            keep, weight, maximum = _peer_merge_factor(received[peer, pl.ds(LATENT // 128 * rows, 1), :], maximum)
            partial = jnp.concatenate(
                [column_rows(peer, column).astype(jnp.float32) for column in range(LATENT // 128)], axis=1)
            accumulator = accumulator * keep + weight * partial
            denominator = denominator * keep + weight
        return accumulator / denominator

    def fold(peer, carry):
        top, accumulator, denominator = carry
        if lse_row:
            partial = received[peer, :, pl.ds(0, LATENT)].astype(jnp.float32)  # [rows, 512]
            vector = received[peer, pl.ds(0, 8), pl.ds(LATENT, 128)][:1].astype(jnp.float32)  # [1, 128]
            vector = vector + tpu.roll(vector, 64, 1)
            row = jax.lax.broadcasted_iota(jnp.int32, (rows, 128), 0)
            lane = jax.lax.broadcasted_iota(jnp.int32, (rows, 128), 1)
            lse = jnp.sum(jnp.where(lane == row, vector, 0.0), axis=1, keepdims=True)
        else:
            partial = received[peer].astype(jnp.float32)  # [rows, 640]
            lse = partial[:, LATENT:LATENT + 1] + partial[:, LATENT + 1:LATENT + 2]
        new_top = jnp.maximum(top, lse)
        keep, weight = jnp.exp(top - new_top), jnp.exp(lse - new_top)
        return (new_top, accumulator * keep + weight * partial[:, :LATENT], denominator * keep + weight)

    _, accumulator, denominator = jax.lax.fori_loop(0, group, fold, (top, accumulator, denominator), unroll=unroll)
    return accumulator / denominator


def _merge_received_sequences(received, own_rows, latents, group, slots, sequence_rows, *, unroll=1):
    """``_merge_received`` for a chunk of whole multi-row sequences: each
    row's head slots also fold in, causally, the new tokens of its
    sequence's earlier rows in the chunk (``latents`` [chunk, 640]: every
    row's new latent; every rank holds them all), then the peers' partials
    online as there."""
    scores = jax.lax.dot_general(own_rows, latents, (((1, ), (1, )), ((), ())),
                                 precision=jax.lax.Precision.HIGHEST,
                                 preferred_element_type=jnp.float32)  # [rows, chunk]
    slot_row = jax.lax.broadcasted_iota(jnp.int32, scores.shape, 0) // slots
    key_row = jax.lax.broadcasted_iota(jnp.int32, scores.shape, 1)
    causal = (key_row // sequence_rows == slot_row // sequence_rows) & (key_row <= slot_row)
    scores = jnp.where(causal, scores, -jnp.inf)
    top = jnp.max(scores, axis=1, keepdims=True)  # finite: a row sees its own token
    weights = jnp.exp(scores - top)
    accumulator = jax.lax.dot_general(weights, latents[:, :LATENT], (((1, ), (0, )), ((), ())),
                                      precision=jax.lax.Precision.HIGHEST,
                                      preferred_element_type=jnp.float32)
    denominator = jnp.sum(weights, axis=1, keepdims=True)

    def fold(peer, carry):
        top, accumulator, denominator = carry
        partial = received[peer].astype(jnp.float32)  # [rows, 640]
        lse = partial[:, LATENT:LATENT + 1] + partial[:, LATENT + 1:LATENT + 2]
        new_top = jnp.maximum(top, lse)
        keep, weight = jnp.exp(top - new_top), jnp.exp(lse - new_top)
        return (new_top, accumulator * keep + weight * partial[:, :LATENT], denominator * keep + weight)

    # Bounded unrolling exposes the next peer load without changing the
    # online merge order or materializing all 32 peers in FP32.
    def fold_group(peer, carry):
        for i in range(unroll):
            carry = fold(peer * unroll + i, carry)
        return carry
    _, accumulator, denominator = jax.lax.fori_loop(0, group // unroll, fold_group, (top, accumulator, denominator))
    return accumulator / denominator


def _lse_packet(normalized, lse, lse_rows):
    """``[rows, 640]`` BF16 ``lse_in_padding`` packet of a partial."""
    rows = normalized.shape[0]
    pad = rows - lse_rows
    high = lse.astype(jnp.bfloat16).astype(jnp.float32)
    low = (lse - high).astype(jnp.bfloat16).astype(jnp.float32)
    row = jax.lax.broadcasted_iota(jnp.int32, (rows, 128), 0)
    lane = jax.lax.broadcasted_iota(jnp.int32, (rows, 128), 1)
    high_vector = jnp.sum(jnp.where((lane == row) & (row < pad), high, 0.0), axis=0, keepdims=True)
    low_vector = jnp.sum(jnp.where((lane == row) & (row < pad), low, 0.0), axis=0, keepdims=True)
    packet = jnp.concatenate((normalized, jnp.zeros((rows, LANES - LATENT), jnp.float32)), axis=1)
    row640 = jax.lax.broadcasted_iota(jnp.int32, (rows, LANES), 0)
    pad_lanes = jnp.zeros((1, LANES - 128), jnp.float32)
    packet = jnp.where(row640 == pad, jnp.concatenate((high_vector, pad_lanes), axis=1), packet)
    packet = jnp.where(row640 == pad + 1, jnp.concatenate((low_vector, pad_lanes), axis=1), packet)
    return packet.astype(jnp.bfloat16)


def _lse_row_vector(lse):
    """``DcpAttention.lse_row``: a partial's ``[rows, 1]`` lses as one ``[1, 128]`` BF16 row, high parts at lane
    ``r``, low parts at lane ``64 + r``, the BF16 parts ``_lse_lanes_packet`` writes."""
    high = lse.astype(jnp.bfloat16).astype(jnp.float32)
    row = jax.lax.broadcasted_iota(jnp.int32, (lse.shape[0], 128), 0)
    lane = jax.lax.broadcasted_iota(jnp.int32, (lse.shape[0], 128), 1)
    spread = jnp.where(lane == row, high, jnp.where(lane == 64 + row, lse - high, 0.0))
    return jnp.sum(spread, axis=0, keepdims=True).astype(jnp.bfloat16)


def _lse_lanes_packet(normalized, lse):
    """``[rows, 640]`` BF16 packet of a partial as ``_pack_partials`` writes
    one: normalized outputs, the lse's high and low BF16 parts in lanes 512
    and 513."""
    high = lse.astype(jnp.bfloat16).astype(jnp.float32)
    lane = jax.lax.broadcasted_iota(jnp.int32, (lse.shape[0], LANES - LATENT), 1)
    lanes = jnp.where(lane == 0, high, jnp.where(lane == 1, lse - high, 0.0))
    return jnp.concatenate((normalized, lanes), axis=1).astype(jnp.bfloat16)


def _merge_received_keys(received, own_rows, keys, key_valid, group, *, lse_rows=0):
    """``_merge_received`` with explicit new keys: every row (head slot)
    attends the valid ones of ``keys`` [K, 640] (``key_valid`` [1, K] nonzero;
    at least one), and the peers' partials. Two passes rather than online:
    every peer's log-sum-exp (lanes 512:514) in one load, one maximum, then a
    weighted sum of the partials (no rescaling or exp per peer)."""
    keys = keys.astype(jnp.float32)
    scores = jax.lax.dot_general(own_rows, keys, (((1, ), (1, )), ((), ())),
                                 precision=jax.lax.Precision.HIGHEST,
                                 preferred_element_type=jnp.float32)  # [rows, K]
    scores = jnp.where(key_valid != 0, scores, -jnp.inf)
    if lse_rows:
        # ``lse_in_padding``: the last ``lse_rows`` packet rows (a padding
        # row's head slots) hold the others' lse, packet row r at lane r.
        rows = received.shape[1]
        pad = rows - lse_rows
        vector = (received[:, pad, 0:128].astype(jnp.float32)
                  + received[:, pad + 1, 0:128].astype(jnp.float32))  # [G, 128]
        row = jax.lax.broadcasted_iota(jnp.int32, (group, rows, 128), 1)
        lane = jax.lax.broadcasted_iota(jnp.int32, (group, rows, 128), 2)
        lse = jnp.sum(jnp.where(lane == row, vector[:, None, :], 0.0), axis=2, keepdims=True)  # [G, rows, 1]
        lse = jnp.where(row[:, :, :1] < pad, lse, NEG)  # the padding row: no peers
    else:
        tails = received[:, :, LATENT:LATENT + 128].astype(jnp.float32)  # [G, rows, 128]
        lse = tails[:, :, 0:1] + tails[:, :, 1:2]  # [G, rows, 1]
    top = jnp.maximum(jnp.max(scores, axis=1, keepdims=True), jnp.max(lse, axis=0))  # [rows, 1]
    weights = jnp.exp(scores - top)
    peer_weights = jnp.exp(lse - top[None])  # [G, rows, 1]
    accumulator = jax.lax.dot_general(weights, keys[:, :LATENT], (((1, ), (0, )), ((), ())),
                                      precision=jax.lax.Precision.HIGHEST,
                                      preferred_element_type=jnp.float32)
    denominator = jnp.sum(weights, axis=1, keepdims=True) + jnp.sum(peer_weights, axis=0)
    for peer in range(group):
        accumulator = accumulator + peer_weights[peer] * received[peer, :, :LATENT].astype(jnp.float32)
    return accumulator / denominator


def _pack_fp8_query(query, fields=None):
    """FP8 query bytes plus a lossless FP32 scale in padding lanes 576:580.

    Round to BF16 first, matching the BF16 query path. Integer transport
    preserves every scale bit, including bytes that would encode NaNs if
    treated as FP8 values. The owner's FP32 query stays live separately for
    the new-token score. ``fields`` (Kimi-K3.1, ``[rows, 640]`` byte values):
    its index fields, which take lanes 584:640 (``dsa_decode``).
    """
    query = query.astype(jnp.bfloat16).astype(jnp.float32)
    maximum = jnp.max(jnp.abs(query), axis=1, keepdims=True)
    scale = jnp.where(maximum > 0, maximum / 448.0, 1.0)
    # Perform masks/broadcasts in 32-bit lanes; packed-byte sublane broadcasts
    # are unsupported by Mosaic. Only the stored wire stays byte packed.
    payload = jax.lax.bitcast_convert_type((query / scale).astype(jnp.float8_e4m3fn), jnp.uint8).astype(jnp.uint32)
    bits = jax.lax.bitcast_convert_type(scale, jnp.uint32)
    lanes = jax.lax.broadcasted_iota(jnp.int32, query.shape, 1)
    scale_bytes = (bits >> (((lanes - 576) % 4) * 8)) & 255
    packed = jnp.where(lanes < 576, payload, scale_bytes)
    if fields is not None:
        packed = jnp.where(lanes >= 584, fields.astype(jnp.uint32), packed)
    return packed.astype(jnp.uint8)


def _unpack_fp8_query(packet):
    """Recover the exact query/scale and clear metadata before the QK dot."""
    packet = packet.astype(jnp.uint32)
    lanes = jax.lax.broadcasted_iota(jnp.int32, packet.shape, 1)
    # Reassemble the scale with a lane reduction; narrow byte slices lose bits on TPU.
    words = packet << (((lanes - 576) % 4) * 8)
    bits = jnp.sum(jnp.where((lanes >= 576) & (lanes < 580), words, jnp.uint32(0)),
                   axis=1, keepdims=True)
    scale = jax.lax.bitcast_convert_type(bits, jnp.float32)
    payload = jnp.where(lanes < 576, packet, jnp.uint32(0)).astype(jnp.uint8)
    return jax.lax.bitcast_convert_type(payload, jnp.float8_e4m3fn), scale


def _attend_chunked(self, queries, new_latents, between, *, keys=None, key_valid=None, finish=None):
    """``attend`` for a batch of ``C`` chunks (``chunk_layout``), pipelined:
    queries run two chunks ahead with four ring slots, three with five, else
    one; earlier chunks' combines overlap the current chunk's page attention. Packets
    rotate through ``R`` slots across layers (chunk c of MLA layer L: slot
    ``(L C + c) % R``). A query for chunk q leaves only after chunk q - R has
    merged: every peer has then sent that chunk's partials, so it has read the
    slot's queries. With query wires (``DcpWorkspace.query_wires``) every
    query leaves before the score, and the merge of chunk c - R / 2 in iteration c
    is what keeps a peer's partials out of a ring slot not yet merged; with
    ``queries_ahead`` the same, from a VMEM query slot a chunk. The
    chunk loop is rolled, so code and spills stay O(1) in the batch."""
    if self.index is not None and self.index.packet_fields:
        raise ValueError("chunked K3.1 attention takes the index fields from their own all-gather, not the packets")
    ws, group, member, base, batch = self.ws, self.group, self.member, self.base, self.batch
    chunk, slots = chunk_layout(batch, self.heads, chunk_rows=self.chunk_rows)[0], self.slots
    if keys is not None and chunk != self.sequence_rows:
        raise ValueError("explicit new keys need one sequence per chunk")
    ring_slots = ws.receive.shape[0]
    count = batch // chunk
    hier = self.host_combine is not None
    # Every chunk's query packets in their own HBM wire slot (KernelConfig.dcp_query_wire_shapes), all sent before
    # the score; a chunk's packets are staged from the wire into ws.gathered's first slot, and this rank's packet of
    # chunk c sits in ws.gathered's slot 1 + c // group (persistent_scratch).
    wires = ws.query_wires
    # Every chunk's query packets in their own VMEM ring slot (KernelConfig.dcp_queries_ahead_shapes), all sent before
    # the score. Chunk c merges R / 2 chunks later in the loop: a peer sends chunk c + R only after its merge of chunk
    # c + R / 2, which waits for this rank's partials sent after its merge of chunk c.
    ahead = (wires is None and ws.gathered.dtype == jnp.uint8
             and queries_ahead(batch, group, self.heads, self.sequence_rows))
    if ahead and (hier or ws.gathered.shape[0] != count or ring_slots < 4):
        raise ValueError("queries ahead: the one-stage combine, a query slot a chunk and four or more ring slots")
    if hier and self.combine_columns:
        raise ValueError("the combine packet by columns is the one-stage combine's")
    # The two-stage combine sends a chunk's merged partials a chunk later:
    # queries one chunk ahead leave its final merge three chunks behind.
    lookahead = (ring_slots - ring_slots // 2 if ahead or wires is not None
                 else ring_slots - 2 if ring_slots >= 4 and not hier else 1)
    # Chunks merged after the loop: the last ring_slots (whose slots no later query of the call reuses) or only
    # the ones the loop's merges have not reached.
    tail_merges = not hier and not ahead and self._dp2_shape() in _config().dcp_tail_merge_shapes
    if wires is not None and (tail_merges or hier or not self.query_relay or ws.gathered.dtype != jnp.uint8
                              or ring_slots < 4 or ring_slots % 2):
        # With no query sent in the loop, its merge of chunk c - R / 2 in iteration c is what holds a peer's partials
        # of chunk c out of a ring slot not yet merged, as with queries ahead.
        raise ValueError("query wires take relayed FP8 query packets and the one-stage loop's merges (no tail merges) "
                         "of an even count of four or more ring slots")
    deferred = ring_slots if tail_merges else ring_slots - lookahead
    self._lane_major = hier
    if hier:
        keyed = keys is not None and self.lse_in_padding
        rowwise = keys is None and not self.lse_in_padding and (self.sequence_rows == 1 or self.cache_verify_rows)
        if group != 4 * HOST_LANES or "combine" in self.skip or not (keyed or rowwise):
            raise ValueError("host_combine: DCP32 explicit-keys sequences with lse_in_padding, or plain or cached "
                             "verify rows")
        stage2_recv, stage2_send, stage2_sems = self.host_combine
        hosts = group // HOST_LANES
        host, lane = member // HOST_LANES, member % HOST_LANES
        lanes512 = self._combine_lanes()
    if self.lse_row and not hier:
        raise ValueError("the packet's lse row is the two-stage combine's")
    lse_rows, lse_lanes = pl.ds(0, 2), pl.ds(LATENT, 128)
    rows = slots * chunk  # packet rows per chunk
    heads = group * slots
    # The column packet: the merge reads the columns and the first log-sum-exp row (sent with its BF16 pair).
    packet_rows = pl.ds(0, LATENT // 128 * rows + 2) if self.combine_columns else slice(None)
    # The last chunk's partials leave in two blocks: the first send block's packet rows once its rows have attended.
    first_rows, send_blocks = self._first_send_rows(), ()
    if first_rows:
        first_block = LATENT // 128 * first_rows if self.combine_columns else first_rows
        sent = LATENT // 128 * rows + 2 if self.combine_columns else rows
        send_blocks = (pl.ds(0, first_block), pl.ds(first_block, sent - first_block))
    layer = self.cache.layer if self.cache.layer is not None else 0
    ws.own_rows[...] = jnp.zeros(ws.own_rows.shape, jnp.float32)
    ws.new_rows[...] = jnp.zeros(ws.new_rows.shape, jnp.float32)
    for b in range(batch):
        c, j = divmod(b, chunk)
        ws.own_rows[c, pl.ds(slots * j, self.heads), :] = queries[b]
        if self._compact_new_rows():
            if self.heads != slots:
                raise ValueError("compact new-token latents need one packet slot a head")
            ws.new_rows[c, pl.ds(j, 1), :] = new_latents[b][None, :].astype(jnp.float32)
        else:
            ws.new_rows[c, pl.ds(slots * j, self.heads), :] = jnp.broadcast_to(
                new_latents[b][None, :], (self.heads, LANES))
    # Page steps before each row (scalars), for a chunk's step range.
    steps = [(self.counts[b] + self.span - 1) // self.span for b in range(batch)]

    def first_step(first):
        if _lookup_rows(batch, self.heads):  # the page steps before row ``first``, from the SMEM bounds
            return jnp.where(first >= batch, self.total, ws.lookup_bounds[jnp.minimum(first, batch - 1)])
        total = jnp.int32(0)
        for b in range(batch):
            total = total + jnp.where(b < first, steps[b], 0)
        return total

    def ring(c):
        return (layer * count + c) % ring_slots

    def query_slot(c):  # chunk c's query packets: their ring slot, or wire slot
        return ring(c) if wires is None and not ahead else c

    def forwarded(slot):  # the semaphores of the relay's forwards into ``slot``
        return slot + (ring_slots if wires is None and not ahead else count)

    def own_packet(c):  # with wires: this rank's packet of chunk c, the source of its sends
        return ws.gathered.at[1 + c // group, c % group]

    wire_tiles = ws.gathered.shape[-1] == 128
    query_tiles = LANES // 128
    if wire_tiles and not self.lse_in_padding:
        raise ValueError("the query packet in tiles leaves out the padding row")
    rope_kept = 16 if self.rope_rows else 0
    moved = rows - rope_kept
    if rope_kept and (wire_tiles or ws.gathered.dtype != jnp.bfloat16 or rows != 24):
        raise ValueError("RoPE rows: BF16 query packets of 24 rows")

    def query_parts(slot, peers):
        if wires is not None:
            return (wires.at[slot, peers], )
        if rope_kept:
            return (ws.gathered.at[slot, peers, :, pl.ds(0, LATENT)],
                    ws.gathered.at[slot, peers, pl.ds(0, rope_kept), pl.ds(LATENT, 128)])
        return (ws.gathered.at[slot, peers], )

    def send_queries(c):
        slot = query_slot(c)
        own_slot = ws.gathered.at[slot, member] if wires is None else own_packet(c)
        own = ws.own_rows[c, :rows, :]
        if wire_tiles:
            sent = slots * (chunk - 1)
            ws.gathered[slot, member, : sent * query_tiles, :] = (
                own[:sent].reshape(sent * query_tiles, 128).astype(jnp.bfloat16))
        elif rope_kept:
            ws.gathered[slot, member] = own.astype(jnp.bfloat16)
            kept = ws.own_rows[c, pl.ds(rope_kept - moved, moved), pl.ds(LATENT, 128)]
            lane = jax.lax.broadcasted_iota(jnp.int32, kept.shape, 1)
            ws.gathered[slot, member, pl.ds(rope_kept - moved, moved), pl.ds(LATENT, 128)] = jnp.where(
                lane < 64, kept, tpu.roll(ws.own_rows[c, pl.ds(rope_kept, moved), pl.ds(LATENT, 128)], 64, 1)
            ).astype(jnp.bfloat16)
        elif self.index is None:
            own_slot[...] = _pack_fp8_query(own) if ws.gathered.dtype == jnp.uint8 else own.astype(jnp.bfloat16)
        else:
            self.index.send_packet(own_slot, own, chunk * c, chunk)
        for peer in range(0 if "gather" in self.skip else group):
            direct = peer != member
            if self.query_relay:
                direct = direct & ((((peer ^ member) & 1) == 0) | (peer == member ^ 1))

            @pl.when(direct)
            def send(peer=peer):
                for part in query_parts(slot, member):
                    tpu.make_async_remote_copy(
                        part if wires is None else own_slot, part,
                        ws.gather_semaphores.at[0, slot], ws.gather_semaphores.at[1, slot],
                        device_id=(base + peer, ), device_id_type=pl.DeviceIdType.MESH,
                    ).start()

    # Attention DP2's relay forwards a chunk's packets before the merge of an earlier chunk, which then runs while
    # the forwards cross the chip.
    relay_ahead = (self.query_relay and "gather" not in self.skip
                   and self._dp2_shape() in _config().dcp_query_relay_shapes)
    # With queries two chunks ahead, a chunk's direct packets are in a chunk early, so the relay forwards them then
    # and their forwards cross the chip under the local attention.
    forward_early = relay_ahead and lookahead >= 2

    def forward_queries(slot, second):
        # Every other chip's packets on this rank's side to the chip's other rank.
        for which in (1, 0):
            for direct in query_parts(slot, pl.ds(0, group // 2)):
                tpu.make_async_copy(direct, direct, ws.gather_semaphores.at[which, slot]).wait()
        for peer in range(group):
            @pl.when((peer != member) & (((peer ^ member) & 1) == 0))
            def relay(peer=peer):
                for part in query_parts(slot, peer):
                    tpu.make_async_remote_copy(
                        part, part, ws.gather_semaphores.at[0, second], ws.gather_semaphores.at[1, second],
                        device_id=(base + (member ^ 1), ), device_id_type=pl.DeviceIdType.MESH,
                    ).start()

    def wait_gather(c):
        if "gather" in self.skip:
            return
        slot = query_slot(c)
        if self.query_relay:
            # Then the chip's other rank's forwards of the packets on its side.
            second = forwarded(slot)
            if not relay_ahead:
                forward_queries(slot, second)
            for which in (1, 0):
                for part in query_parts(slot, pl.ds(0, group // 2 - 1)):
                    tpu.make_async_copy(part, part, ws.gather_semaphores.at[which, second]).wait()
            if wires is not None:
                stage(c).start()  # waited by finish_stage(c)
            return
        for which in (0, 1):
            for others in query_parts(slot, pl.ds(0, group - 1)):
                tpu.make_async_copy(others, others, ws.gather_semaphores.at[which, slot]).wait()

    def stage(c):  # with wires: chunk c's packets from the wire into ws.gathered's first slot
        return tpu.make_async_copy(wires.at[c], ws.gathered.at[0], ws.gather_semaphores.at[0, 2 * count])

    def finish_stage(c):
        stage(c).wait()
        ws.gathered[0, member] = own_packet(c)[...]

    # The one-stage combine's sends in descending peer offset (KernelConfig.dcp_combine_far_first_shapes).
    far_first = self._dp2_shape() in _config().dcp_combine_far_first_shapes
    # Two send buffers (persistent_scratch's double_send): chunk c packs into buffer c % 2 while chunk c - 1's
    # partials still leave the other, so a chunk waits for the sends of chunk c - 2, not c - 1.
    double_send = len(ws.send.shape) == 4
    if double_send and (hier or first_rows):
        raise ValueError("two send buffers take the one-stage combine's whole-chunk sends")

    def send_buffer(c):
        return ws.send.at[c % 2] if double_send else ws.send

    def send_partials(c, block=None):  # block 0 / 1: a split chunk's first send block / the rest (send_blocks)
        slot = ring(c)
        if hier:
            # Stage one: each host-mate gets the partials of its lane's owners.
            for k in range(1, HOST_LANES):
                mate = (lane + k) % HOST_LANES
                tpu.make_async_remote_copy(
                    ws.send.at[pl.ds(mate * hosts, hosts), :, lanes512],
                    ws.receive.at[slot, pl.ds(lane * hosts, hosts), :, lanes512],
                    ws.combine_semaphores.at[0, slot], ws.combine_semaphores.at[1, slot],
                    device_id=(base + host * HOST_LANES + mate, ), device_id_type=pl.DeviceIdType.MESH,
                ).start()
                if self.lse_row:
                    tpu.make_async_remote_copy(
                        ws.send.at[pl.ds(mate * hosts, hosts), lse_rows, lse_lanes],
                        ws.receive.at[slot, pl.ds(lane * hosts, hosts), lse_rows, lse_lanes],
                        ws.combine_semaphores.at[0, slot], ws.combine_semaphores.at[1, slot],
                        device_id=(base + host * HOST_LANES + mate, ), device_id_type=pl.DeviceIdType.MESH,
                    ).start()
            ws.receive[slot, pl.ds(lane * hosts, hosts)] = ws.send[pl.ds(lane * hosts, hosts)]
            return
        sent_rows = packet_rows if block is None else send_blocks[block]
        packets = send_buffer(c)

        def send(peer):
            tpu.make_async_remote_copy(
                packets.at[peer, sent_rows, self._combine_lanes()],
                ws.receive.at[slot, member, sent_rows, self._combine_lanes()],
                ws.combine_semaphores.at[0, slot], ws.combine_semaphores.at[1, slot],
                device_id=(base + peer, ), device_id_type=pl.DeviceIdType.MESH,
            ).start()

        if far_first:
            for offset in range(0 if "combine" in self.skip else group - 1, 0, -1):
                send(member ^ offset)
        else:
            for peer in range(0 if "combine" in self.skip else group):
                pl.when(peer != member)(lambda peer=peer: send(peer))
        if block != 0:
            ws.receive[slot, member] = packets[member]

    peers_bytes = (HOST_LANES - 1) * (group // HOST_LANES) if hier else group - 1

    def wait_sent(c):  # this rank's partials of chunk c have left the send buffer
        if "combine" in self.skip:
            return
        others = ws.receive.at[ring(c), pl.ds(0, peers_bytes), packet_rows, self._combine_lanes()]
        tpu.make_async_copy(others, others, ws.combine_semaphores.at[0, ring(c)]).wait()
        if self.lse_row:
            others = ws.receive.at[ring(c), pl.ds(0, peers_bytes), lse_rows, lse_lanes]
            tpu.make_async_copy(others, others, ws.combine_semaphores.at[0, ring(c)]).wait()

    def wait_received(c):
        if "combine" in self.skip:
            return
        others = ws.receive.at[ring(c), pl.ds(0, peers_bytes), packet_rows, self._combine_lanes()]
        tpu.make_async_copy(others, others, ws.combine_semaphores.at[1, ring(c)]).wait()
        if self.lse_row:
            others = ws.receive.at[ring(c), pl.ds(0, peers_bytes), lse_rows, lse_lanes]
            tpu.make_async_copy(others, others, ws.combine_semaphores.at[1, ring(c)]).wait()

    def host_merge(c):
        """Stage two of chunk ``c``: merge the host's eight partials of each
        owner on this lane, send each owner its merged partial."""
        slot = ring(c)
        if self.lse_in_padding:
            # Every block's lse at once (packet row r at lane r of its padding rows).
            pad = rows - self.slots
            tails = ws.receive[slot, :, pl.ds(pad, 2), pl.ds(0, 128)].astype(jnp.float32)  # [32, 2, 128]
            vectors = tails[:, 0:1, :] + tails[:, 1:2, :]  # [32, 1, 128]
            packet_row = jax.lax.broadcasted_iota(jnp.int32, (group, rows, 128), 1)
            packet_lane = jax.lax.broadcasted_iota(jnp.int32, (group, rows, 128), 2)
            lses = jnp.sum(jnp.where(packet_lane == packet_row, vectors, 0.0), axis=2, keepdims=True)  # [32, rows, 1]
            lses = jnp.where(packet_row[:, :, :1] < pad, lses, NEG)
        elif self.lse_row:
            vectors = ws.receive[slot, :, pl.ds(0, 1), lse_lanes].astype(jnp.float32)  # [32, 1, 128]
            vectors = vectors + tpu.roll(vectors, 64, 2)
            packet_row = jax.lax.broadcasted_iota(jnp.int32, (group, rows, 128), 1)
            packet_lane = jax.lax.broadcasted_iota(jnp.int32, (group, rows, 128), 2)
            lses = jnp.sum(jnp.where(packet_lane == packet_row, vectors, 0.0), axis=2, keepdims=True)  # [32, rows, 1]
        else:  # each packet row's lse, high and low parts in lanes 512 and 513
            tails = ws.receive[slot, :, :, pl.ds(LATENT, 128)].astype(jnp.float32)  # [32, rows, 128]
            lses = tails[:, :, 0:1] + tails[:, :, 1:2]
        for owner_host in range(hosts):
            sources = [source * hosts + owner_host for source in range(HOST_LANES)]
            top = lses[sources[0]]
            for index in sources[1:]:
                top = jnp.maximum(top, lses[index])
            total = jnp.zeros_like(top)
            accumulator = None
            for index in sources:
                weight = jnp.exp(lses[index] - top)
                total = total + weight
                term = weight * ws.receive[slot, index, :, pl.ds(0, LATENT)].astype(jnp.float32)
                accumulator = term if accumulator is None else accumulator + term
            normalized, lse = accumulator / total, top + jnp.log(total)
            if self.lse_row:
                stage2_send[owner_host, :, pl.ds(0, LATENT)] = normalized.astype(jnp.bfloat16)
                stage2_send[owner_host, pl.ds(0, 1), lse_lanes] = _lse_row_vector(lse)
                continue
            stage2_send[owner_host] = (_lse_packet(normalized, lse, self.slots) if self.lse_in_padding
                                       else _lse_lanes_packet(normalized, lse))
        for k in range(1, hosts):
            owner_host = (host + k) % hosts
            tpu.make_async_remote_copy(
                stage2_send.at[owner_host, :, lanes512], stage2_recv.at[slot, host, :, lanes512],
                stage2_sems.at[0, slot], stage2_sems.at[1, slot],
                device_id=(base + owner_host * HOST_LANES + lane, ), device_id_type=pl.DeviceIdType.MESH,
            ).start()
            if self.lse_row:
                tpu.make_async_remote_copy(
                    stage2_send.at[owner_host, lse_rows, lse_lanes], stage2_recv.at[slot, host, lse_rows, lse_lanes],
                    stage2_sems.at[0, slot], stage2_sems.at[1, slot],
                    device_id=(base + owner_host * HOST_LANES + lane, ), device_id_type=pl.DeviceIdType.MESH,
                ).start()
        stage2_recv[slot, host] = stage2_send[host]

    def stage2_wait(c, which):  # 0: this rank's stage-two sends left; 1: its owners' arrived
        others = stage2_recv.at[ring(c), pl.ds(0, hosts - 1), :, lanes512]
        tpu.make_async_copy(others, others, stage2_sems.at[which, ring(c)]).wait()
        if self.lse_row:
            others = stage2_recv.at[ring(c), pl.ds(0, hosts - 1), lse_rows, lse_lanes]
            tpu.make_async_copy(others, others, stage2_sems.at[which, ring(c)]).wait()

    column_blocks = self.merged_column_blocks()
    if column_blocks and hier:
        raise ValueError("merged column blocks take the one-stage combine")

    def store_merged(c, merged):  # chunk c's merged packet rows, [rows, 512]
        if column_blocks:
            store_column_blocks(ws.merged, c, merged)
        else:
            ws.merged[c, :rows, :] = merged

    def merge(c):
        if "merge" in self.skip:
            return
        if self.sequence_rows == 1 or self.cache_verify_rows:
            # Attention DP2's and DP4's B128 and FP8 B96 merge four peers a step; two stages merge the hosts'.
            received, sources = (stage2_recv.at[ring(c)], hosts) if hier else (ws.receive.at[ring(c)], group)
            unroll = (VERIFY_DCP_MERGE_UNROLL if self._dp2_shape() in _config().dcp_merge_unroll_verify_shapes else
                      4 if self.heads == 6 and (batch == 64 or batch in (40, 48) and self.fp8) else
                      4 if self.heads == DP4_HEADS and (batch == 32 or batch == 24 and self.fp8) else 1)
            store_merged(c, _merge_received(
                received, ws.own_rows[c, :rows, :], self._new_rows_of(c, chunk), sources, unroll=unroll,
                new_selected=None if self.index is None else self._new_selected_rows(chunk * c, chunk),
                columns=self.combine_columns, lse_row=self.lse_row, first_rows=first_rows))
            return
        if column_blocks:
            raise ValueError("merged column blocks take plain or cached verify rows")
        if keys is not None:
            assert key_valid is not None
            # One sequence per chunk: its rows attend its explicit new keys.
            received, sources = (stage2_recv.at[ring(c)], hosts) if hier else (ws.receive.at[ring(c)], group)
            ws.merged[c, :rows, :] = _merge_received_keys(
                received, ws.own_rows[c, :rows, :], keys[c], key_valid[c], sources,
                lse_rows=self.slots if self.lse_in_padding else 0)
            return
        # Whole sequences per chunk: fold each row's earlier in-step tokens too.
        latents = jnp.concatenate(
            [ws.new_rows[c, pl.ds(self._new_slot(j), 1), :] for j in range(chunk)], axis=0)  # [chunk, 640]
        ws.merged[c, :rows, :] = _merge_received_sequences(
            ws.receive.at[ring(c)], ws.own_rows[c, :rows, :], latents, group, slots,
            self.sequence_rows,
            unroll=4 if self.fp8 and _grouped_spec(batch, group, self.heads, self.sequence_rows) else 1)

    live = count
    if self.live_ref is not None:
        live = jnp.int32(1)
        for b in range(0, batch, self.sequence_rows):
            live = jnp.where(self.live_ref[b] != 0, b // chunk + 1, live)
    if wires is not None or ahead:
        pl.loop(0, live)(send_queries)
    for initial in range(0 if wires is not None or ahead else min(lookahead, count)):
        if initial == 0 or self.live_ref is None:
            send_queries(initial)
            continue

        @pl.when(initial < live)
        def send_initial(initial=initial):
            send_queries(initial)
    # The caller's independent work runs before the score, or (dcp_between_under_last_combine_shapes) while the last
    # chunk's partials cross the group.
    between_last = (between is not None and self.index is not None
                    and self._dp2_shape() in _config().dcp_between_under_last_combine_shapes)
    if between is not None and not between_last:
        between()
    if self.index is not None:  # Kimi-K3.1: every row scores, then one select over all rows
        self.index.receive_fields()

    def forward_first():
        with self._scope("gather_wait"):
            forward_queries(query_slot(0), forwarded(query_slot(0)))

    # Chunk 0's forwards cross under the score and select, or (dcp_forward_after_score_shapes) under the select only.
    forward_after_score = (forward_early and self.index is not None
                           and self._dp2_shape() in _config().dcp_forward_after_score_shapes)
    if forward_early and not forward_after_score:
        forward_first()
    # Every later chunk's packets left before the score into slots of their own (a VMEM ring slot or a wire slot), so
    # their forwards cross under the gather plan instead of one a chunk in the loop.
    forward_rest = (forward_after_score and (ahead or wires is not None)
                    and self._dp2_shape() in _config().dcp_forward_all_after_select_shapes)

    def build_queries(c):  # chunk c's queries from its gathered packets into ws.queries
        staged = query_slot(c) if wires is None else 0
        for j in range(0 if "build" in self.skip else chunk - 1 if wire_tiles else chunk):
            # [G, slots, 640] -> [slots G, 640] (slot `slots` d + h is member d's head h),
            # padded to the tile's rows.
            padding = ((0, self.tile - heads), (0, 0))
            if wire_tiles:
                first_row = slots * j * query_tiles
                gathered = ws.gathered[staged, :, first_row : first_row + slots * query_tiles, :]
                self._store_query(j, jnp.pad(self._clean(gathered.astype(jnp.float32).reshape(heads, LANES)), padding))
                continue
            if rope_kept:
                first_row = slots * j
                gathered = ws.gathered[staged, :, pl.ds(first_row, slots), :].reshape(heads, LANES).astype(jnp.float32)
                tile = gathered[:, LATENT:]
                if first_row + slots > rope_kept:
                    moved_rope = ws.gathered[staged, :, pl.ds(first_row - moved, slots), pl.ds(LATENT, 128)]
                    row = jax.lax.broadcasted_iota(jnp.int32, tile.shape, 0) % slots + first_row
                    tile = jnp.where(row >= rope_kept, tpu.roll(moved_rope.reshape(heads, 128).astype(jnp.float32), 64, 1),
                                     tile)
                lane = jax.lax.broadcasted_iota(jnp.int32, tile.shape, 1)
                gathered = jnp.concatenate((gathered[:, :LATENT], jnp.where(lane < 64, tile, 0.0)), axis=1)
                self._store_query(j, jnp.pad(self._clean(gathered), padding))
                continue
            gathered = ws.gathered[staged, :, pl.ds(slots * j, slots), :].reshape(heads, LANES)
            if ws.gathered.dtype == jnp.uint8:
                query, scale = _unpack_fp8_query(gathered)
                ws.queries[j] = jnp.pad(query, padding)
                ws.query_scale[j] = jnp.pad(scale, padding, constant_values=1)
            else:
                self._store_query(j, jnp.pad(self._clean(gathered.astype(jnp.float32)), padding))

    def forward_next(c):
        with self._scope("gather_wait"):
            if forward_early:
                pl.when(c + 1 < live)(lambda: forward_queries(query_slot(c + 1), forwarded(query_slot(c + 1))))
            else:
                slot = query_slot(c)
                forward_queries(slot, forwarded(slot))

    # With queries ahead or query wires every chunk's packets already left before the score.
    sends_ahead = not ahead and wires is None

    def receive_first():
        # Chunk 0's steps before its attention read no selection, and the packets they wait for left before the
        # score. forward_rest forwards chunk 1's.
        if sends_ahead:
            pl.when(lookahead < live)(lambda: send_queries(lookahead))
        if relay_ahead and not forward_rest:
            forward_next(0)
        with self._scope("gather_wait"):
            wait_gather(0)
            if wires is not None and "gather" not in self.skip:
                finish_stage(0)
        with self._scope("local"):
            build_queries(0)

    def send_second():  # chunk 1's send ahead: its slot's last chunk merged in the layer before
        if sends_ahead:
            pl.when(lookahead + 1 < live)(lambda: send_queries(lookahead + 1))

    # receive_first and send_second run under the select's first two exchanges (dcp_select_overlap_shapes),
    # else before the loop.
    select_overlap = self.index is not None and self._dp2_shape() in _config().dcp_select_overlap_shapes
    if select_overlap and sends_ahead and lookahead + 2 > ring_slots:
        raise ValueError("the select's overlap sends chunk 1's query ahead, which needs no merge first")

    def in_loop(c, early=1):
        """Whether chunk ``c`` takes a step before its attention in the loop: from chunk ``early``, 1 (receive_first
        takes chunk 0's steps) or 2 for the send ahead (send_second takes chunk 1's)."""
        return c >= early if select_overlap else True

    def forward_later():
        with self._scope("gather_wait"):
            pl.loop(1, live)(lambda c: forward_queries(query_slot(c), forwarded(query_slot(c))))

    # The forwards of chunks 1 .. C-1 under the select's first exchange and chunk 0's steps under its second
    # (dcp_forwards_under_select_shapes), else after the select.
    forwards_hooked = (select_overlap and forward_rest
                       and self._dp2_shape() in _config().dcp_forwards_under_select_shapes)
    if select_overlap:
        self.index.set_round_hooks(*((forward_later, receive_first) if forwards_hooked
                                     else (receive_first, send_second)))
    # Deferred gather lists (dsa_gather.deferred; one select pass, steps found from the SMEM bounds): the select
    # leaves the lists' counts, the plan follows, and the chunk loop builds each group of lists before its first
    # step's DMAs start.
    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_gather

    defer_lists = (self.index is not None and self.gather and self.index.select_rows == batch
                   and _lookup_rows(batch, self.heads) and dsa_gather.deferred(batch, self.sequence_rows))
    if self.index is not None:
        self.index.defer_lists = defer_lists
        self.index.score_and_select(after_score=forward_first if forward_after_score else None)
        if forwards_hooked:
            pl.when(jnp.logical_not(self.index.round_hook_runs()))(forward_later)
        elif forward_rest:
            forward_later()
        self.plan_gather()
        steps = [(self.counts[b] + self.span - 1) // self.span for b in range(batch)]
    if select_overlap:
        @pl.when(jnp.logical_not(self.index.round_hook_runs()))
        def unhooked():
            receive_first()
            send_second()

    def lists_needed(limit):  # the deferred lists' groups whose first step is below ``limit``
        group_rows = self.index.list_group_rows()
        needed = jnp.int32(0)
        for row in range(0, batch, group_rows):
            needed = needed + (ws.lookup_bounds[row] < limit).astype(jnp.int32)
        return needed

    first_lists_before_loop = defer_lists and self._dp2_shape() in _config().dcp_first_lists_before_loop_shapes
    # Query wires: a chunk's staging starts once the chunk before it built its queries, not after its attention
    # (KernelConfig.dcp_query_wire_early_stage_shapes).
    early_stage = wires is not None and self._dp2_shape() in _config().dcp_query_wire_early_stage_shapes
    late_list_wait = defer_lists and self._dp2_shape() in _config().dsa_gather_late_copy_wait_shapes
    if late_list_wait and not first_lists_before_loop:
        raise ValueError("late list copy waits take chunk 0's lists before the loop "
                         "(KernelConfig.dcp_first_lists_before_loop_shapes)")
    if first_lists_before_loop:
        # Chunk 0's lists and first steps, as the loop's first trip would start them: the loop body then holds no
        # copy of the first steps' DMA code, which takes it past one instruction overlay.
        self.index.compact_lists(0, lists_needed(first_step(chunk) + self.buffers))
        self.start_first_steps()

    @pl.loop(0, live)
    def chunk_step(c):
        if defer_lists:
            # Every step issued before the next chunk's attention (its prefetches reach at most buffers steps past
            # this chunk's) has its lists, built while earlier chunks' partials cross the group.
            if first_lists_before_loop:
                built = lists_needed(first_step(chunk * jnp.maximum(c, 1)) + self.buffers)  # chunk 0's: none left
            else:
                built = jnp.where(c == 0, 0, lists_needed(first_step(chunk * c) + self.buffers))
            needed = lists_needed(first_step(chunk * (c + 1)) + self.buffers)
            self.index.compact_lists(built, needed, wait=not late_list_wait)
            if not first_lists_before_loop:
                pl.when(c == 0)(self.start_first_steps)
        done = c + lookahead - ring_slots  # merge before issuing the query that reuses this slot
        # With tail_merges, exactly when send_next below reuses this slot (c + lookahead < live).
        merge_now = (done >= 0) & (done < live - deferred) if tail_merges else done >= 0

        @pl.when(merge_now)
        def merge_done():
            with self._scope("combine_wait"):
                if hier:
                    stage2_wait(done, 1)
                else:
                    wait_received(done)
            if not relay_ahead:
                with self._scope("merge"):
                    merge(done)

        if wires is None and not ahead:
            @pl.when((c + lookahead < live) & in_loop(c, 2))
            def send_next():
                send_queries(c + lookahead)

        if relay_ahead:
            if not forward_rest:
                pl.when(in_loop(c))(lambda: forward_next(c))

            @pl.when(merge_now)
            def merge_ahead():
                with self._scope("merge"):
                    merge(done)

        @pl.when(in_loop(c))
        def receive():
            with self._scope("gather_wait"):
                if wires is None or "gather" in self.skip:
                    wait_gather(c)
                else:  # chunk c's staging started in iteration c - 1 (stage_next)
                    pl.when(c == 0)(lambda: wait_gather(0))
                    finish_stage(c)

        if late_list_wait:  # before the attention's prefetches read the lists built above
            self.index.wait_lists(built, needed)

        def stage_next():  # chunk c + 1's packets are in by now: start their staging (finish_stage(c + 1))
            with self._scope("gather_wait"):
                wait_gather(c + 1)

        local_scope = self._scope("local")
        local_scope.__enter__()
        pl.when(in_loop(c))(lambda: build_queries(c))
        if early_stage:  # chunk c's queries left the staging slot: chunk c + 1's staging crosses under its attention
            local_scope.__exit__(None, None, None)
            pl.when(c + 1 < live)(stage_next)
            local_scope = self._scope("local")
            local_scope.__enter__()
        ws.maximum[...] = jnp.full(ws.maximum.shape, self._initial_maximum(), jnp.float32)
        ws.denominator[...] = jnp.zeros(ws.denominator.shape, jnp.float32)
        ws.accumulator[...] = jnp.zeros(ws.accumulator.shape, jnp.float32)
        first = chunk * c

        def attend_rows(lo, hi):  # the chunk's rows lo .. hi
            self._attend_range(first_step(first + lo),
                               first_step(first + lo) if "attend" in self.skip else first_step(first + hi), first,
                               rows=(lo, hi))

        if not first_rows:
            self._attend_range(first_step(first),
                               first_step(first) if "attend" in self.skip else first_step(first + chunk), first)

        local_scope.__exit__(None, None, None)

        def free_send_buffer():
            with self._scope("send_wait"):
                wait_sent(c - 2 if double_send else c - 1)

        if first_rows:
            # The last chunk attends the rows that fill the first send block, sends it, then attends the rest: two
            # trips through one inlined attention (a second call site would inline its page pipeline twice).
            early, last = -(-first_rows // slots), c == live - 1
            pack = "pack" not in self.skip

            @pl.loop(0, jnp.where(last, 2, 1))
            def send_trip(t):
                with self._scope("local"):
                    attend_rows(jnp.where(t == 0, 0, early), jnp.where(last & (t == 0), early, chunk))

                @pl.when(t == 0)
                def first_block():
                    pl.when(c >= 1)(free_send_buffer)
                    with self._scope("pack_send"):
                        if pack:
                            self._pack_partials(0, early, log_sum_exps=False)
                        pl.when(last)(lambda: send_partials(c, 0))

            with self._scope("pack_send"):
                if pack:
                    self._pack_partials(early, chunk, earlier=0)
                pl.when(last)(lambda: send_partials(c, 1))
                pl.when(jnp.logical_not(last))(lambda: send_partials(c))
        else:
            pl.when(c >= (2 if double_send else 1))(free_send_buffer)
            with self._scope("pack_send"):
                # the chunk's rows: state rows 0..chunk
                self._pack_partials(0, 0 if "pack" in self.skip else chunk, send=send_buffer(c))
                send_partials(c)

        if wires is not None and not early_stage:  # the staging crosses under the next iteration's merge
            pl.when(c + 1 < live)(stage_next)

        if hier:
            @pl.when(c >= 1)
            def host_stage():
                with self._scope("host_wait"):
                    wait_received(c - 1)

                    @pl.when(c >= 2)
                    def free_stage2():
                        stage2_wait(c - 2, 0)
                with self._scope("host_merge"):
                    host_merge(c - 1)

    if between_last:
        between()

    def last_merges(wait):
        if self.live_ref is None:
            own_block = (hier and ring_slots == 4 and ws.gathered.dtype != jnp.uint8
                         and verify_shape(self.batch, self.sequence_rows) == (16, 4))
            for c in range(max(count - deferred, 0), count):
                def merge_one(c=c):
                    with self._scope("combine_wait"):
                        wait(c)
                    with self._scope("merge"):
                        merge(c)
                if own_block and c < count - 2:
                    pl.when(jax.lax.axis_index("tp") >= 0)(merge_one)
                else:
                    merge_one()
            return
        for back in range(min(deferred, count), 0, -1):
            @pl.when(live >= back)
            def merge_last(c=live - back):
                with self._scope("combine_wait"):
                    wait(c)
                with self._scope("merge"):
                    merge(c)
        for c in range(1, count):
            @pl.when(c >= live)
            def clear(c=c):
                if column_blocks:
                    ws.merged[:, pl.ds(c * rows, rows), :] = jnp.zeros((LATENT // 128, rows, 128), ws.merged.dtype)
                else:
                    ws.merged[c] = jnp.zeros(ws.merged.shape[1:], ws.merged.dtype)

    if hier:
        with self._scope("host_wait"):
            wait_received(live - 1)
            if self.live_ref is not None:
                pl.when(live >= 2)(lambda: stage2_wait(live - 2, 0))
            elif count >= 2:
                stage2_wait(count - 2, 0)
        with self._scope("host_merge"):
            host_merge(live - 1)
        wait_sent(live - 1)
        last_merges(lambda c: stage2_wait(c, 1))
        stage2_wait(live - 1, 0)
        self._lane_major = False
        return jnp.stack([ws.merged[b // chunk, pl.ds(slots * (b % chunk), self.heads), :]
                          for b in range(batch)])
    final_send_last = (batch == 32 or batch == 24 and self.heads == 6
                       or self.index is not None and verify_shape(batch, self.sequence_rows) == (16, 4)
                       or self._dp2_shape() in _config().dcp_send_wait_last_shapes)

    def tail(merges=None):
        if double_send:  # the loop waited for every chunk's sends but the last two
            pl.when(live >= 2)(lambda: wait_sent(live - 2))
        if not final_send_last:
            wait_sent(live - 1)
        if merges is None:
            last_merges(wait_received)
        else:
            merges()

    def merged_rows(first, size):
        return jnp.stack([ws.merged[(first + b) // chunk, pl.ds(slots * (b % chunk), self.heads), :]
                          for b in range(size)])

    def head_rows(first, size):
        if column_blocks:
            return self.merged_head_rows(first, size)
        merged = merged_rows(first, size)
        return lambda k: merged[:, k]

    # The chunks the loop merged (none when every chunk merges after it).
    loop_merged = max(count - deferred, 0)

    def merge_and_finish_chunks():
        # Each chunk merged after the loop finishes as it merges, while the later chunks' partials cross.
        @pl.loop(loop_merged, count)
        def merge_and_finish(c):
            with self._scope("combine_wait"):
                wait_received(c)
            with self._scope("merge"):
                merge(c)
            for k in range(count):  # a static first row: the caller's BF16 rows take no traced 8-row offset
                pl.when(c == k)(lambda k=k: finish(head_rows(chunk * k, chunk), chunk * k))

    if finish is None:
        tail()
    elif self.live_ref is None and (count <= deferred or batch % FINISH_GROUP_ROWS):
        # A batch short of a finish group: the chunks the loop merged finish chunk by chunk before the tail.
        for k in range(loop_merged):
            finish(head_rows(chunk * k, chunk), chunk * k)
        tail(merge_and_finish_chunks)
    else:
        if deferred < 1 or batch % FINISH_GROUP_ROWS or FINISH_GROUP_ROWS % chunk:
            raise ValueError(f"finish takes whole {chunk}-row chunks merged after the loop in "
                             f"{FINISH_GROUP_ROWS}-row groups of the batch")
        # The groups the loop merged (chunks below live - deferred) finish while the last chunks' partials cross.
        loop_groups = jnp.maximum(live - deferred, 0) * chunk // FINISH_GROUP_ROWS

        @pl.loop(0, batch // FINISH_GROUP_ROWS)
        def finish_group(g):
            pl.when(g == loop_groups)(tail)
            first = pl.multiple_of(g * FINISH_GROUP_ROWS, FINISH_GROUP_ROWS)
            finish(head_rows(first, FINISH_GROUP_ROWS), first)
    if final_send_last:
        # Merges read receive/own/new buffers, leaving the final send free
        # to drain in parallel. Finish it before the next layer can pack.
        wait_sent(live - 1)
    return None if finish is not None or column_blocks else merged_rows(0, batch)


DcpAttention._attend_chunked = _attend_chunked
