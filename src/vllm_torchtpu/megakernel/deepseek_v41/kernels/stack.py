# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One plain decode step of all 40 layers in ONE pallas_call over a host's ranks.

Every rank holds the replicated residual ``[P, 4 * 5120]`` BF16 (``P`` = the
``T`` rows padded to 16) in VMEM for the whole call; each sublayer ends in one
8-rank all-reduce of a ``[T, 5120]`` FP32 partial (``collectives.py``). The call
takes scalar-prefetch operands (rank, token ids, positions, context lengths,
page tables, Engram step inputs), HBM refs for every weight family stacked
over its layers, and returns the greedy tokens (identical on every rank) plus
the step's cache content for the commit kernel (``commit.py``).

Program (``StackSpec.loop``):

* entry: the barrier, the first projection and boundary prefetches, both
  Engram layers' hashes and layer 1's table-row gathers, the embedding rows
  and layer 0's boundary A from the token table (``mhc.first``);
* the layers: boundary A (``mhc.fused``; Engram layers 1 and 14: ``mhc.post``,
  the injection, ``mhc.pre``; layer 20: ``mhc.post``, the stock CED
  publication input ``mhc.publish``, ``mhc.pre``), the attention sublayer,
  boundary B (``mhc.fused``), the MoE sublayer. ``"traced"`` runs one
  ``pl.loop`` over layers 0..39 with the layer kind traced (one copy of each
  sublayer's code); ``"segments"`` follows the layer kinds: L0 and L1 peeled,
  a loop over the ratio-2 groups (source layer 2/8/14 then a loop over its 5
  reuse layers, Engram at 14), L20 peeled, a loop over 21-23, a loop over the
  candidate indexer groups (24/28/32/36 then a loop over 3 reuse layers);
  ``"grouped"`` keeps two copies: a loop over the leaders (L0, L1 and the
  index layers, layer kind traced), each followed by a loop over its reuse
  layers in one shared copy;
* the final collapse with layer 39's FFN post and the model norm
  (``mhc.final``), the vocab-sharded head and the greedy token (``head.Head``).

Weight prefetch (WS-01, WS-07): the attention input chain's rings (Q-A|KV-A
and Q-B) are kernel-lifetime and the next layer's first chunks leave from the
attention tail, before its all-reduce, so they travel during boundary B, the
MoE and the next boundary A; the next layer's router and shared-expert weights
leave after this layer's routed visits into kernel-lifetime slots (to 32
rows; at 64 rows the slots are scoped and filled at the call's start); the one mHC
weight slot takes the next boundary's ``fn`` as soon as the current boundary
has read it; the attention core's first SWA windows (and a reuse layer's kept
records) are issued before the input chain, wo_a / wo_b before the core;
routed experts after routing. :func:`prefetch_plan` lists the schedule.

VMEM (VM-02, VM-04): kernel-lifetime scratch (residual, sublayer rows, gates,
the all-reduce and all-gather inboxes, the mHC slot, the input-chain rings,
the router slot, the Engram windows and SMEM tables) plus one scoped region
per phase (``pl.run_scoped``: embedding, attention, MoE, Engram, head), so
the phase buffers share the same bytes; :func:`vmem_plan` sums the tiled
sizes against the limit minus the compiler's reserve, and :data:`RECIPES`
sets the ring depths per row count.

Sublayers: the attention sublayer (:class:`AttentionSlot`, with the
compressor and indexer inside it) and the MoE sublayer (:class:`MoESlot`).
Each slot's docstring states how it binds its phases into the stack.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from . import (
    attn_core,
    attn_exchange,
    attn_input,
    attn_output,
    attn_sublayer,
    collectives,
    dense,
    engram,
    experts,
    head,
    layered,
    mhc,
    moe,
)
from . import compressor as compress_phase
from . import indexer as index_phase
from .common import add_prefix, round_up, strip_prefix

BF16, F32, FP8, I32, U32 = (
    jnp.bfloat16,
    jnp.float32,
    jnp.float8_e4m3fn,
    jnp.int32,
    jnp.uint32,
)
LANES = 128
LAYERS = 40
HIDDEN = 5120
WIDTH = 4 * HIDDEN
VOCAB = head.VOCAB
Q_LORA = 1280
KV_DIM = 512
HEADS = 8  # query heads of one rank (one o_group)
HEAD_DIM = 512
INDEX_PROJ = 128  # weights_proj [5120, 32] padded to one lane tile
COMPRESSOR_SOURCES = (2, 8, 14, 20)
RATIO2_SOURCES = (2, 8, 14)
# Index-K page rows in the key pool: 33 fields x 1 or 2 parts, padded to
# whole sublane tiles so every page starts on a tile.
KEY_PAGE_ROWS = 72
INDEXER_LAYERS = (2, 8, 14, 20, 24, 28, 32, 36)
CANDIDATE_SOURCE = 20
CONSUMER_LAYERS = (24, 28, 32, 36)  # score inside layer 20's candidate blocks
ENGRAM_LAYERS = (1, 14)
# Per-layer attention parameters of one rank: q_norm (rows 0..9) and kv_norm
# (rows 10..13) weights, this rank's 8 sinks in rows 16..23 (lane-broadcast).
# Attention parameter block rows: q_norm (0..9), kv_norm (10..13), this
# rank's 8 sinks (16..23, lane-broadcast), all 64 sinks (24..87, lane 0; dp8).
ATTN_PARAM_ROWS = 88
ROPE_POSITIONS = 1 << 20  # max_position_embeddings
EMBED_LINES = head.EMBED_LINES
VMEM_LIMIT = 64 << 20
VMEM_RESERVE = 5 << 20  # the compiler's spill area and own scratch (VM-04)
SMEM_LIMIT = 1 << 20
# What :func:`smem_plan` does not see: the compiler's own and the nested
# calls' scopes and the output windows (tens of KiB).
SMEM_RESERVE = 128 << 10
LOOPS = ("traced", "segments", "grouped")
VERIFY_ROWS = 6  # DSpark verify: the bonus token and 5 drafts per request
# Where the Engram rows live: "hbm" ([2, lines, 128] packed rows per rank) or
# "host" (pinned host tiles, engram.HostTableSpec, staged through HBM).
ENGRAM_TABLES = ("hbm", "host")
DSPARK_TARGETS = (37, 38, 39)  # draft features: the inputs of these layers


# -- layer kinds --


def _member(layer, values):
    """``layer in values`` for a Python or traced layer index."""
    if isinstance(layer, int):
        return layer in values
    out = layer == values[0]
    for v in values[1:]:
        out = out | (layer == v)
    return out


def _index_in(layer, values):
    """Position of ``layer`` in ``values`` (0 when absent)."""
    if isinstance(layer, int):
        return values.index(layer) if layer in values else 0
    out = jnp.int32(0)
    for i, v in enumerate(values):
        out = jnp.where(layer == v, jnp.int32(i), out)
    return out


def _lookup(index, table):
    """``table[index]`` for a static int table and a traced scalar index."""
    if list(table) == list(range(len(table))):
        return index
    out = jnp.int32(table[0])
    for i, value in enumerate(table[1:], start=1):
        out = jnp.where(index == i, jnp.int32(value), out)
    return out


def _when(flag, fn) -> None:
    """``fn()`` under ``flag``: a Python bool decides at trace time."""
    if isinstance(flag, (bool, np.bool_)):
        if flag:
            fn()
    else:
        pl.when(flag)(fn)


def _for_static(index, count: int, fn) -> None:
    """``fn(k)`` for the static ``k == index`` (``index`` an int or traced)."""
    if isinstance(index, (int, np.integer)):
        fn(int(index))
        return
    for k in range(count):
        pl.when(index == k)(lambda k=k: fn(k))


class _RemoteCopy:
    """A remote copy that waits for its send and for one peer's copy of the
    same size into this rank (every rank sends the same copies)."""

    def __init__(self, copy):
        self.copy = copy

    def start(self) -> None:
        self.copy.start()

    def wait(self) -> None:
        self.copy.wait_send()
        self.copy.wait_recv()


def _not(flag):
    if isinstance(flag, (bool, np.bool_)):
        return not flag
    return jnp.logical_not(flag)


def _if_else(flag, then_fn, else_fn) -> None:
    if isinstance(flag, (bool, np.bool_)):
        (then_fn if flag else else_fn)()
    else:
        pl.when(flag)(then_fn)
        pl.when(jnp.logical_not(flag))(else_fn)


def attention_kind(layer: int) -> str:
    """The attention form of ``layer``."""
    if layer < 2:
        return "swa"
    if layer < CANDIDATE_SOURCE:
        return "r2_source" if (layer - 2) % 6 == 0 else "r2_reuse"
    if layer == CANDIDATE_SOURCE:
        return "r1_source"
    if layer < 24:
        return "r1_reuse"
    return "r1_consume" if layer % 4 == 0 else "r1_reuse"


# -- the spec --


# Attention forms: "tp8" (every rank its o-group's 8 heads of every row) and
# "dp8" (the attention DP sublayer: q_b TP8, a query all-to-all, the
# 64-head core on each request's owner rank b % 8, an output all-to-all before
# wo_a; KV replicated; the indexer scores the owner's rows). One form per
# index group; the stack builds one form for all groups per recipe.
ATTENTION_MODES = ("tp8", "dp8", "own")
# Full DP ("own"): from this many verify rows every phase but the Engram row
# gathers, the MoE's expert exchange and the head runs on the rank's own
# requests (b % 8), the residual sharded by owner.
FULL_DP_MIN_ROWS = 192
# Full DP: the step tables each rank rebuilds for its own rows and requests
# (``row_request`` keeps the step's request ids: page tables and rings are
# the step's); the rest are read at their step rows.
OWN_SCALARS = (
    "ids",
    "positions",
    "row_request",
    "keep",
    "swa_pages",
    "swa_first",
    "blocks",
    "swa_min",
    "live",
)

DP8_MIN_REQUESTS = {1: 8, 6: 3}
# Plain steps on wide tables (past WIDE_INDEX_COLUMNS) keep tp8 attention, and
# its dcp indexer, below this many requests: they serve contexts past 196K,
# where dcp beats dp8 + dp; from it tp8 + dcp does not fit VMEM.
WIDE_DP8_MIN_REQUESTS = 32
# Verify steps on wide tables: dp8 attention from this many requests, its
# indexer dcp (owner merges) up to WIDE_DCP_DP8_MAX_REQUESTS (where an eighth
# of every request beats each owner scoring its whole contexts), then dp.
WIDE_VERIFY_DP8_MIN_REQUESTS = 3
WIDE_DCP_DP8_MAX_REQUESTS = 4
LONG_CONTEXT = 90 * 1024  # the long-context class of the indexer policy
MOE_AR_SCOPED_ROWS = 192
# From this many rows the residual lives in HBM (each boundary loads and
# stores it) and the Engram windows / inbox and the head inbox are scoped to
# their phases: the step's rows no longer fit VMEM beside the phases.
LARGE_ROWS = 192
# The stock verify buckets (tokens per rank): the mHC mix group follows the
# bucket a rank's verify rows pad to.
VERIFY_BUCKETS = (16, 32, 48)  # dp8 from plain B8 and verify B3
# Index groups: L0-1 (SWA only), then the layers led by each index layer.
GROUP_LEADERS = (0, *INDEXER_LAYERS)

# Per-row-count recipe (largest row count it covers -> defaults): VMEM ring
# depths, the MoE weight prefetch, the attention form per index group.
RECIPES = {
    16: dict(
        qa_depth=6,
        qb_depth=4,
        wo_depth=4,
        moe_prefetch=True,
        loop="segments",
    ),
    32: dict(
        qa_depth=6,
        qb_depth=4,
        wo_depth=3,
        moe_prefetch=True,
        loop="segments",
    ),
    64: dict(
        whole_attention=False,  # one-chunk rings exceed the VMEM limit
        qa_depth=4,
        qb_depth=3,
        wo_depth=2,
        moe_prefetch=True,
        loop="segments",
    ),
}
# Overrides of the plain recipes for tables as wide as the long-context class
# (the VMEM follows the table width): T64 with the MoE prefetch spills past
# the VMEM limit.
LONG_RECIPES = {64: dict(wo_depth=3, moe_prefetch=False)}
# Page tables wider than this many block columns (max model length / 256):
# the indexer's whole-span VMEM buffers (scores, layer 20's block maxima and
# mask) grow with the table. Past WIDE_INDEX_COLUMNS tp8 attention indexes
# dcp (each rank scores an eighth of every request: the other modes score
# whole contexts and lose at long ones) and the dp indexer scores in pieces
# of WIDE_PIECE_RECORDS records through fixed buffers (a piece costs a whole
# top-k whatever its size; plain steps' larger recipes leave room for
# PLAIN_PIECE_RECORDS); past DCP_SPAN_COLUMNS dcp scores in pieces of
# DCP_PIECE_RECORDS too. Every mode and the recipe rings then fit up to 4096
# columns (1M tokens).
WIDE_INDEX_COLUMNS = 768
DCP_SPAN_COLUMNS = 1536
WIDE_PIECE_RECORDS = 147456
PLAIN_PIECE_RECORDS = 114688
DCP_PIECE_RECORDS = 32768
DCP_TEAM_PIECE_RECORDS = 81920
# Verify steps (6 rows per request): the core's bundles hold a request's 6
# rows, so the rings are shallower at the same row count.
VERIFY_RECIPES = {
    6: dict(
        qa_depth=6,
        qb_depth=4,
        wo_depth=3,
        moe_prefetch=True,
        loop="segments",
    ),
    12: dict(
        qa_depth=6,
        qb_depth=4,
        wo_depth=3,
        moe_prefetch=True,
        loop="segments",
    ),
    24: dict(
        whole_attention=False,  # one-chunk rings exceed the VMEM limit
        qa_depth=4,
        qb_depth=3,
        wo_depth=3,
        moe_prefetch=True,
        loop="segments",
    ),
    30: dict(
        qa_depth=4,
        qb_depth=3,
        wo_depth=3,
        moe_prefetch=False,
        loop="segments",
    ),
    # B6 / B7: the MoE weight prefetch fits next to a shallower Q-B ring.
    42: dict(
        # One-chunk rings, or a 4-deep Q-A ring, beside the MoE prefetch exceed
        # the VMEM budget.
        whole_attention=False,
        qa_depth=3,
        qb_depth=2,
        wo_depth=3,
        moe_prefetch=True,
        loop="segments",
    ),
    48: dict(
        qa_depth=4,
        qb_depth=3,
        wo_depth=3,
        moe_prefetch=False,
        loop="segments",
    ),
    # Grouped: the segments program's spills do not fit VMEM at dp8 T96.
    96: dict(
        whole_attention=False,  # one-chunk rings exceed the VMEM limit
        qa_depth=2,
        qb_depth=2,  # 3 deep: the grouped program's spills exceed the limit
        wo_depth=2,
        moe_prefetch=False,
        moe_phase_scoped=True,
        moe_slots=8,  # EP
        loop="grouped",
    ),
    # Full DP (``FULL_DP_MIN_ROWS``): the whole q_a|kv_a, q_b of all heads in
    # 1024 columns ``qb_depth`` deep, wo_b in 256 columns ``wo_depth`` deep.
    192: dict(
        whole_attention=False,
        qa_depth=2,
        qb_depth=4,
        wo_depth=4,
        moe_prefetch=False,
        moe_slots=5,  # EP: 6 slots exceed the VMEM budget
        loop="segments",
    ),
    384: dict(
        whole_attention=False,
        qa_depth=2,
        # 4 deep: with the compiler's spill slots over the VMEM limit.
        qb_depth=3,
        wo_depth=2,  # 4 deep: over the VMEM plan
        moe_prefetch=False,
        loop="segments",
    ),
}
RECORD_PAGES_PER_REQUEST = 8  # default pool size per request and KV source
RING_RECORDS = 8  # ratio-2 ring records per request


def default_algorithm(rows: int) -> str:
    """The shared selection by rows (``collectives.default_algorithm``)."""
    return collectives.default_algorithm(rows)


@dataclasses.dataclass(frozen=True)
class BoundPool:
    """vLLM's shared KV pool, read in place: banks of ``bank_rows`` 512-byte
    rows (int32 [rows, 128], low bank first) with one FP32 scale per row in
    the scale companion's banks. Every block (``block_rows`` rows) holds one
    page of each cache layer sharing it, at a fixed row offset: ``records``
    the compressed records of each KV source (L2, L8, L14, L20), ``keys`` its
    index-K page, ``rings`` the ratio-2 compressor ring of L2, L8, L14 (8
    FP32 records of 8 rows, in the ring group's blocks). SWA pages are the
    128-row units of the same banks (``StackSpec.swa_pages``)."""

    bank_rows: tuple[int, ...]
    block_rows: int
    records: tuple[int, ...]
    keys: tuple[int, ...]
    rings: tuple[int, ...]

    def __post_init__(self):
        sources = len(COMPRESSOR_SOURCES)
        if len(self.records) != sources or len(self.keys) != sources:
            raise ValueError("one record and key offset per KV source")
        if len(self.rings) != len(RATIO2_SOURCES):
            raise ValueError("one ring offset per ratio-2 source")
        for s, offset in enumerate(self.records):
            page = 256 // (1 if s == len(RATIO2_SOURCES) else 2)
            if offset % page or self.block_rows % page:
                raise NotImplementedError("record pages must sit at whole pages")
        if any(k % 8 for k in self.keys) or any(r % 8 for r in self.rings):
            raise NotImplementedError("key pages and rings start on sublane tiles")
        if self.block_rows % (RING_RECORDS * 8) or any(
            n % self.block_rows for n in self.bank_rows
        ):
            raise NotImplementedError("banks hold whole blocks")

    @property
    def units(self) -> tuple[int, ...]:
        """128-row SWA page units per bank."""
        return tuple(n // 128 for n in self.bank_rows)

    def ring_base(self, block: int) -> int:
        """Ring record 0 of a request whose ring group's block is ``block``."""
        return block * self.block_rows // 8


@dataclasses.dataclass(frozen=True)
class StackSpec:
    """One plain decode step at ``rows`` rows (requests, 1..64) on ``ranks``
    ranks; ``layers`` < 40 runs the first layers only (reduced tests)."""

    rows: int
    ranks: int = 8
    group: int = 1  # rows per request: 1 plain decode, 6 DSpark verify
    layers: int = LAYERS
    run_layers: int = 0  # layers run: a prefix of the weights' layers
    # One of LOOPS; "" = the recipe's (segments, the serving loop, except
    # verify T96: traced; a prefix of the layers runs traced).
    loop: str = ""
    experts_layout: str = ""  # "tp" (expert-TP) or "ep" (EP8); default by rows
    experts_split: int = moe.routed.SPLIT  # "tp": ranks an expert is split over
    algorithm: str = ""
    # Ring depths and the shared expert's early copy, 0 / None = by rows
    # (:data:`RECIPES`): deeper rings where VMEM allows.
    qa_depth: int = 0
    qb_depth: int = 0
    wo_depth: int = 0
    moe_prefetch: bool | None = None
    # Routed-expert ring slots (``moe.MoESpec.slots``), 0 = the layout's default.
    moe_slots: int = 0
    # The router and shared expert share VMEM with the routed visits' row
    # buffers (``moe.MoESpec.phase_scoped``); EP gathered visits only.
    moe_phase_scoped: bool | None = None
    # One-chunk attention projections up to 96 rows (None: the recipe's, True).
    whole_attention: bool | None = None
    # The indexer's work split (``indexer.IndexerSpec.mode``): "" = the policy
    # (:data:`INDEX_POLICY`) by attention mode, rows and context class.
    index_mode: str = ""
    # Score columns per piece of the indexer's span (``IndexerSpec.piece_records``;
    # 0: the whole span): wide tables score it in pieces through fixed buffers.
    index_piece_records: int = 0
    # The indexer's page tables kept for the step (``IndexerSpec.step_tables``);
    # None: where they fit SMEM (:attr:`step_tables`).
    index_step_tables: bool | None = None
    # Context class of the step (max context >= 90K); None: from the page
    # table's width (``block_columns``).
    long_context: bool | None = None
    # Full DP: a spec of the rank's own rows inside a step of ``global_rows``
    # rows (:meth:`local_spec`); 0 for the step's own spec.
    global_rows: int = 0
    # Rows from which the residual lives in HBM and the Engram / head inboxes
    # are phase-scoped (lower it to price the HBM residual at smaller T).
    large_rows: int = LARGE_ROWS
    # Attention form of each index group (:data:`GROUP_LEADERS`); the group's
    # indexer scores the rows its attention reads (``indexer_rows``).
    attention_modes: tuple[str, ...] = ()
    interleave: int = 4  # attention core requests per bundle
    head_depth: int = 3
    swa_columns: int = 8  # SWA pages per request in the step's table
    block_columns: int = 64  # compressed-cache blocks per request in the table
    engram_lines: int = 0  # packed Engram table lines per layer and rank
    engram_tables: str = "hbm"  # one of ENGRAM_TABLES
    # Rows of each Engram layer's largest shard (engram.HostTableSpec), host only.
    engram_host_rows: tuple[int, ...] = ()
    vocab: int = VOCAB
    rope_positions: int = ROPE_POSITIONS
    swa_pool_pages: int = 0  # physical SWA pages per layer (default: the window)
    record_rows: int = 0  # physical records per compressed cache
    # Shard index held by each mesh rank (default identity). Sharded weights,
    # experts (the EP owner of expert e is shard e // 48), vocab rows and Engram
    # columns follow the shard; collectives use the mesh rank.
    shard_of_rank: tuple[int, ...] = ()
    # EP expert storage (``experts.ExpertSpec.ep_words`` / ``ep_scale_layout``);
    # serving reads the stock GMM arrays: "u8" words, "blocked" scales.
    expert_words: str = "u32"
    expert_scales: str = "flat"
    # Weight families taken as one operand per layer (``layered.PerLayer``:
    # the serving model's own per-layer arrays, read in place); the routed
    # experts' families only.
    per_layer: tuple[str, ...] = ()
    # The bound vLLM SWA pool: 128-row page units per bank (empty: a stack-owned
    # [layers, pages, 128, 128] pool). Bound, ``swa_pages`` holds every layer's
    # own units ([layers, requests, swa_columns]: each SWA group has its table).
    swa_banks: tuple[int, ...] = ()
    # vLLM's whole pool bound (records, keys, rings and SWA pages read in
    # place); implies ``swa_banks`` = its 128-row units.
    pool: BoundPool | None = None
    # The shared expert's down-input row maximum (``moe.MoESpec.shared_rowmax``):
    # this rank's (the ruling) or every rank's (the stock's, one more gather).
    shared_rowmax: str = "local"
    # Temperature sampling in the head (``head.HeadSpec.sampling``): the
    # ``sample_mode`` scalar and the ``sample_rows`` table operand (full DP:
    # the head's owner-major rows, :meth:`head_row_of_step_row`);
    # ``sample_tests``: the verify rows' acceptance tests (DSpark with real
    # acceptance, ``head.HeadSpec.tests``).
    sampling: bool = False
    sample_tests: bool = False
    vmem_limit: int = VMEM_LIMIT
    reserve: int = VMEM_RESERVE

    def __post_init__(self):
        if self.group not in (1, VERIFY_ROWS):
            raise ValueError(f"group must be 1 (plain) or {VERIFY_ROWS} (verify)")
        if self.rows % self.group or not 1 <= self.requests <= 64:
            raise ValueError("rows must be 1..64 requests of `group` rows")
        if self.loop not in ("", *LOOPS):
            raise ValueError(f"loop must be one of {LOOPS}")
        if self.sampling and self.global_rows:
            raise NotImplementedError("sampling runs on a step's own rows")
        if self.sample_tests and not (self.sampling and self.group > 1):
            raise ValueError("acceptance tests are a sampling verify step's")
        if self.engram_tables not in ENGRAM_TABLES:
            raise ValueError(f"engram_tables must be one of {ENGRAM_TABLES}")
        if self.engram_tables == "host" and len(self.engram_host_rows) != 2:
            raise ValueError("host Engram tables need engram_host_rows per layer")
        if not 2 <= self.layers <= LAYERS:
            raise ValueError("layers must be in 2..40")
        if not self.run_layers:
            object.__setattr__(self, "run_layers", self.layers)
        if not 2 <= self.run_layers <= self.layers:
            raise ValueError("run_layers must be in 2..layers")
        if self.loop in ("segments", "grouped") and self.run_layers != LAYERS:
            raise ValueError(f"the {self.loop} program covers all 40 layers")
        if not self.loop and self.run_layers != LAYERS:
            object.__setattr__(self, "loop", "traced")
        if not self.experts_layout:
            layout = moe.default_layout(self.rows)
            object.__setattr__(self, "experts_layout", layout)
        if not self.algorithm:
            object.__setattr__(self, "algorithm", default_algorithm(self.rows))
        if self.vocab % self.ranks:
            raise ValueError("vocab must split over the ranks")
        if not self.shard_of_rank:
            object.__setattr__(self, "shard_of_rank", tuple(range(self.ranks)))
        if sorted(self.shard_of_rank) != list(range(self.ranks)):
            raise ValueError("shard_of_rank must be a permutation of the ranks")
        recipes = VERIFY_RECIPES if self.group > 1 else RECIPES
        step_rows = self.global_rows or self.rows
        fits = [r for r in recipes if r >= step_rows]
        if not fits:
            raise NotImplementedError(f"no VMEM recipe for {self.rows} rows")
        if self.long_context is None:
            long = (self.block_columns - 2) * 256 >= LONG_CONTEXT
            object.__setattr__(self, "long_context", long)
        recipe = recipes[min(fits)]
        # By the tables' width, not the step's context class (an engine's
        # short steps run on tables as wide as its max model length).
        wide = (self.block_columns - 2) * 256 >= LONG_CONTEXT
        if wide and self.group == 1:
            recipe = {**recipe, **LONG_RECIPES.get(min(fits), {})}
        for name, value in recipe.items():
            if name == "moe_slots" and self.experts_layout == "tp":
                continue  # the ring depths are the EP chunks'
            current = getattr(self, name)
            # An explicit False is a set value (False == 0).
            if current is not False and current in (0, None, (), ""):
                object.__setattr__(self, name, value)
        if not self.loop:
            object.__setattr__(self, "loop", "traced")
        if self.whole_attention is None:
            object.__setattr__(self, "whole_attention", True)
        if not self.attention_modes:
            least = DP8_MIN_REQUESTS[self.group]
            if self.block_columns > WIDE_INDEX_COLUMNS:
                least = (
                    WIDE_DP8_MIN_REQUESTS
                    if self.group == 1
                    else WIDE_VERIFY_DP8_MIN_REQUESTS
                )
            dp = self.requests >= least
            mode = "dp8" if dp else "tp8"
            if self.global_rows or (self.verify and self.rows >= FULL_DP_MIN_ROWS):
                mode = "own"
            object.__setattr__(self, "attention_modes", (mode,) * len(GROUP_LEADERS))
        if not self.index_mode:
            object.__setattr__(self, "index_mode", self._index_policy())
        whole = WIDE_INDEX_COLUMNS
        piece = WIDE_PIECE_RECORDS if self.verify else PLAIN_PIECE_RECORDS
        if self.index_mode == "dcp":
            whole, piece = DCP_SPAN_COLUMNS, DCP_PIECE_RECORDS
            if self.index_span < self.ranks:
                whole = DCP_SPAN_COLUMNS * self.index_span // self.ranks
                piece = DCP_TEAM_PIECE_RECORDS
        if not self.index_piece_records and self.block_columns > whole:
            object.__setattr__(self, "index_piece_records", piece)
        if self.index_mode == "dcp" and self.verify and self.requests > 1:
            # dcp's inboxes leave one-chunk rings room for one request only.
            object.__setattr__(self, "whole_attention", False)
        modes = self.attention_modes
        if len(modes) != len(GROUP_LEADERS) or set(modes) - set(ATTENTION_MODES):
            raise ValueError(
                f"one of {ATTENTION_MODES} per index group {GROUP_LEADERS}"
            )
        if len(set(modes)) > 1:
            raise NotImplementedError("one attention mode for every index group")
        # The core reads the indexer's ids row by row in its own order: owner
        # order under dp8 attention, which the dp indexer and the dcp owner
        # merges publish; step order under tp8, which every mode but dp does.
        # dcp's owner merges need one request per 8-row group (verify rows).
        owner_order = ("dp", "dcp") if 8 // self.group == 1 else ("dp",)
        if modes[0] == "dp8" and self.index_mode not in owner_order:
            raise ValueError(
                f"dp8 attention cannot read the {self.index_mode} indexer's ids "
                "(dp8 needs owner order: dp, or verify rows' dcp owner merges)"
            )
        if modes[0] == "tp8" and self.index_mode == "dp":
            raise ValueError("tp8 attention reads step order: any mode but dp")
        if self.pool is not None:
            if self.swa_banks not in ((), self.pool.units):
                raise ValueError("a bound pool's SWA units are its banks' units")
            object.__setattr__(self, "swa_banks", self.pool.units)
        if not self.swa_pool_pages:
            pages = 1 + self.requests * self.swa_columns
            object.__setattr__(self, "swa_pool_pages", pages)
        if not self.record_rows:
            pages = 1 + RECORD_PAGES_PER_REQUEST * self.requests
            object.__setattr__(self, "record_rows", pages * 256)
        experts_only = {n for n in self.weight_shapes() if n.startswith("x_")}
        if set(self.per_layer) - experts_only:
            raise ValueError(f"per_layer takes routed-expert families: {experts_only}")

    @staticmethod
    def index_group(layer: int) -> int:
        """Position of ``layer``'s index group in :data:`GROUP_LEADERS`."""
        return max(i for i, lead in enumerate(GROUP_LEADERS) if lead <= layer)

    def attention_mode(self, layer: int) -> str:
        return self.attention_modes[self.index_group(layer)]

    def _index_policy(self) -> str:
        """The indexer's work split: dp under dp8 (verify
        steps of up to WIDE_DCP_DP8_MAX_REQUESTS on tables wider than
        :data:`WIDE_INDEX_COLUMNS`: dcp with owner merges); under tp8 one
        request replicated (verify at long context: dcp), more requests rows;
        full DP: replicated over the rank's own rows; tp8 on wide tables: dcp."""
        if self.attention_modes[0] == "own":
            return "replicated"
        if self.attention_modes[0] == "dp8":
            wide = self.verify and self.block_columns > WIDE_INDEX_COLUMNS
            if wide and self.requests <= WIDE_DCP_DP8_MAX_REQUESTS:
                return "dcp"
            return "dp"
        if self.block_columns > WIDE_INDEX_COLUMNS:
            return "dcp"
        if self.requests == 1:
            return "dcp" if self.verify and self.long_context else "replicated"
        return "rows"

    @property
    def index_span(self) -> int:
        """dcp: ranks sharing each request's pages (``IndexerSpec.dcp_span``):
        at verify steps the ranks the step's requests leave each (a power of
        two), else all."""
        if self.index_mode != "dcp" or not self.verify:
            return self.ranks
        groups = -(-self.requests // (8 // self.group))
        return max(1, self.ranks >> (groups - 1).bit_length())

    @property
    def large(self) -> bool:
        """HBM residual and phase-scoped Engram / head inboxes (T >= 192)."""
        return self.rows >= self.large_rows

    @property
    def dp(self) -> bool:
        """Attention DP (one mode for all groups)."""
        return self.attention_modes[0] == "dp8"

    @property
    def own(self) -> bool:
        """Full DP: the rank's own requests end to end."""
        return self.attention_modes[0] == "own"

    def local_spec(self) -> StackSpec:
        """Full DP: the spec of this rank's own rows, the step's recipe and
        pools. Rank ``r`` owns the requests ``r * B/8 ..`` (one contiguous
        block of step rows: one copy per handoff and peer, aligned row
        picks); balancing the requests over the ranks is the batch order's."""
        if not self.own or self.global_rows:
            raise ValueError("local_spec is the full-DP view of a step's spec")
        if self.requests % self.ranks or self.rows // self.ranks % 8:
            raise NotImplementedError(
                "full DP needs whole requests and whole sublane tiles per rank"
            )
        return dataclasses.replace(
            self,
            rows=self.rows // self.ranks,
            global_rows=self.rows,
            index_mode="replicated",
            index_step_tables=self.step_tables,
            # The head (the step spec's) samples the owners' gathered rows.
            sampling=False,
            sample_tests=False,
        )

    @property
    def row_spec(self) -> StackSpec:
        """The spec of this rank's rows: the step's, or (full DP) its own."""
        return self.local_spec() if self.own and not self.global_rows else self

    @property
    def hbm_residual(self) -> bool:
        """The residual in HBM between boundaries (large T, not full DP: its
        residual holds the rank's own rows)."""
        return self.large and not self.own

    @property
    def mhc_deferred(self) -> bool:
        """The boundaries' mix gates (read by the next boundary) run while the
        sublayer's all-reduce is in flight instead of before the sublayer."""
        return not (self.large or self.own)

    @property
    def mhc_param_slots(self) -> int:
        """Deferred gates read their parameters after the next boundary's have
        been issued: the slots alternate."""
        return 2 if self.mhc_deferred else 1

    @property
    def exchange(self) -> attn_exchange.ExchangeSpec:
        return attn_exchange.ExchangeSpec(self.requests, self.group, self.ranks)

    @property
    def core_rows(self) -> int:
        """Rows of this rank's core: every row (tp8) or the owned rows (dp8)."""
        return self.exchange.rows if self.dp else self.rows

    @property
    def index_rows(self) -> int:
        """Rows the indexer scores per rank: the step's padded rows
        (replicated, dcp) or the busiest rank's owned rows padded to 8 (dp,
        rows)."""
        if self.index_mode in ("dp", "rows"):
            return round_up(self.exchange.rows, 8)
        return self.padded

    @property
    def index_out_rows(self) -> int:
        """Rows of the indexer's ids on this rank (the core's ``lanes``): the
        owned rows (dp8: dp, or dcp's owner merges) or every step row."""
        if self.dp:
            return round_up(self.exchange.rows, 8)
        return self.padded

    def head_row_of_step_row(self) -> np.ndarray:
        """The head's row of each step row: the step row itself, or (full DP)
        its place in the owners' gathered rows (owner ``r``'s rows ``r * O ..``
        at ``r * owned_p ..``)."""
        rows = np.arange(self.rows)
        if not self.own:
            return rows
        owned = self.rows // self.ranks
        owned_p = self.moe.owner_rows_spec.owned_p
        return rows // owned * owned_p + rows % owned

    def owner_row(self, i: int, rank):
        """(step row, valid) of owner row ``i`` of ``rank`` (traced)."""
        g = self.group
        request = (i // g) * self.ranks + rank
        return request * g + i % g, request < self.requests

    def indexer_rows(self, layer: int) -> str:
        """Rows the indexer of ``layer``'s group scores: "all" (tp8) or the
        requests this rank owns ("owned", dp8)."""
        return "all" if self.attention_mode(layer) == "tp8" else "owned"

    @property
    def rank_of_shard(self) -> tuple[int, ...]:
        inverse = [0] * self.ranks
        for rank, shard in enumerate(self.shard_of_rank):
            inverse[shard] = rank
        return tuple(inverse)

    @property
    def requests(self) -> int:
        return self.rows // self.group

    @property
    def rows_dtype(self):
        """Storage of the sublayer output rows (``sub_out``)."""
        return BF16 if self.rows == self.padded else F32

    @property
    def verify(self) -> bool:
        return self.group > 1

    # geometry
    @property
    def padded(self) -> int:
        """Rows of every activation buffer: whole BF16 tiles (16)."""
        return round_up(self.rows, 16)

    @property
    def lanes(self) -> int:
        return round_up(self.padded, LANES)

    # phase specs
    @property
    def mhc(self) -> mhc.MhcSpec:
        """Verify rows mix in the stock call's group: per rank ceil(B / 8)
        requests of 6 rows, padded to a verify bucket (B32: 32)."""
        if not self.verify:
            return mhc.MhcSpec(self.rows)
        per_rank = -(-self.requests // self.ranks) * self.group
        if self.global_rows:  # the rank's own rows are the stock call's
            per_rank = self.rows
        bucket = next((b for b in VERIFY_BUCKETS if b >= per_rank), per_rank)
        return mhc.MhcSpec(self.rows, group=mhc.stock_group(round_up(bucket, 16)))

    @property
    def embedding(self) -> head.EmbeddingSpec:
        return head.EmbeddingSpec(self.rows)

    @property
    def engram(self) -> engram.EngramSpec:
        return engram.EngramSpec(
            rows=self.rows,
            requests=self.requests,
            ranks=self.ranks,
            shard_of_rank=self.shard_of_rank,
            # The kv projection in five parts on one ring: the same bits as the
            # whole product, as fast, less VMEM at every T.
            kv_chunked=True,
            # Full DP projects other rows on every rank (``row_spec``); the
            # gate inbox grows with the rows (past 32 the expert-TP MoE scope
            # leaves it no VMEM).
            copy_parallel=self.padded <= 32
            and not self.own
            and self.ranks % engram.HC == 0,
        )

    @property
    def engram_host(self) -> engram.HostTableSpec | None:
        if self.engram_tables != "host":
            return None
        return engram.HostTableSpec(self.engram_host_rows)

    @property
    def head(self) -> head.HeadSpec:
        """Full DP: on the owners' gathered rows, owner-major and padded."""
        rows = self.moe.owner_rows_spec.rows if self.own else self.rows
        return head.HeadSpec(
            rows=rows,
            ranks=self.ranks,
            vocab=self.vocab,
            depth=self.head_depth,
            sampling=self.sampling,
            tests=self.sample_tests,
        )

    def _dense(self, k, n, quant, chunk, depth) -> dense.DenseSpec:
        return dense.DenseSpec(
            rows=self.padded, k=k, n=n, quant=quant, chunk_columns=chunk, depth=depth
        )

    @property
    def whole_projections(self) -> bool:
        """Up to 96 rows each attention projection streams as one chunk
        (``attn_sublayer.SublayerSpec.whole_projections``) unless the recipe
        keeps the chunked rings for VMEM (``whole_attention=False``)."""
        return self.padded <= attn_sublayer.LARGE and bool(self.whole_attention)

    @property
    def attn_input(self) -> attn_input.InputSpec:
        if self.own:  # q_b of all 64 heads streams in 1024 columns
            return attn_input.InputSpec(
                rows=self.padded,
                heads=HEADS * self.ranks,
                qa_chunk=Q_LORA + KV_DIM,
                qb_chunk=1024,
                qb_depth=self.qb_depth,
            )
        if self.whole_projections:
            return attn_input.InputSpec(
                rows=self.padded,
                heads=HEADS,
                qa_chunk=Q_LORA + KV_DIM,
                qb_chunk=HEADS * HEAD_DIM,
            )
        return attn_input.InputSpec(
            rows=self.padded,
            heads=HEADS,
            qa_depth=self.qa_depth,
            qb_depth=self.qb_depth,
        )

    @property
    def attn_output(self) -> attn_output.OutputSpec | attn_output.OwnerOutputSpec:
        if self.own:  # the stock TP1 projection, no all-reduce
            return attn_output.OwnerOutputSpec(
                rows=self.padded, live=self.rows, wo_b_depth=self.wo_depth
            )
        if self.whole_projections:
            return attn_output.OutputSpec(
                rows=self.padded,
                live=self.rows,
                ranks=self.ranks,
                algorithm=self.algorithm,
                wo_a_chunk=attn_output.O_LORA,
                wo_b_chunk=HIDDEN,
            )
        return attn_output.OutputSpec(
            rows=self.padded,
            live=self.rows,
            ranks=self.ranks,
            algorithm=self.algorithm,
            wo_a_depth=self.wo_depth,
            wo_b_depth=self.wo_depth,
        )

    @property
    def moe(self) -> moe.MoESpec:
        identity = self.shard_of_rank == tuple(range(self.ranks))
        return moe.MoESpec(
            rows=self.global_rows or self.rows,
            layout=self.experts_layout,
            split=self.experts_split,
            ranks=self.ranks,
            algorithm=self.algorithm,
            shard_of_rank=() if identity else self.shard_of_rank,
            ep_words=self.expert_words,
            ep_scale_layout=self.expert_scales,
            # One whole all-reduce on the visits' dead buffers from 192 rows;
            # full DP: owner rows in, owner rows out.
            ar_scoped=self.rows >= MOE_AR_SCOPED_ROWS and not self.own,
            owned=self.own,
            shared_rowmax=self.shared_rowmax,
            slots=self.moe_slots,
            phase_scoped=bool(self.moe_phase_scoped),
        )

    # index phases (compressor and indexer)
    def index_records(self, ratio: int) -> int:
        """Score columns of the indexer: the table's records, whole top-k
        blocks."""
        records = self.block_columns * 256 // ratio
        return round_up(records, index_phase.topk.N_ALIGN)

    def compressor_spec(self, ratio: int) -> compress_phase.CompressorSpec:
        return compress_phase.CompressorSpec(
            rows=self.padded, ratio=ratio, ring_words=self.pool is not None
        )

    def indexer_spec(self, kind: str) -> index_phase.IndexerSpec:
        """``kind`` "dense" (L2/8/14), "publish" (L20), "consume" (L24-36)."""
        ratio = 2 if kind == "dense" else 1
        return index_phase.IndexerSpec(
            rows=self.index_rows,
            rows_per_request=self.group,
            ratio=ratio,
            kind=kind,
            max_records=self.index_records(ratio),
            page_size=256 // ratio,
            # 64 page DMAs in flight already reach the issue rate; half the
            # 128-slot ring keeps 128K in the VMEM plan.
            page_slots=64,
            mode=self.index_mode,
            ranks=self.ranks,
            step_rows=self.padded if self.index_mode in ("dp", "rows") else None,
            owner_ids=self.index_mode == "dcp" and self.dp,
            dcp_span=self.index_span if self.index_mode == "dcp" else 0,
            piece_records=self.index_piece_records,
            live_requests=self.requests
            if self.index_mode in ("replicated", "dcp")
            else 0,
            step_tables=self.step_tables,
            candidate_slots=1,  # layer 20 runs once per call
        )

    @functools.cached_property
    def step_tables(self) -> bool:
        """Whether the indexer's page tables are kept for the step: where the
        op with them fits SMEM (:func:`smem_plan`), else each index layer
        fills its own."""
        if self.index_step_tables is not None:
            return self.index_step_tables
        kept = dataclasses.replace(self, index_step_tables=True)
        return smem_plan(kept) <= SMEM_LIMIT - SMEM_RESERVE

    @property
    def index_wq_b(self) -> dense.DenseSpec:
        """The indexer's wq_b in Q-B's ring shape: it streams on Q-B's ring
        (free between the input chain and the next layer's prefetch)."""
        qb = self.attn_input.qb
        return dense.DenseSpec(
            rows=self.index_rows,
            k=Q_LORA,
            n=32 * 128,
            quant="divide",
            chunk_columns=qb.chunk_columns,
            depth=qb.depth,
        )

    def index_pages(self, ratio: int) -> int:
        """Columns of the indexer's page table of ``ratio``."""
        return self.indexer_spec("dense" if ratio == 2 else "consume").max_pages

    @property
    def experts(self) -> experts.ExpertSpec:
        return self.moe.expert_spec

    @property
    def all_reduce(self) -> collectives.AllReduceSpec:
        """The stack's two-slot inbox: both sublayers' all-reduces of all T
        rows, or (MoE on its own buffers from 192 rows) the attention's row
        tiles."""
        if self.own:
            raise ValueError("full DP has no stack all-reduce")
        if self.moe.ar_scoped:
            out = self.attn_output
            assert isinstance(out, attn_output.OutputSpec)
            return out.all_reduce
        return collectives.AllReduceSpec.for_rows(
            self.rows, HIDDEN, self.ranks, algorithm=self.algorithm
        )

    # operands
    def scalar_shapes(self) -> dict[str, tuple[int, ...]]:
        """Scalar-prefetch operands (SMEM, int32), in call order."""
        p, b = self.padded, self.requests
        out: dict[str, tuple[int, ...]] = {
            "rank": (1,),
            "ids": (p,),
            "positions": (p,),
            "lengths": (p,),
            "swa_pages": (
                (self.layers if self.swa_banks else 1) * b * self.swa_columns,
            ),
            "swa_first": (b,),
            "blocks": (b * self.block_columns,),
            "row_request": (p,),
            "chunk_start": (b,),
            "prior": (3 * b,),
            "keep": (p,),
            "engram_consts": (64,),
            "live": (1,),
            "swa_min": (b,),
            # Each request's first record in the ratio-2 ring pool (8 rows).
            "ring_base": (b,),
        }
        if self.sampling:  # 1: a row of the step samples (else the greedy loop)
            out["sample_mode"] = (1,)
        return out

    def cache_shapes(self) -> dict[str, tuple[tuple[int, ...], Any]]:
        """Read-only pools (replicated KV) and the indexer's page tables;
        sampling: then the head's per-row table (``sampling.row_table``)."""
        shapes = self._pool_shapes()
        if self.sampling:
            shapes["sample_rows"] = ((self.head.padded_rows, LANES), I32)
        return shapes

    def _pool_shapes(self) -> dict[str, tuple[tuple[int, ...], Any]]:
        sources = len(COMPRESSOR_SOURCES)
        pages = self.record_rows // 256
        rows = 2 * 64
        tables = {
            "index_pages_r2": ((self.index_slots, self.index_pages(2)), I32),
            "index_pages_r1": ((self.index_slots, self.index_pages(1)), I32),
        }
        if self.pool is not None:
            # The banks (SWA pages, records, keys, rings) and the scale
            # companion's banks.
            out: dict[str, tuple[tuple[int, ...], Any]] = {}
            for k, n in enumerate(self.pool.bank_rows):
                out[f"pool_bank{k}"] = ((n, LANES), I32)
                out[f"scale_bank{k}"] = ((n,), F32)
            return out | tables
        swa: dict[str, tuple[tuple[int, ...], Any]] = (
            {
                f"swa_bank{k}": ((n, rows, LANES), I32)
                for k, n in enumerate(self.swa_banks)
            }
            if self.swa_banks
            else {"swa_pool": ((self.layers, self.swa_pool_pages, rows, LANES), I32)}
        )
        return (
            swa
            | {
                "record_pool": ((sources, self.record_rows, LANES), I32),
                "record_scale_pool": ((sources, self.record_rows), F32),
                "index_key_pool": ((sources, pages * KEY_PAGE_ROWS, LANES), I32),
                # Ratio-2 compressor rings: request b's ring row r is record
                # ring_base[b] + r, 8 rows of 128 FP32 ([kv | score]).
                "ring_pool": ((3, self.requests * 64, LANES), F32),
            }
            | tables
        )  # page ids of each request's compressed blocks (the
        # ``blocks`` table, padded to the indexer's pages; one row per
        # indexer request slot)

    @property
    def index_slots(self) -> int:
        """Rows of the indexer's page tables: one per request slot of the
        step's padded rows (the indexer looks rows up by request id)."""
        return self.padded // self.group

    def weight_shapes(self) -> dict[str, tuple[tuple[int, ...], Any, bool]]:
        """Per-rank HBM weights: name -> (shape, dtype, sharded). ``sharded``
        families differ by rank; the rest are the same array on every rank."""
        n = self.layers
        ai, ao = self.attn_input, self.attn_output
        lines = self.engram_lines or 1
        wq_b = self.index_wq_b
        # Full DP: q_b of all heads and the whole wo_a / wo_b on every rank
        # (``attn_output.pack_owner_layer``: wo_a group g of layer l at 8 l + g).
        full = self.own
        groups = attn_output.GROUPS if full else 1
        out = {
            "embed": ((self.vocab * EMBED_LINES, LANES), U32, False),
            # Whole sublane tiles (extra rows unused): no relayout per call.
            "first_table": (
                (round_up((self.vocab + 3) // 4 + 1, 8), LANES),
                F32,
                False,
            ),
            "mhc_fn": ((2 * n, WIDTH, LANES), BF16, False),
            "mhc_params": ((2 * n + 1, mhc.PARAM_ROWS, LANES), F32, False),
            "attn_params": ((n, ATTN_PARAM_ROWS, LANES), F32, True),
            "rope_pairs": ((2, self.rope_positions // 2, LANES), F32, False),
            "qa_w": (ai.qa.weight_shape(n), FP8, False),
            "qa_s": (ai.qa.scale_shape(n), F32, False),
            "qb_w": (ai.qb.weight_shape(n), FP8, not full),
            "qb_s": (ai.qb.scale_shape(n), F32, not full),
            "wa_w": (ao.wo_a.weight_shape(groups * n), FP8, not full),
            "wa_s": (ao.wo_a.scale_shape(groups * n), F32, not full),
            "wb_w": (ao.wo_b.weight_shape(n), FP8, not full),
            "wb_s": (ao.wo_b.scale_shape(n), F32, not full),
            "idx_w": (wq_b.weight_shape(len(INDEXER_LAYERS)), FP8, False),
            "idx_s": (wq_b.scale_shape(len(INDEXER_LAYERS)), F32, False),
            "idx_proj": ((len(INDEXER_LAYERS), HIDDEN, INDEX_PROJ), BF16, False),
        }
        for ratio, layers in ((2, len(RATIO2_SOURCES)), (1, 1)):
            c = self.compressor_spec(ratio)
            out |= {
                f"comp_w{ratio}": (c.weight_shape(layers), BF16, False),
                f"comp_norms{ratio}": ((layers, 16, compress_phase.DIM), BF16, False),
                f"comp_wk{ratio}": (
                    (layers, compress_phase.DIM, compress_phase.INDEX_DIM),
                    BF16,
                    False,
                ),
            }
        for name, (shape, dtype) in self.moe.shapes(n).items():
            out[name] = (shape, dtype, not name.startswith("router"))
        wkv = self.engram.wkv
        host = self.engram_host
        table = (host.shape if host else (2, lines, LANES), I32, True)
        out |= {
            "engram_table": table,
            "engram_wkv": (wkv.weight_shape(2), FP8, False),
            "engram_wkv_s": (wkv.scale_shape(2), F32, False),
            "engram_qk": ((2, 2 * mhc.HC, HIDDEN), F32, False),
            "token_map": ((engram.token_map_lines(self.vocab), LANES), I32, False),
            "lm_head": ((self.vocab // self.ranks, HIDDEN), BF16, True),
        }
        return out

    def output_shapes(self) -> dict[str, tuple[tuple[int, ...], Any, str]]:
        """Outputs: name -> (shape, dtype, memory space). Full DP: the
        commit's handoffs and the draft features hold every row (each rank's
        own rows reach every rank at the step's end); the stack-owned HBM
        scratch and the debug snapshots are the rank's own rows'."""
        p, n = self.padded, self.layers
        rs = self.row_spec
        return (
            {
                "tokens": ((p, LANES), I32, "vmem"),
                "swa_rows": ((n, p, KV_DIM), BF16, "hbm"),
                "mapped": ((p,), I32, "smem"),
                "records": ((len(COMPRESSOR_SOURCES), p, LANES), I32, "hbm"),
                "record_scales": ((len(COMPRESSOR_SOURCES), p, LANES), F32, "hbm"),
                "index_keys": ((len(COMPRESSOR_SOURCES), p, LANES), I32, "hbm"),
                # Ratio-2 ring rows in the ring pool's form: row t's 1024 FP32
                # ([kv | score]) in rows 8 t .. 8 t + 7.
                "ring_rows": ((3, 8 * p, LANES), F32, "hbm"),
                # Stack-owned HBM scratch: layer 20's candidate mask.
                "index_mask": (rs.index_mask_shape, I32, "hbm"),
                # Stack-owned HBM scratch: an index group's gathered records.
                "kept_words": ((rs.core_rows, attn_core.TOPK, LANES), I32, "hbm"),
                "kept_scales": ((rs.core_rows, 1, attn_core.TOPK), F32, "hbm"),
            }
            | (self.own_handoff_shapes() if self.own else {})
            | (
                # Host Engram: both layers' host tiles land here (HBM).
                {"engram_staging": (self.engram.staging_shape, I32, "any")}
                if self.engram_host
                else {}
            )
            | (
                {"residual_hbm": ((self.padded, WIDTH), BF16, "hbm")}
                if self.hbm_residual
                else {}
            )
            | (self.dspark_shapes() if self.verify else {})
        )

    def own_handoff_shapes(self) -> dict[str, tuple[tuple[int, ...], Any, str]]:
        """Full DP: the rank's own rows of each handoff (HBM scratch, ``own_``
        + the handoff's name), copied to every rank's handoff at the end."""
        rs, outs = self.row_spec, {}
        whole: dict[str, tuple[tuple[int, ...], Any]] = {
            "swa_rows": ((self.layers, self.padded, KV_DIM), BF16),
            "records": ((len(COMPRESSOR_SOURCES), self.padded, LANES), I32),
            "record_scales": ((len(COMPRESSOR_SOURCES), self.padded, LANES), F32),
            "index_keys": ((len(COMPRESSOR_SOURCES), self.padded, LANES), I32),
            "ring_rows": ((3, 8 * self.padded, LANES), F32),
        }
        if self.verify:
            whole["draft_features"] = (
                (self.padded, len(DSPARK_TARGETS) * HIDDEN),
                BF16,
            )
        for name, (shape, dtype) in whole.items():
            axis = 0 if name == "draft_features" else 1
            rows = list(shape)
            rows[axis] = rows[axis] // self.padded * rs.padded
            outs["own_" + name] = (tuple(rows), dtype, "hbm")
        return outs

    @property
    def index_mask_shape(self) -> tuple[int, ...]:
        publish = self.indexer_spec("publish")
        return (publish.groups, publish.mask_rows, LANES)

    def dspark_shapes(self) -> dict[str, tuple[tuple[int, ...], Any, str]]:
        """Verify-step outputs for the DSpark draft: the stock
        ``_residual_mean`` of the residual after the post of boundary A at
        layers 37, 38, 39 ([P, 3 * 5120], layer-major), every row's greedy
        target id and each request's first verify position (SMEM)."""
        p = self.padded
        return {
            "draft_features": ((p, len(DSPARK_TARGETS) * HIDDEN), BF16, "hbm"),
            "target_ids": ((p,), I32, "smem"),
            "first_positions": ((self.requests,), I32, "smem"),
        }

    # scratch
    def persistent_scratch(self) -> dict[str, Any]:
        """Kernel-lifetime scratch; the per-row buffers hold the rank's rows
        (:attr:`row_spec`)."""
        rs = self.row_spec
        p = rs.padded
        mh = rs.mhc
        refs: dict[str, Any] = {
            "value": pltpu.VMEM((p, HIDDEN), BF16),
            # Sublayer outputs (BF16 values; FP32 storage when T is not whole
            # 16-row tiles, since 32-bit rows store one at a time; rows past
            # T stay zero).
            "sub_out": pltpu.VMEM((p, HIDDEN), rs.rows_dtype),
            "swa_stage": pltpu.VMEM((2, p, KV_DIM), BF16),
            "swa_sem": pltpu.SemaphoreType.DMA((2,)),
        }
        if self.own:
            # The rank's own step tables (SMEM, the scalar operands' names).
            refs |= {
                "own_s_" + k: pltpu.SMEM(shape, I32)
                for k, shape in rs.scalar_shapes().items()
                if k in OWN_SCALARS
            }
            # The handoff copies to every rank (by handoff, local / remote).
            kinds = len(self.own_handoff_shapes())
            refs |= {
                "xo_local_sem": pltpu.SemaphoreType.DMA((kinds,)),
                "xo_send_sem": pltpu.SemaphoreType.DMA((kinds,)),
                "xo_recv_sem": pltpu.SemaphoreType.DMA((kinds,)),
            }
        elif self.rows < p:  # the all-reduce writes exactly T rows
            refs["ar_out"] = pltpu.VMEM((self.rows, HIDDEN), F32)
        refs |= add_prefix(mh.scratch(), "mhc_")
        refs |= add_prefix(mh.weight_scratch(1, self.mhc_param_slots), "mhc_")
        refs |= mh.gate_scratch()
        if not self.own:
            refs |= add_prefix(self.all_reduce.scratch(), "ar_")
        refs |= AttentionSlot.persistent(rs)
        refs |= add_prefix(MoESlot.persistent(self), "moe_")
        refs |= add_prefix(EngramSlot.persistent(self), "eg_")
        if not self.hbm_residual:
            refs["residual"] = pltpu.VMEM((p, WIDTH), BF16)
        if not self.large:
            refs |= add_prefix(
                {f"ag_{k}": v for k, v in self.head.gather_spec.scratch().items()},
                "hd_",
            )
        return refs

    def residual_scope(self) -> dict[str, Any]:
        """Large T: the residual's VMEM copy while a boundary runs."""
        return {
            "residual": pltpu.VMEM((self.padded, WIDTH), BF16),
            "residual_sem": pltpu.SemaphoreType.DMA((1,)),
        }

    def scoped_scratch(self) -> dict[str, dict[str, Any]]:
        """Per-phase scoped regions (``pl.run_scoped``)."""
        rs = self.row_spec
        p, lanes = rs.padded, rs.lanes
        embed = dict(rs.embedding.scratch())
        embed["embedded"] = pltpu.VMEM((p, HIDDEN), BF16)
        embed["first_rows"] = pltpu.VMEM((lanes, LANES), F32)
        head_refs = {k: v for k, v in self.head.scratch().items() if "ag_" not in k}
        if self.large:  # the head's all-gather inbox lives in its scope
            head_refs |= {
                f"ag_{k}": v for k, v in self.head.gather_spec.scratch().items()
            }
        if self.own:  # the owners' final rows, gathered (owner-major)
            own = self.moe.owner_rows_spec
            head_refs |= add_prefix(own.ag_buffers(), "own_")
            head_refs["hidden"] = pltpu.VMEM((own.rows, HIDDEN), BF16)
            if rs.rows < rs.padded:  # tokens of the padded owner blocks
                head_refs["own_tokens"] = pltpu.VMEM((own.rows, LANES), I32)
        # Full DP: Q-A|KV-A's ring spans boundary A and the attention.
        qa_ring = AttentionSlot._rings(rs, scoped=True)
        out = {
            "embedding": embed,
            "attention": {**AttentionSlot.scoped(rs), **qa_ring},
            "moe": MoESlot.scoped(self),
            "engram": {**EngramSlot.scoped(self), **qa_ring},
            "head": head_refs,
        }
        if self.hbm_residual:  # the residual's copy nests the boundary phases
            res = self.residual_scope()
            for name in ("embedding", "engram"):
                out[name] = {**out[name], **res}
            out["boundary"] = res
        return out


# -- vmem accounting --


def _tiled_bytes(ref) -> int:
    shape = tuple(ref.shape)
    itemsize = jnp.dtype(ref.dtype).itemsize
    if len(shape) == 1:
        shape = (1, *shape)
    sublanes = {4: 8, 2: 16, 1: 32}.get(itemsize, 8)
    *lead, rows, cols = shape
    return math.prod(lead) * round_up(rows, sublanes) * round_up(cols, LANES) * itemsize


def _vmem(refs: dict) -> int:
    total = 0
    for ref in refs.values():
        space = getattr(ref, "memory_space", None)
        if space is None or "vmem" not in str(space).lower():
            continue
        total += _tiled_bytes(ref)
    return total


def _smem(refs: dict) -> int:
    """SMEM bytes of scratch refs (rows of whole 128-word lines)."""
    return sum(
        math.prod(ref.shape[:-1]) * round_up(ref.shape[-1], LANES) * 4
        for ref in refs.values()
        if "smem" in str(getattr(ref, "memory_space", "")).lower()
    )


def smem_plan(spec: StackSpec) -> int:
    """SMEM bytes of the op's scalar operands, kernel-lifetime scratch and
    largest phase (without the compiler's own and the nested calls' scopes:
    :data:`SMEM_RESERVE`)."""
    operands = sum(
        math.prod(shape[:-1]) * round_up(shape[-1], LANES) * 4
        for shape in spec.scalar_shapes().values()
    )
    phases = {k: _smem(v) for k, v in spec.scoped_scratch().items()}
    inner = AttentionSlot.inner_scopes(spec.row_spec)
    phases["attention"] += max(_smem(v) for v in inner.values())
    return operands + _smem(spec.persistent_scratch()) + max(phases.values())


def vmem_plan(spec: StackSpec, *, strict: bool = True) -> dict[str, Any]:
    """Tiled VMEM bytes: kernel-lifetime scratch, each scoped phase and the
    peak (persistent + the largest phase), against the limit minus the
    compiler's reserve (VM-04). Raises when the peak does not fit."""
    persistent = spec.persistent_scratch()
    groups = {
        "residual and rows": ["residual", "value", "sub_out", "ar_out", "swa_stage"],
        "mhc": [k for k in persistent if k.startswith("mhc_")]
        + ["pre", "post", "comb"],
        "all-reduce inbox": [k for k in persistent if k.startswith("ar_")],
        "input-chain rings + rope": [
            k for k in persistent if k.startswith(("in_", "rope"))
        ],
        "router + shared": [k for k in persistent if k.startswith("moe_")],
        "engram windows + inbox": [k for k in persistent if k.startswith("eg_")],
        "head inbox": [k for k in persistent if k.startswith("hd_")],
    }
    plan: dict[str, Any] = {
        "persistent": {
            name: _vmem({k: persistent[k] for k in keys if k in persistent})
            for name, keys in groups.items()
        }
    }
    plan["persistent_total"] = _vmem(persistent)
    plan["scoped"] = {k: _vmem(v) for k, v in spec.scoped_scratch().items()}
    # The attention scope nests its phases: the index phases and the core
    # with the o-projection share the bytes after the input chain's.
    inner = {k: _vmem(v) for k, v in AttentionSlot.inner_scopes(spec.row_spec).items()}
    plan["attention_inner"] = inner
    plan["scoped"]["attention"] += max(inner.values())
    plan["scoped"]["moe"] += MoESlot.call_scopes(spec)
    plan["peak"] = plan["persistent_total"] + max(plan["scoped"].values())
    plan["budget"] = spec.vmem_limit - spec.reserve
    if strict and plan["peak"] > plan["budget"]:
        raise ValueError(
            f"VMEM plan {plan['peak'] / 2**20:.2f} MiB exceeds "
            f"{plan['budget'] / 2**20:.2f} MiB (limit minus reserve)"
        )
    return plan


def prefetch_plan() -> list[tuple[str, str, str]]:
    """(weight, issued at, consumed at): the cross-phase prefetch schedule."""
    return [
        (
            "Q-A|KV-A + Q-B and the parameter block of l+1",
            "attention l, before its all-reduce",
            "attention l+1",
        ),
        (
            "router + shared expert of l+1 (recipes with moe_prefetch)",
            "MoE l, after its visits",
            "MoE l+1",
        ),
        ("mHC fn + params of 2l+1", "end of boundary A of l", "boundary B of l"),
        ("mHC fn + params of 2l+2", "end of boundary B of l", "boundary A of l+1"),
        (
            "core SWA windows / kept rows of l",
            "attention l, after the input chain and the index phases",
            "core l",
        ),
        ("wo_a, wo_b of l", "with the core's first windows", "after the core"),
        ("routed experts of l", "after the plan", "MoE l visits"),
        ("Engram rows of L1", "kernel entry (after the hashes)", "boundary A of L1"),
        (
            "Engram rows of L14",
            "boundary A of L1, after its exchange",
            "boundary A of L14",
        ),
    ]


# -- sublayer slots --


# Core variants: (ratio, source, keep, records per compressed page).
CORE_KINDS = (
    (0, "pool", False, 128),  # 0: SWA only (L0, L1)
    (2, "pool", True, 128),  # 1: ratio-2 index layers (L2, L8, L14)
    (2, "gathered", False, 128),  # 2: an index group's kept records
    (1, "pool", True, 256),  # 3: ratio-1 index layers (L20, L24-36)
)


def core_kind(layer):
    """The attention core variant of ``layer`` (:data:`CORE_KINDS`)."""
    if isinstance(layer, int):
        if layer < 2:
            return 0
        if layer in INDEXER_LAYERS:
            return 1 if layer < CANDIDATE_SOURCE else 3
        return 2
    index = jnp.where(layer < CANDIDATE_SOURCE, 1, 3)
    pool = jnp.where(_member(layer, INDEXER_LAYERS), index, 2)
    return jnp.where(layer < 2, 0, pool)


def kv_source_index(layer):
    """Which compressed cache (L2, L8, L14, L20) ``layer`` reads."""
    if isinstance(layer, int):
        return max(0, sum(layer >= s for s in COMPRESSOR_SOURCES) - 1)
    out = jnp.int32(0)
    for i, source in enumerate(COMPRESSOR_SOURCES[1:], start=1):
        out = jnp.where(layer >= source, jnp.int32(i), out)
    return out


class AttentionSlot:
    """The attention sublayer: ``value`` (the normalized attention input,
    [P, 5120] BF16) -> ``sub_out[:T]`` (the all-reduced output): the input
    chain (``attn_input``), at the KV-source layers the compressor and at the
    index layers the indexer, then the core (``attn_core``)
    and the o-projection (``attn_output``) with the next layer's input chain
    issued before the all-reduce.

    Scopes: the input chain's per-call scratch and the rows every phase reads
    (``qr``, ``kv``, ``q``, ``attn``, ``lanes``) form the attention scope;
    the compressor, each indexer kind and the core with the o-projection run
    in scopes nested in it (:meth:`inner_scopes`), so they share bytes. The
    core's first windows, scale tables and kept rows are issued when its
    scope opens, after the index phases. The input-chain rings (``in_*``) are
    kernel-lifetime: the next layer's Q-A|KV-A and Q-B chunks travel during
    this layer's boundary B, MoE and the next boundary A; the indexer's wq_b
    streams on Q-B's ring. The all-reduce is the stack's (slot 0).

    Index phases:

    * compressor (L2/8/14 ratio 2, L20 ratio 1; ``compressor.Compressor``):
      on ``value`` (L20: the publication input boundary A left in
      ``sub_out``), RoPE rows at the group positions, the ratio-2 ring
      predecessors from ``ring_pool``; writes the commit's handoffs
      ``records`` / ``record_scales`` (lane 0) / ``index_keys`` (fields in
      lanes 0..32) / ``ring_rows`` (8 rows per row) [source] and the keys of
      this step into ``new_keys`` (kept from L20 for L24-36).
    * indexer (``indexer.Indexer``): dense at L2/8/14, layer 20's publication
      (candidate mask into ``index_mask``), consumers at L24-36; on ``qr``,
      ``value``, the step's keys and the key pool (``index_key_pool``, pages
      every :data:`KEY_PAGE_ROWS` rows, page ids ``index_pages_r*``). Its ids
      [P, 512] go to ``lanes`` and, as logical ids (``-1`` read as 0), to
      SMEM ``sel[ratio]`` with ``sel_count[ratio]`` = min(512, visible); the
      core resolves them through ``blocks`` (``resolve="logical"``).
    * The core of a pool layer reads this step's records from the
      compressor's handoff rows (``records`` / ``record_scales`` of the
      layer's KV source; ``CoreSpec.new_records``).
    """

    def __init__(self, spec: StackSpec, weights, scalars, refs, reduce, outs, caches):
        self.spec, self.w, self.s, self.refs = spec, weights, scalars, refs
        self.reduce, self.outs, self.caches = reduce, outs, caches
        self.rank = scalars["rank"][0]
        self.input = attn_input.AttentionInput(
            spec.attn_input, weights, strip_prefix(refs, "in_")
        )

    # specs and scratch
    @staticmethod
    def core_spec(spec: StackSpec, kind: int) -> attn_core.CoreSpec:
        ratio, source, keep, page = CORE_KINDS[kind]
        rows = spec.core_rows
        dp = spec.dp
        scale = spec.pool.block_rows // page if spec.pool is not None else 1
        return attn_core.CoreSpec(
            page_scale=scale if source == "pool" and ratio else 1,
            rows=rows,
            group=spec.group,
            heads=HEADS * spec.ranks if dp or spec.own else HEADS,
            owners=spec.ranks if dp else 1,
            global_rows=spec.rows if dp else None,
            ratio=ratio,
            main_page=page,
            swa_columns=spec.swa_columns,
            main_columns=spec.block_columns,
            source=source,
            resolve="logical",
            # This step's records from the compressor's handoff rows.
            new_records=source == "pool" and ratio > 0,
            keep=keep,
            interleave=math.gcd(spec.interleave, rows) if spec.group == 1 else 1,
            # 8 records per issue step above 48 rows (code size).
            issue_unroll=32 if spec.padded <= 48 else 8,
        )

    @staticmethod
    def core_union(spec: StackSpec) -> dict[str, Any]:
        """One scratch for the three core variants: the shared names once, the
        SWA-only window keys and the gathered scale rows separately."""
        refs: dict[str, Any] = {}
        for kind in range(len(CORE_KINDS)):
            for name, ref in AttentionSlot.core_spec(spec, kind).scratch().items():
                key = {0: {"kv": "kv_swa"}, 2: {"scale_buf": "scale_gathered"}}.get(
                    kind, {}
                ).get(name, name)
                refs.setdefault(key, ref)
        return refs

    @staticmethod
    def core_refs(union: dict, kind: int) -> dict:
        refs = dict(union)
        if kind == 0:
            refs["kv"] = union["kv_swa"]
        if kind == 2:
            refs["scale_buf"] = union["scale_gathered"]
        return refs

    @staticmethod
    def _rings(spec: StackSpec, scoped: bool) -> dict[str, Any]:
        """The input chain's weight rings: kernel-lifetime (the next layer's
        chunks travel during the MoE), except under full DP Q-A|KV-A's whole
        chunk (the owned MoE's call needs its VMEM): scoped to boundary A
        and the attention (:meth:`with_qa_ring`), issued before boundary A."""
        rings = add_prefix(spec.attn_input.scratch(scoped=False), "in_")
        return {
            k: v
            for k, v in rings.items()
            if (spec.own and k.startswith("in_qa_")) == scoped
        }

    @staticmethod
    def persistent(spec: StackSpec) -> dict[str, Any]:
        p = spec.padded
        refs = AttentionSlot._rings(spec, scoped=False)
        refs |= {
            "rope": pltpu.VMEM((2, p, attn_input.ROTARY), F32),
            "rope_stage": pltpu.VMEM((p, LANES), F32),
            "rope_sem": pltpu.SemaphoreType.DMA((1,)),
            # Norm weights and sinks of layers l (slot l % 2) and l + 1.
            "attn_params": pltpu.VMEM((2, ATTN_PARAM_ROWS, LANES), F32),
            "attn_params_sem": pltpu.SemaphoreType.DMA((2,)),
        }
        key_lanes = spec.compressor_spec(2).key_lanes
        refs |= {
            # This step's index keys of the latest KV source (layer 20's for
            # the consumers L24-36), one key per lane.
            "new_keys": pltpu.VMEM((compress_phase.KEY_FIELD_ROWS, key_lanes), I32),
            # Compressed RoPE rows at the ratio-2 group positions (p & ~1).
            "rope_group": pltpu.VMEM((p, attn_input.ROTARY), F32),
            "row_pos_v": pltpu.VMEM((p, 1), I32),
            "row_req_v": pltpu.VMEM((p, 1), I32),
            "row_req": pltpu.SMEM((p,), I32),  # request of each row, -1 padding
            "pos_group": pltpu.SMEM((p,), I32),
            # The latest selections (logical ids, the core resolves them) and
            # their counts per ratio (0: ratio 2, 1: ratio 1).
            "sel": pltpu.SMEM((2, spec.index_out_rows, attn_core.TOPK), I32),
            "sel_count": pltpu.SMEM((2, spec.index_out_rows), I32),
            "sel_sem": pltpu.SemaphoreType.DMA((1,)),
        }
        if spec.dp:
            refs |= add_prefix(spec.exchange.scratch(), "x2x_")
        refs |= add_prefix(AttentionSlot.index_inboxes(spec), "ix_")
        return refs

    @staticmethod
    def scoped(spec: StackSpec) -> dict[str, Any]:
        """The attention scope: the input chain's scratch and the rows every
        later phase reads; :meth:`inner_scopes` nest inside it."""
        p = spec.padded
        refs = add_prefix(spec.attn_input.scratch(scoped=True), "in_")
        refs |= {
            "qr": pltpu.VMEM((p, Q_LORA), BF16),
            "kv": pltpu.VMEM((p, KV_DIM), F32),
            "gamma_q": pltpu.VMEM((1, Q_LORA), F32),
            "gamma_kv": pltpu.VMEM((1, KV_DIM), F32),
            "sink": pltpu.VMEM((AttentionSlot.core_spec(spec, 1).heads, 1), F32),
            # The core's selections: its own rows (all rows, or the owned).
            "lanes": pltpu.VMEM((spec.index_out_rows, attn_core.TOPK), I32),
            "sem": pltpu.SemaphoreType.DMA((5,)),
        }
        if spec.dp:  # each owner's chunk of eight heads per row
            refs["q_send"] = spec.exchange.chunks()
        else:  # this rank's heads (full DP: all 64) of every row
            heads = AttentionSlot.core_spec(spec, 1).heads
            refs["q"] = pltpu.VMEM((p, heads, HEAD_DIM), BF16)
            refs["attn"] = pltpu.VMEM((p, heads, HEAD_DIM), BF16)
        return refs

    @staticmethod
    def core_scope(spec: StackSpec) -> dict[str, Any]:
        """The core (one union of its variants) and the o-projection."""
        out = spec.attn_output.scratch()
        refs = add_prefix(
            {k: v for k, v in out.items() if not k.startswith("ar_")}, "out_"
        )
        refs |= add_prefix(AttentionSlot.core_union(spec), "core_")
        if spec.dp:
            ex = spec.exchange
            ring = 2 * AttentionSlot.core_spec(spec, 1).bundle_rows
            ring = ring if AttentionSlot.streams(spec) else None
            refs |= {
                "q_own": ex.owned(),
                "attn_own": ex.owned(ring),
                "o_send": ex.chunks(ring),
                # The o-projection reads the output inbox one row block at a
                # time through this stage.
                "stage": pltpu.VMEM(
                    (min(spec.padded, dense.QUANT_BLOCK), HEADS, HEAD_DIM), BF16
                ),
            }
        return refs

    @staticmethod
    def streams(spec: StackSpec) -> bool:
        """dp8: the outputs leave per core bundle (more than one bundle)."""
        rows = AttentionSlot.core_spec(spec, 1).bundle_rows
        return rows % 2 == 0 and spec.exchange.rows > rows

    @staticmethod
    def compressor_scope(spec: StackSpec, ratio: int) -> dict[str, Any]:
        """A compressor's scratch, its outputs and the handoff staging."""
        c = spec.compressor_spec(ratio)
        p = spec.padded
        refs = dict(c.scratch())
        refs |= {
            "out_words": pltpu.VMEM((p, LANES), I32),
            "out_scales": pltpu.VMEM((p, 1), F32),
            "scale_rows": pltpu.VMEM((p, LANES), F32),
            "key_rows": pltpu.VMEM((p, LANES), I32),
        }
        if ratio == 2:
            refs["out_ring"] = pltpu.VMEM((p, c.width), F32)
            refs["ring_rows"] = pltpu.VMEM((8 * p, LANES), F32)
        refs["handoff_sem"] = pltpu.SemaphoreType.DMA((4,))
        return refs

    @staticmethod
    def indexer_scope(spec: StackSpec, kind: str) -> dict[str, Any]:
        """An indexer kind's scratch, its top-k list flattened (``topk_i``)."""
        refs = {}
        # wq_b streams on Q-B's ring and scales, with its own row buffers
        # (full DP: its own scales, Q-B's hold all 64 heads').
        own = spec.index_wq_b.scratch()
        refs |= {f"wq_{k}": own[k] for k in AttentionSlot._wq_own(spec)}
        for name, ref in spec.indexer_spec(kind).scratch().items():
            if name.startswith(("wq_b_", "ag_", "cg_", "pt_")):
                continue  # inboxes and page tables are kernel-lifetime
            if isinstance(ref, list):
                refs |= {f"{name}_{i}": r for i, r in enumerate(ref)}
            else:
                refs[name] = ref
        return refs

    @staticmethod
    def _wq_own(spec: StackSpec) -> tuple[str, ...]:
        """The indexer's wq_b buffers of its own (the rest are Q-B's)."""
        scales = ("scales", "scale_sem") if spec.own else ()
        return ("lhs", "row_factor", *scales)

    @staticmethod
    def index_inboxes(spec: StackSpec) -> dict[str, Any]:
        """The indexer's all-gather inboxes (rows / dcp): kernel-lifetime, as
        peers write them while this rank may still be in another phase; and
        its page tables per ratio (``pt2_`` / ``pt1_``), filled once a step."""
        refs: dict[str, Any] = {}
        for kind in index_phase.KINDS:
            ispec = spec.indexer_spec(kind)
            for name, ref in ispec.scratch().items():
                if name.startswith(("ag_", "cg_")):
                    refs.setdefault(name, ref)
                elif name.startswith("pt_"):
                    refs.setdefault(f"pt{ispec.ratio}_{name[3:]}", ref)
        return refs

    @staticmethod
    def inner_scopes(spec: StackSpec) -> dict[str, dict[str, Any]]:
        return {
            "compressor r2": AttentionSlot.compressor_scope(spec, 2),
            "compressor r1": AttentionSlot.compressor_scope(spec, 1),
            **{
                f"indexer {kind}": AttentionSlot.indexer_scope(spec, kind)
                for kind in index_phase.KINDS
            },
            "core + o-projection": AttentionSlot.core_scope(spec),
        }

    # entry
    def start(self) -> None:
        """Kernel entry: both RoPE tables' rows at the step's positions and
        layer 0's input-chain chunks."""
        refs = self.refs
        for table in range(2):
            attn_input.gather_rope_rows(
                self.s["positions"],
                self.spec.padded,
                self.w["rope_pairs"].at[table],
                refs["rope_stage"],
                refs["rope_sem"].at[0],
                refs["rope"].at[table],
            )
        self._index_rows()
        self._prefetch_input(0)
        self._params(0).start()

    def _index_rows(self) -> None:
        """Per-row tables of the index phases: each row's request (-1 past T)
        in SMEM and VMEM, its position in VMEM, and the compressed RoPE rows
        at the ratio-2 group positions."""
        spec, refs, s = self.spec, self.refs, self.s
        p = spec.padded
        row = lax.broadcasted_iota(I32, (p, 1), 0)
        positions = jnp.zeros((p, 1), I32)
        requests = jnp.full((p, 1), -1, I32)
        for t in range(p):
            if t < spec.rows:
                refs["row_req"][t] = s["row_request"][t]
                refs["pos_group"][t] = s["positions"][t] & -2
                positions = jnp.where(row == t, s["positions"][t], positions)
                requests = jnp.where(row == t, s["row_request"][t], requests)
            else:
                refs["row_req"][t] = jnp.int32(-1)
                refs["pos_group"][t] = jnp.int32(0)
        refs["row_pos_v"][...] = positions
        refs["row_req_v"][...] = requests
        attn_input.gather_rope_rows(
            refs["pos_group"],
            p,
            self.w["rope_pairs"].at[1],
            refs["rope_stage"],
            refs["rope_sem"].at[0],
            refs["rope_group"],
        )

    def with_qa_ring(self, layer, fn) -> None:
        """``fn()`` (boundary A and the attention of ``layer``); full DP: in a
        scope holding Q-A|KV-A's whole chunk, issued first, so it travels
        under boundary A."""
        spec = self.spec
        if not spec.own:
            fn()
            return

        def body(**ring):
            self.input.bind(strip_prefix(ring, "in_"))
            self.input.qa.start(layer, self.input.positions(layer)[0])
            fn()

        pl.run_scoped(body, **AttentionSlot._rings(spec, scoped=True))

    def _prefetch_input(self, layer) -> None:
        """``layer``'s first input-chain chunks into the kernel-lifetime
        rings (full DP: Q-B only)."""
        bases = self.input.positions(layer)
        if self.spec.own:
            self.input.qb.start(layer, bases[1])
        else:
            self.input.start(layer, bases)

    def _params(self, layer):
        """Layer ``layer``'s parameter block into slot ``layer % 2``."""
        slot = layer % 2 if isinstance(layer, int) else lax.rem(layer, 2)
        return pltpu.make_async_copy(
            self.w["attn_params"].at[layer],
            self.refs["attn_params"].at[slot],
            self.refs["attn_params_sem"].at[slot],
        )

    def drain(self) -> None:
        last = self.spec.run_layers - 1
        for layer in (last - 1, last):
            self._swa_copy(layer, layer % 2).wait()

    # the sublayer
    def _core(self, kind: int, sc, layer):
        spec = self.spec
        cspec = AttentionSlot.core_spec(spec, kind)
        swa = self.caches["swa_pool"]
        source = kv_source_index(layer)
        caches = {
            "swa": swa if isinstance(swa, layered.Banked) else swa.at[layer],
            "words": self._source_pool("record_pool", source),
            "scales": self._source_pool("record_scale_pool", source),
            "kept_words": self.outs["kept_words"],
            "kept_scales": self.outs["kept_scales"],
            "new_words": self.outs["records"].at[kv_source_index(layer)],
            "new_scales": self.outs["record_scales"].at[kv_source_index(layer)],
        }
        refs = AttentionSlot.core_refs(strip_prefix(sc, "core_"), kind)
        # Ratio 1 (L20's cache) from layer 20 on, else ratio 2.
        r = {0: 0, 1: 0, 3: 1}.get(kind)
        if r is None:
            source = kv_source_index(layer)
            last = len(RATIO2_SOURCES)
            r = (
                int(source == last)
                if isinstance(source, int)
                else ((source == last).astype(I32))
            )
        scalars = dict(
            self.s,
            main_pages=self.s["blocks"],
            records=self.refs["sel"].at[r],
            counts=self.refs["sel_count"].at[r],
        )
        if spec.pool is not None and CORE_KINDS[kind][1] == "pool" and kind:
            page = CORE_KINDS[kind][3]
            scalars["page_base"] = _lookup(
                source, [o // page for o in spec.pool.records]
            )
        if spec.swa_banks:  # this layer's own page units
            n = spec.requests * spec.swa_columns
            scalars["swa_pages"] = self.s["swa_pages"].at[pl.ds(layer * n, n)]
        return attn_core.AttentionCore(cspec, refs, scalars, caches, rank=self.rank)

    def _source_pool(self, name: str, source):
        """KV source ``source``'s pool ``name``: the stack's own [source, ...]
        pools, or the bound banks every source shares (offsets apart)."""
        if self.spec.pool is not None:
            return self.caches[name]
        return self.caches[name].at[source]

    def _for_kind(self, layer, kind, fn) -> None:
        """``fn(k)`` for the layer's core variant ``k`` (static or traced)."""
        if isinstance(kind, int):
            fn(kind)
            return
        for k in range(len(CORE_KINDS)):
            pl.when(kind == k)(lambda k=k: fn(k))

    def __call__(
        self, layer, *, kind, compressor, indexer, before_reduce, meanwhile=None
    ) -> None:
        """``meanwhile()`` runs while the sublayer's all-reduce is in flight."""
        spec = self.spec
        self._meanwhile = meanwhile
        slot_swa = layer % 2 if isinstance(layer, int) else lax.rem(layer, 2)
        self._swa_slot = slot_swa

        def body(**sc):
            self.input.bind(strip_prefix(sc, "in_"))
            params = self._params(layer)
            params.wait()
            blk = self.refs["attn_params"][slot_swa]
            sc["gamma_q"][...] = jnp.concatenate(
                [blk[j : j + 1, :] for j in range(Q_LORA // LANES)], axis=1
            )
            sc["gamma_kv"][...] = jnp.concatenate(
                [blk[10 + j : 11 + j, :] for j in range(KV_DIM // LANES)], axis=1
            )
            sink = sc["sink"]
            sink[...] = blk[24:88, 0:1] if sink.shape[0] > HEADS else blk[16:24, 0:1]
            table = (
                0
                if isinstance(layer, int) and layer < 2
                else (1 if isinstance(layer, int) else jnp.where(layer < 2, 0, 1))
            )
            rope_rows = self.refs["rope"].at[table]
            exchange = self._exchange()
            q_out = exchange.writer(sc["q_send"]) if exchange else sc["q"]

            def input_chain():
                self.input(
                    self.refs["value"],
                    layer,
                    rope_rows,
                    sc["gamma_q"],
                    sc["gamma_kv"],
                    sc["qr"],
                    sc["kv"],
                    q_out,
                    bases=self.input.positions(layer),
                )
                self._wait_swa(layer)
                self.refs["swa_stage"][slot_swa] = sc["kv"][...].astype(BF16)
                self._swa_copy(layer, slot_swa).start()

            def core_phase(**cb):
                self._core_phase(layer, kind, sc, cb, rope_rows, before_reduce)

            if compressor is False and indexer is False:
                # A layer known to run no index phase (segments): the core's
                # scope opens first, so its first windows travel during the
                # input chain.
                def early(**cb):
                    self._core_prefetch(layer, kind, {**sc, **cb})
                    output = self._output(cb)
                    if self._early_output:
                        # Whole wo_a / wo_b behind the core's first windows:
                        # the DMA queue never idles behind the input chain.
                        output.start(layer, (0, 0))
                    input_chain()
                    if exchange:
                        exchange.wait_queries(exchange.start_queries(sc["q_send"]))
                    self._core_phase(
                        layer,
                        kind,
                        sc,
                        cb,
                        rope_rows,
                        before_reduce,
                        prefetch=False,
                        output=output,
                        started=self._early_output,
                    )

                pl.run_scoped(early, **AttentionSlot.core_scope(spec))
                return
            input_chain()
            # dp8: the index phases read only qr / value, so they run while
            # the queries travel to their owners.
            queries = exchange.start_queries(sc["q_send"]) if exchange else None
            self._index_phases(layer, sc, compressor, indexer)
            if exchange:
                exchange.wait_queries(queries)
            pl.run_scoped(core_phase, **AttentionSlot.core_scope(spec))

        pl.run_scoped(body, **AttentionSlot.scoped(spec))

    def _exchange(self) -> attn_exchange.AttentionExchange | None:
        """The dp8 query / output all-to-alls (None in tp8)."""
        if not self.spec.dp:
            return None
        return attn_exchange.AttentionExchange(
            self.spec.exchange, strip_prefix(self.refs, "x2x_"), self.rank
        )

    def _core_prefetch(self, layer, kind, scope) -> None:
        """The core's first windows, scale tables and records / kept rows."""
        self._for_kind(
            layer, kind, lambda k: self._core(k, scope, layer).prefetch(records=True)
        )

    @property
    def _early_output(self) -> bool:
        """wo_a / wo_b issued with the core's first windows, before the input
        chain (whole projections; full DP: q_b refills its own ring)."""
        return self.spec.whole_projections or self.spec.own

    def _output(self, cb) -> attn_output.OutputProjection | attn_output.OwnerProjection:
        w = self.w
        weights = {"wa": w["wa_w"], "sa": w["wa_s"], "wb": w["wb_w"], "sb": w["wb_s"]}
        ospec = self.spec.attn_output
        if isinstance(ospec, attn_output.OwnerOutputSpec):
            return attn_output.OwnerProjection(ospec, weights, strip_prefix(cb, "out_"))
        return attn_output.OutputProjection(
            ospec,
            weights,
            {
                **strip_prefix(cb, "out_"),
                **{"ar_" + k: v for k, v in strip_prefix(self.refs, "ar_").items()},
            },
            self.rank,
        )

    def _core_phase(
        self,
        layer,
        kind,
        sc,
        cb,
        rope_rows,
        before_reduce,
        *,
        prefetch=True,
        output=None,
        started=False,
    ) -> None:
        """The core (its first windows, scale tables and kept rows issued
        first unless ``prefetch`` is off: already issued) and the o-projection
        with the all-reduce; dp8: the owner's 64-head core between the two
        all-to-alls."""
        spec = self.spec
        scope = {**sc, **cb}
        exchange = self._exchange()
        if exchange:
            exchange.queries(cb["q_own"])
        output = output or self._output(cb)
        if prefetch:
            self._core_prefetch(layer, kind, scope)
        if not started:
            output.start(layer, (0, 0))
        if exchange:
            stream = AttentionSlot.streams(spec)
            piece = AttentionSlot.core_spec(spec, 1).bundle_rows

            def core(k):
                def send_piece(j):
                    exchange.send_rows(cb["attn_own"], cb["o_send"], j, piece)

                self._core(k, scope, layer)(
                    cb["q_own"],
                    sc["kv"],
                    rope_rows,
                    sc["sink"],
                    cb["attn_own"],
                    sc["lanes"],
                    prefetched=True,
                    after_bundle=send_piece if stream else None,
                    out_ring=stream,
                )
                if stream:
                    exchange.finish_rows(cb["o_send"], piece)
                else:
                    exchange.send_outputs(cb["attn_own"], cb["o_send"])

            self._for_kind(layer, kind, core)
            stage = cb["stage"]

            def attn(start, size):
                return exchange.rows(start, size, stage)

        else:
            self._for_kind(
                layer,
                kind,
                lambda k: self._core(k, scope, layer)(
                    sc["q"],
                    sc["kv"],
                    rope_rows,
                    sc["sink"],
                    sc["attn"],
                    sc["lanes"],
                    prefetched=True,
                ),
            )
            attn = sc["attn"]

        def tail():
            nxt = layer + 1

            def prefetch():
                self._prefetch_input(nxt)
                self._params(nxt).start()

            _when(nxt < spec.run_layers, prefetch)
            before_reduce()

        if isinstance(output, attn_output.OwnerProjection):
            # Full DP: the whole projection of the rank's rows, no all-reduce.
            out = self.refs["sub_out"].at[pl.ds(0, spec.rows)]
            output(attn, layer, out, call=0, before_wo_b=tail)
            return
        out = self.refs["sub_out"] if spec.rows == spec.padded else self.refs["ar_out"]
        output.reduce.meanwhile = self._meanwhile
        output(attn, layer, out, 0, bases=(0, 0), before_reduce=tail)
        if spec.rows < spec.padded:
            self.refs["sub_out"][pl.ds(0, spec.rows), :] = self.refs["ar_out"][...]

    # index phases
    def _index_phases(self, layer, sc, compressor, indexer) -> None:
        """The KV source's compressor (records, keys and ring rows for the
        commit, keys for this step's indexers) and the index layer's indexer
        (the core's selections), each in a scope nested in the attention's."""
        del compressor, indexer  # the kinds below test the layer
        ratio2, last = _member(layer, RATIO2_SOURCES), layer == CANDIDATE_SOURCE
        consumer = _member(layer, CONSUMER_LAYERS)
        _when(ratio2, lambda: self._compress(layer, 2))
        _when(last, lambda: self._compress(layer, 1))
        _when(ratio2, lambda: self._index(layer, sc, "dense"))
        _when(last, lambda: self._index(layer, sc, "publish"))
        _when(consumer, lambda: self._index(layer, sc, "consume"))

    def _compress(self, layer, ratio: int) -> None:
        spec, w = self.spec, self.w
        source = kv_source_index(layer)
        slot = _index_in(layer, RATIO2_SOURCES) if ratio == 2 else 0

        def body(**cs):
            refs = compress_phase.CompressorRefs(
                x=self.refs["value"] if ratio == 2 else self.refs["sub_out"],
                rope=self.refs["rope_group"] if ratio == 2 else self.refs["rope"].at[1],
                positions=self.refs["row_pos_v"],
                requests=self.refs["row_req_v"],
                positions_s=self.s["positions"],
                requests_s=self.refs["row_req"],
                weight=w[f"comp_w{ratio}"],
                norms=w[f"comp_norms{ratio}"],
                wk=w[f"comp_wk{ratio}"],
                words=cs["out_words"],
                scales=cs["out_scales"],
                keys=self.refs["new_keys"],
                ring_base_s=self.s["ring_base"] if ratio == 2 else None,
                ring_pool=self._source_pool("ring_pool", source)
                if ratio == 2
                else None,
                ring_offset=(
                    _lookup(source, spec.pool.rings)
                    if spec.pool is not None and ratio == 2
                    else 0
                ),
                ring=cs.get("out_ring"),
            )
            phase = compress_phase.Compressor(spec.compressor_spec(ratio), refs, cs)
            phase.start(slot)
            phase(slot)
            self._compressor_handoff(source, cs, ratio)

        pl.run_scoped(body, **AttentionSlot.compressor_scope(spec, ratio))
        if ratio == 1 and spec.rows < spec.padded:
            # The publication filled sub_out's padding rows; they stay zero.
            out, pad = self.refs["sub_out"], spec.padded - spec.rows
            out[pl.ds(spec.rows, pad), :] = jnp.zeros((pad, HIDDEN), out.dtype)

    def _compressor_handoff(self, source, cs, ratio: int) -> None:
        """The commit's rows of source ``source``: CSA2 words, the scale in
        lane 0, the 33 key fields in lanes 0..32 and (ratio 2) the ring rows."""
        p, outs = self.spec.padded, self.outs
        cs["scale_rows"][...] = jnp.broadcast_to(cs["out_scales"][...], (p, LANES))
        # One [128, 128] transpose per 128 keys: row t's fields in lanes 0..39.
        for first in range(0, p, LANES):
            size = min(LANES, p - first)
            keys = self.refs["new_keys"][:, pl.ds(first, LANES)]
            pad = jnp.zeros((LANES - keys.shape[0], LANES), I32)
            block = jnp.concatenate([keys, pad], axis=0).T
            cs["key_rows"][pl.ds(first, size)] = block[:size]
        pairs = [
            (cs["out_words"], outs["records"].at[source]),
            (cs["scale_rows"], outs["record_scales"].at[source]),
            (cs["key_rows"], outs["index_keys"].at[source]),
        ]
        if ratio == 2:
            ring = cs["out_ring"]
            for c in range(8):
                rows = cs["ring_rows"].at[pl.ds(c, p, stride=8)]
                rows[...] = ring[:, c * LANES : (c + 1) * LANES]
            pairs.append((cs["ring_rows"], outs["ring_rows"].at[source]))
        copies = [
            pltpu.make_async_copy(src, dst, cs["handoff_sem"].at[i])
            for i, (src, dst) in enumerate(pairs)
        ]
        for copy in copies:
            copy.start()
        for copy in copies:
            copy.wait()

    def _index(self, layer, sc, kind: str) -> None:
        spec, w = self.spec, self.w
        ispec = spec.indexer_spec(kind)
        source = kv_source_index(layer)
        slot = _index_in(layer, INDEXER_LAYERS)
        mask = self.outs["index_mask"]

        def body(**xs):
            scratch = {
                k: v for k, v in xs.items() if not k.startswith(("topk_", "wq_"))
            }
            scratch["topk"] = [
                xs[f"topk_{i}"] for i in range(len(ispec.scratch()["topk"]))
            ]
            scratch |= strip_prefix(self.refs, "ix_")
            tables = f"pt{ispec.ratio}_"
            scratch |= {
                "pt_" + k[len(tables) :]: v
                for k, v in strip_prefix(self.refs, "ix_").items()
                if k.startswith(tables)
            }
            refs = index_phase.IndexerRefs(
                qr=sc["qr"],
                x=self.refs["value"],
                rope=self.refs["rope"].at[1],
                new_keys=self.refs["new_keys"],
                positions_s=self.s["positions"],
                requests_s=self.refs["row_req"],
                wq_b=w["idx_w"],
                wq_b_scales=w["idx_s"],
                weights_proj=w["idx_proj"],
                pool=self._source_pool("index_key_pool", source),
                page_table=self.caches[f"index_pages_r{ispec.ratio}"],
                ids=sc["lanes"],
                page_stride=(
                    KEY_PAGE_ROWS if spec.pool is None else spec.pool.block_rows
                ),
                page_offset=(
                    0 if spec.pool is None else _lookup(source, spec.pool.keys)
                ),
                mask=mask if kind == "publish" else None,
                mask_in=mask if kind == "consume" else None,
                rank=self.rank,
            )
            phase = index_phase.Indexer(ispec, refs, scratch)
            if ispec.step_tables:
                # The first index layer of each ratio fills the step's tables.
                phase.fill_tables = _member(
                    layer, (RATIO2_SOURCES[0], CANDIDATE_SOURCE)
                )
            qb = {**strip_prefix(self.refs, "in_qb_"), **strip_prefix(sc, "in_qb_")}
            mine = AttentionSlot._wq_own(spec)
            shared = ("ring", "ring_sem", "scales", "scale_sem")
            phase.wq_b = dense.DenseStream(
                spec.index_wq_b,
                w["idx_w"],
                w["idx_s"],
                {
                    **{k: qb[k] for k in shared if k not in mine},
                    **{k: xs["wq_" + k] for k in mine},
                },
            )
            phase.start(slot)
            phase.query(slot)
            # Consecutive index layers alternate the all-gather inbox slots.
            phase.select(slot % 2 if isinstance(slot, int) else lax.rem(slot, 2))

        pl.run_scoped(body, **AttentionSlot.indexer_scope(spec, kind))
        self._publish_selections(sc, ispec.ratio)

    def _core_position(self, i):
        """Position of the core's row ``i`` (dp8: the owner row's)."""
        spec, s = self.spec, self.s
        if not spec.dp:
            return s["positions"][i]
        t, valid = spec.owner_row(i, self.rank)
        return jnp.where(valid, s["positions"][jnp.where(valid, t, 0)], -1)

    def _publish_selections(self, sc, ratio: int) -> None:
        """The core's view of the indexer's ids: the logical ids of each row
        in SMEM (``-1`` past the count read as id 0: the core issues whole
        groups of 8) and the count, min(512, visible records)."""
        spec, refs = self.spec, self.refs
        r = 0 if ratio == 2 else 1
        lanes = sc["lanes"]
        lanes[...] = jnp.maximum(lanes[...], 0)
        # One whole-tile DMA (single 32-bit VMEM rows are no DMA source).
        copy = pltpu.make_async_copy(
            lanes,
            refs["sel"].at[r, pl.ds(0, lanes.shape[0])],
            refs["sel_sem"].at[0],
        )
        copy.start()
        for t in range(spec.core_rows):
            visible = jnp.maximum(self._core_position(t) + 1, 0) // ratio
            refs["sel_count"][r, t] = jnp.minimum(visible, attn_core.TOPK)
        copy.wait()

    # SWA rows go to HBM through two staging slots; layer l waits for l-2.
    def _swa_copy(self, layer, slot):
        return pltpu.make_async_copy(
            self.refs["swa_stage"].at[slot],
            self.outs["swa_rows"].at[layer],
            self.refs["swa_sem"].at[slot],
        )

    def _wait_swa(self, layer) -> None:
        previous = layer - 2
        _when(layer >= 2, lambda: self._swa_copy(previous, self._swa_slot).wait())


class MoESlot:
    """The MoE sublayer: ``value`` (the normalized FFN input) -> ``sub_out[:T]``,
    ``moe.MoELayer`` (router, plan, shared expert, routed
    experts in ``moe.default_layout`` unless the spec names one,
    ``shared_rowmax`` "local"). Its all-reduce is the stack's (slot 1). The
    plan's SMEM state is kernel-lifetime; with ``moe_prefetch`` so are the
    router and shared-expert slots, and the next layer's router and shared
    weights are issued after this layer's visits; without (the larger row
    counts, for VMEM) those slots are scoped and filled at the call's start.
    The rest of its scratch is scoped to the call.
    """

    LIFTED = ("router", "router_bias", "router_sem")
    STATE = ("seen", "state")

    def __init__(self, spec: StackSpec, weights, refs, rank, reduce):
        self.spec, self.w, self.refs, self.rank = spec, weights, refs, rank
        self.reduce = reduce

    @staticmethod
    def _kept(spec: StackSpec, name: str) -> bool:
        if name in MoESlot.STATE:
            return True
        lifted = name in MoESlot.LIFTED or name.startswith(("sup_", "sdn_"))
        return lifted and bool(spec.moe_prefetch)

    @staticmethod
    def persistent(spec: StackSpec) -> dict[str, Any]:
        full = spec.moe.scratch()
        own_ar = spec.moe.ar_scoped  # its own all-reduce: semaphores only here
        return {
            k: v
            for k, v in full.items()
            if (MoESlot._kept(spec, k) and not k.startswith("ar_"))
            or (own_ar and k.startswith("ar_"))
            or k.startswith("own_")  # the owner-row collectives' sync
        }

    @staticmethod
    def scoped(spec: StackSpec) -> dict[str, Any]:
        full = spec.moe.scratch()
        refs = {
            k: v
            for k, v in full.items()
            if not MoESlot._kept(spec, k) and not k.startswith(("ar_", "own_"))
        }
        if spec.moe.rows_p < spec.padded and not spec.own:
            refs["x_rows"] = pltpu.VMEM((spec.moe.rows_p, HIDDEN), BF16)
        return refs

    @staticmethod
    def call_scopes(spec: StackSpec) -> int:
        """VMEM of the scopes the layer opens itself: owner rows, the gathered
        rows and the largest of the visit buffers and the two collectives';
        ``ar_scoped``, the larger of the visit and all-reduce buffers."""
        m = spec.moe
        if m.owned:
            own = m.owner_rows_spec
            inner = max(_vmem(m.visit_scope()), own.rs_bytes(), own.ag_bytes())
            return _vmem(m.gathered_scope()) + inner
        if m.ar_scoped:
            return max(_vmem(m.visit_scope()), _vmem(m.all_reduce_spec.buffers()))
        if m.phase_scoped:
            return max(_vmem(refs) for refs in m.phase_scopes().values())
        return 0

    def _layer(self, scoped: dict, layers=None):
        refs = {**strip_prefix(self.refs, "moe_"), **scoped}
        mspec = self.spec.moe
        if not (mspec.ar_scoped or mspec.owned):  # on the stack's inbox (slot 1)
            refs |= {"ar_" + k: v for k, v in strip_prefix(self.refs, "ar_").items()}
        # The layer takes its shard (EP owner offsets, the expert-TP column
        # split) from ``MoESpec.shard_of_rank`` and the mesh rank for its
        # all-reduce, which runs on the stack's inbox (slot 1).
        weights = _moe_weights(self.w)
        if layers is not None:
            weights = {
                k: v.only(layers) if isinstance(v, layered.PerLayer) else v
                for k, v in weights.items()
            }
        return moe.MoELayer(self.spec.moe, weights, refs, self.rank)

    def init(self) -> None:
        """Kernel entry: clear the plan state; issue layer 0's weights."""
        spec = self.spec
        state = strip_prefix(self.refs, "moe_")

        if "seen" in state:

            @pl.loop(0, spec.moe.local_experts)
            def _(e):
                state["seen"][e] = jnp.int32(-1)

        state["state"][1] = jnp.int32(0)
        if spec.moe_prefetch:
            self._prefetch_only(0)

    def _prefetch_only(self, layer) -> None:
        """``MoELayer.prefetch`` on the kernel-lifetime slots alone."""
        spec, w, p = self.spec, _moe_weights(self.w), strip_prefix(self.refs, "moe_")
        for name, dst, i in (("router_w", "router", 0), ("router_b", "router_bias", 1)):
            pltpu.make_async_copy(
                w[name].at[layer], p[dst], p["router_sem"].at[i]
            ).start()
        mspec = spec.moe
        dense.DenseStream(
            mspec.shared_up_spec,
            w["shared_w13"],
            w["shared_s13"],
            strip_prefix(p, "sup_"),
        ).start(layer)
        dense.DenseStream(
            mspec.shared_down_spec,
            w["shared_w2"],
            w["shared_s2"],
            strip_prefix(p, "sdn_"),
        ).start(layer)

    def __call__(self, layer, layers=None, meanwhile=None) -> None:
        """``meanwhile()`` runs while the layer's all-reduce is in flight (not
        with the MoE's own scoped all-reduce or owner rows)."""
        spec = self.spec
        if spec.own:
            self._owned(layer)
            return

        def body(**sc):
            out = self.refs["sub_out"]
            if spec.rows < spec.padded:
                out = self.refs["ar_out"]
            moe_layer = self._layer(sc, layers)
            if meanwhile is not None:
                moe_layer.all_reduce.meanwhile = meanwhile
            if not spec.moe_prefetch and not spec.moe.phase_scoped:
                moe_layer.prefetch(layer)
            x = self.refs["value"]
            if "x_rows" in sc:
                sc["x_rows"][...] = x[...][: spec.moe.rows_p]
                x = sc["x_rows"]

            def after_visits():
                nxt = layer + 1
                if spec.moe_prefetch:
                    _when(nxt < spec.run_layers, lambda: moe_layer.prefetch(nxt))

            moe_layer(
                x,
                out,
                layer,
                valid_rows=spec.rows,
                slot=0 if spec.moe.ar_scoped else 1,
                after_visits=after_visits,
            )
            if spec.rows < spec.padded:
                self.refs["sub_out"][pl.ds(0, spec.rows), :] = self.refs["ar_out"][...]

        pl.run_scoped(body, **MoESlot.scoped(spec))

    def _owned(self, layer) -> None:
        """Full DP: the rank's own rows in (``value``), its rows of the
        reduce-scattered output out (``sub_out``)."""
        spec = self.spec
        owned = spec.row_spec.rows
        out = self.refs["sub_out"].at[pl.ds(0, owned)]

        def body(**sc):
            moe_layer = self._layer(sc)
            if not spec.moe_prefetch:
                moe_layer.prefetch(layer)

            def after_visits():
                nxt = layer + 1
                if spec.moe_prefetch:
                    _when(nxt < spec.run_layers, lambda: moe_layer.prefetch(nxt))

            moe_layer(
                self.refs["value"],
                out,
                layer,
                valid_rows=owned,
                slot=0,
                after_visits=after_visits,
            )

        pl.run_scoped(body, **MoESlot.scoped(spec))


def _moe_weights(w: dict) -> dict:
    names = ("router_w", "router_b", "shared_w13", "shared_s13")
    names += ("shared_w2", "shared_s2")
    return {k: v for k, v in w.items() if k in names or k.startswith("x_")}


class EngramSlot:
    """Engram (layers 1 and 14) around ``engram.Engram``: SMEM tables, the
    row windows and the all-gather inbox are kernel-lifetime; the wkv ring and
    the gathered, embedded and projected rows are scoped to boundary A. HBM
    tables: L1's rows are issued at entry, L14's after L1's gather; host
    tables (``engram_tables="host"``): both layers' tiles are issued at entry
    into ``engram_staging`` and each layer's rows staged at its boundary."""

    PERSISTENT = (
        "map_buf",
        "mapped",
        "sources",
        "sources_v",
        "local_v",
        "local",
        "windows",
        "sem",
    )

    # Large T: the row windows and the all-gather inbox are scoped (each
    # Engram layer issues its rows at its boundary).
    SCOPED_LARGE = ("windows",)

    @staticmethod
    def persistent(spec: StackSpec) -> dict[str, Any]:
        full = spec.engram.scratch()
        names = [
            k
            for k in EngramSlot.PERSISTENT
            if not (spec.large and k in EngramSlot.SCOPED_LARGE)
        ]
        refs = {k: full[k] for k in names}
        if not spec.large:
            inboxes = ("ag_", "gate_")
            refs |= {k: v for k, v in full.items() if k.startswith(inboxes)}
        if spec.engram_host:
            refs |= spec.engram.host_scratch()
        return refs

    # Full DP: dequant, projection and injection run on the rank's own rows.
    OWN_ROWS = ("keep_v", "embedded", "qk", "kv", "kv_value", "kv_key")

    @staticmethod
    def scoped(spec: StackSpec) -> dict[str, Any]:
        full = spec.engram.scratch()
        keep = set(EngramSlot.persistent(spec))
        refs = {k: v for k, v in full.items() if k not in keep}
        refs["qk_sem"] = pltpu.SemaphoreType.DMA((1,))
        if spec.own:
            local = spec.row_spec.engram
            for k, v in local.scratch().items():
                if k in EngramSlot.OWN_ROWS or k.startswith("wkv_"):
                    refs[k] = v
            # Each column's rows of the rank's own rows (``dequant``'s layout).
            refs["picked"] = pltpu.VMEM(
                (spec.ranks, local.cols * local.padded_rows, LANES), I32
            )
        return refs


# -- the stack --


class Stack:
    """Trace-time driver of one step (see the module docstring).

    Full DP (``spec.own``): the residual, the boundaries, the embedding, the
    attention and its index phases run on the rank's own rows (``rs`` =
    :attr:`StackSpec.row_spec`, ``ls``: its step tables, rebuilt at entry);
    the Engram hashes and row gathers, the MoE's experts and the head run on
    every row; the rank's handoff rows reach every rank at the end."""

    def __init__(self, spec: StackSpec, scalars, weights, caches, outs, refs):
        self.spec, self.s, self.w, self.o, self.refs = (
            spec,
            scalars,
            weights,
            outs,
            refs,
        )
        self.rs = rs = spec.row_spec
        self.rank = scalars["rank"][0]  # mesh position: collectives
        self.shard = _lookup(self.rank, spec.shard_of_rank)  # sharded data
        self.gates = {k: refs[k] for k in ("pre", "post", "comb")}
        self.mhc = mhc.Mhc(
            rs.mhc, strip_prefix(refs, "mhc_"), weights["mhc_fn"], weights["mhc_params"]
        )
        self.ls, row_outs = scalars, outs
        self.reduce = None
        if spec.own:
            self.ls = {**scalars, **strip_prefix(refs, "own_s_")}
            row_outs = {**outs, **strip_prefix(outs, "own_")}
        else:
            self.reduce = collectives.AllReduce(
                spec.all_reduce, strip_prefix(refs, "ar_"), self.rank
            )
        self.caches = caches
        self.attention = AttentionSlot(
            rs, weights, self.ls, refs, self.reduce, row_outs, caches
        )
        self.moe_slot = MoESlot(spec, weights, refs, self.rank, self.reduce)
        self.engram_refs = strip_prefix(refs, "eg_")

    def _engram(self, refs) -> engram.Engram:
        host = self.spec.engram_host
        bases = host.bases if host else (0, 0)
        return engram.Engram(self.spec.engram, refs, self.rank, bases)

    # entry -----------------------------------------------------------------------
    def _own_tables(self) -> None:
        """Full DP: the rank's own step tables (its rows ``r * O ..``, its
        requests ``r * B/8 ..``); padding rows read as the step's do."""
        rs, s, t = self.rs, self.s, strip_prefix(self.refs, "own_s_")
        o, b, every = rs.rows, rs.requests, self.spec.requests
        row0, req0 = self.rank * o, self.rank * b

        @pl.loop(0, rs.padded)
        def _(i):
            live = i < o
            g = row0 + jnp.minimum(i, o - 1)
            t["ids"][i] = jnp.where(live, s["ids"][g], 0)
            t["positions"][i] = jnp.where(live, s["positions"][g], -1)
            t["row_request"][i] = s["row_request"][g]
            t["keep"][i] = jnp.where(live, s["keep"][g], 0)

        for name in ("swa_pages", "swa_first", "blocks", "swa_min"):
            # Bound pools: each layer's table of page units, layer-major.
            tables = rs.layers if name == "swa_pages" and rs.swa_banks else 1
            width = t[name].shape[0] // (tables * b)

            @pl.loop(0, tables)
            def _(table, name=name, width=width):
                first = (table * every + req0) * width

                @pl.loop(0, b * width)
                def _(k, name=name, width=width):
                    t[name][table * b * width + k] = s[name][first + k]

        t["live"][0] = jnp.clip(s["live"][0] - req0, 0, b)

    def entry(self) -> None:
        spec, refs, s, w = self.spec, self.refs, self.s, self.w
        rs, ls = self.rs, self.ls
        collectives.barrier(self.rank, spec.ranks)
        if spec.own:
            self._own_tables()
        refs["sub_out"][...] = jnp.zeros(refs["sub_out"].shape, rs.rows_dtype)

        self.moe_slot.init()

        self.attention.start()
        self.mhc.start(0, 0, fn=False)
        eg = self._engram(self.engram_refs)
        eg.hash(
            s["ids"],
            s["positions"],
            s["row_request"],
            s["chunk_start"],
            s["prior"],
            s["engram_consts"],
            w["token_map"],
            mapped_out=self.o["mapped"],
        )
        if spec.engram_host:
            eg.start_host_gather(w["engram_table"], self.o["engram_staging"])
        elif not spec.large:  # large T: issued at L1's boundary (scoped windows)
            eg.start_gather(w["engram_table"].at[0], 0)

        def body(**sc):
            embedding = head.Embedding(rs.embedding, sc)
            embedding.start(w["embed"], ls["ids"], w["first_table"])
            embedding(
                w["embed"],
                ls["ids"],
                sc["embedded"],
                w["first_table"],
                sc["first_rows"],
            )
            self.mhc.wait_params(0, 0)
            self._residual_scope(
                lambda residual: self.mhc.first(
                    sc["embedded"],
                    sc["first_rows"],
                    residual,
                    self.gates,
                    refs["value"],
                    slot=0,
                ),
                load=False,
                refs=sc if spec.hbm_residual else None,
            )

        pl.run_scoped(body, **spec.scoped_scratch()["embedding"])
        self._prefetch_boundary(1, odd=1)
        if spec.mhc_deferred:  # boundary 0 leaves no gates to finish
            self.mhc.start_fn(1, 0)

    @property
    def _host_bases(self) -> tuple[int, ...]:
        host = self.spec.engram_host
        return host.bases if host is not None else (0, 0)

    def _residual_scope(self, fn, *, load: bool = True, store: bool = True, refs=None):
        """``fn(residual)`` on the residual's VMEM ref: the kernel-lifetime one,
        or (large T) a copy loaded from and stored back to ``residual_hbm``
        (``refs``: an enclosing scope that already holds the copy)."""
        if not self.spec.hbm_residual:
            fn(self.refs["residual"])
            return

        def body(residual, residual_sem):
            hbm = self.o["residual_hbm"]
            if load:
                copy = pltpu.make_async_copy(hbm, residual, residual_sem.at[0])
                copy.start()
                copy.wait()
            fn(residual)
            if store:
                copy = pltpu.make_async_copy(residual, hbm, residual_sem.at[0])
                copy.start()
                copy.wait()

        if refs is not None:
            body(refs["residual"], refs["residual_sem"])
        else:
            pl.run_scoped(body, **self.spec.residual_scope())

    # boundaries ------------------------------------------------------------------
    def _boundary(self, b, odd: int) -> None:
        """Fused boundary ``b`` (A: 2l, B: 2l + 1; ``odd``: 0, 1)."""
        refs = self.refs
        self._residual_scope(
            lambda residual: self.mhc.fused(
                refs["sub_out"],
                residual,
                self.gates,
                refs["value"],
                slot=self._param_slot(odd),
                boundary=b,
                deferred=self.spec.mhc_deferred,
            )
        )

    def _param_slot(self, odd: int) -> int:
        """The parameter slot of the boundaries of this parity."""
        return odd % self.spec.mhc_param_slots

    def _finish_boundary(self, b, odd: int):
        """What the sublayer after boundary ``b`` runs during its all-reduce:
        the deferred gates, then the next boundary's fn (its slot is free)."""
        spec = self.spec
        if not spec.mhc_deferred:
            return None

        def run():
            slot = self._param_slot(odd)
            self.mhc.finish(
                self.refs["residual"], self.gates, slot=slot, fn_slot=0, boundary=b
            )
            nxt = b + 1
            _when(nxt < 2 * spec.run_layers, lambda: self.mhc.start_fn(nxt, 0))

        return run

    def _issue_boundary(self, b, odd: int, fn: bool = True) -> None:
        """Issue boundary ``b``'s weights (the model norm after the last layer:
        its parameter block, no fn; ``fn``: its fn too)."""
        spec = self.spec
        final = 2 * spec.layers  # the model norm's parameter block
        _if_else(
            b == 2 * spec.run_layers,
            lambda: self.mhc.start(final, 0, fn=False),
            lambda: self.mhc.start(b, self._param_slot(odd), fn=fn),
        )

    def _prefetch_boundary(self, b, odd: int) -> None:
        """Issue boundary ``b`` right after the previous one (deferred gates:
        the fn behind them, :meth:`_finish_boundary`)."""
        self._issue_boundary(b, odd, fn=not self.spec.mhc_deferred)

    def _ced_boundary(self, layer) -> None:
        """Layer 20's boundary A in the stock CED stage split: the encoder
        stage ends with layer 19's FFN post (``mhc.post``) and publishes the
        decoder KV input from those copies (``mhc.publish``, into ``sub_out``:
        the post has consumed it, and the attention output comes after layer
        20's compressor reads it); the decoder stage starts with a standalone
        pre (``mhc.pre``)."""
        refs, b = self.refs, 2 * layer

        def run(residual):
            slot, deferred = self._param_slot(0), self.spec.mhc_deferred
            self.mhc.post(refs["sub_out"], residual, self.gates)
            self.mhc.wait_params(b, slot)
            self.mhc.publish(residual, self.gates["pre"], refs["sub_out"], slot=slot)
            if not deferred:
                self.mhc.wait_fn(b, 0)
            pre = self.mhc.pre_value if deferred else self.mhc.pre
            pre(residual, self.gates, refs["value"], slot=slot)

        self._residual_scope(run)

    def _engram_boundary(self, layer) -> None:
        """Boundary A of an Engram layer: post, injection, pre."""
        e = (
            ENGRAM_LAYERS.index(layer)
            if isinstance(layer, int)
            else (layer == ENGRAM_LAYERS[1]).astype(I32)
        )
        self._residual_scope(lambda residual: self._engram_layer(layer, e, residual))

    def _engram_layer(self, layer, e, residual) -> None:
        spec, refs, w = self.spec, self.refs, self.w
        self.mhc.post(refs["sub_out"], residual, self.gates)

        def body(**sc):
            eg_refs = {**self.engram_refs, **sc}
            eg = self._engram(eg_refs)
            # Full DP: dequant, projection and injection on the own rows.
            rows = engram.Engram(self.rs.engram, eg_refs, self.rank) if spec.own else eg
            parts = rows.part_streams(
                w["engram_wkv"], w["engram_wkv_s"], strip_prefix(sc, "wkv_")
            )
            parts[0].start(e, 0)
            qk = rows.qk_copies(w["engram_qk"].at[e], sc["qk_sem"].at[0])
            for copy in qk:
                copy.start()
            if spec.engram_host:
                table, staging = w["engram_table"], self.o["engram_staging"]

                # Static layer per branch: the host tile bases and semaphores
                # are per layer.
                def rows_of(k):
                    eg.gather_host(table, staging, k, k)  # into gathered[k]

                _for_static(e, 2, rows_of)
                gathered = eg_refs["ag_gathered"].at[e]
            else:
                table = w["engram_table"].at[e]
                if spec.large:  # scoped windows: this layer's rows now
                    eg.start_gather(table, e)
                gathered = eg.gather(table, e, e)
                if spec.run_layers > ENGRAM_LAYERS[1] and not spec.large:
                    _when(e == 0, lambda: eg.start_gather(w["engram_table"].at[1], 1))
            if spec.own:
                gathered = self._own_engram_rows(gathered, sc["picked"])
            rows.dequant(gathered)
            for copy in qk:
                copy.wait()
            keep = self.ls["keep"]
            if rows.spec.copy_parallel:
                rows.project_inject_copies(parts, e, residual, keep, e)
            else:
                rows.project_inject(parts, e, residual, keep)

        pl.run_scoped(body, **EngramSlot.scoped(spec))
        pre = self.mhc.pre_value if spec.mhc_deferred else self.mhc.pre
        pre(
            residual,
            self.gates,
            refs["value"],
            slot=self._param_slot(0),
            boundary=2 * layer,
        )

    def _own_engram_rows(self, gathered, picked):
        """Full DP: each column's rows of the rank's own rows (``r * O ..``,
        whole sublane tiles) from the gathered rows of every row; padding rows
        zero, as the gather's."""
        rs, every = self.rs, self.spec.engram
        o, op, cols = rs.rows, rs.engram.padded_rows, every.cols
        first = self.rank * o
        for src in range(self.spec.ranks):
            for i in range(cols):
                start = pl.multiple_of(i * every.padded_rows + first, 8)
                picked[src, pl.ds(i * op, o), :] = gathered[src, pl.ds(start, o), :]
                if op > o:
                    picked[src, pl.ds(i * op + o, op - o), :] = jnp.zeros(
                        (op - o, LANES), I32
                    )
        return picked

    def boundary_a(self, layer, *, engram_layer, ced_layer=False) -> None:
        def fused():
            _if_else(
                ced_layer,
                lambda: self._ced_boundary(layer),
                lambda: self._boundary(2 * layer, 0),
            )

        _if_else(engram_layer, lambda: self._engram_boundary(layer), fused)
        self._prefetch_boundary(2 * layer + 1, 1)

    # DSpark handoff ---------------------------------------------------------------
    def _draft_features(self, layer) -> None:
        """The stock ``_residual_mean`` of the residual after boundary A's post
        (the fused form updates the residual before its pre): ``bf16(((s0 + s2)
        + (s1 + s3)) * 0.25)`` of the four copies, into ``draft_features``
        columns ``(layer - 37) * 5120 ..``."""
        self._residual_scope(
            lambda residual: self._residual_mean(layer, residual), store=False
        )

    def _residual_mean(self, layer, residual) -> None:
        spec = self.rs
        column = (layer - DSPARK_TARGETS[0]) * HIDDEN
        features = self.o["own_draft_features" if self.spec.own else "draft_features"]

        def body(stage, sem):
            for c0 in range(0, HIDDEN, 1280):
                streams = [
                    residual[:, pl.ds(m * HIDDEN + c0, 1280)].astype(F32)
                    for m in range(4)
                ]
                total = (streams[0] + streams[2]) + (streams[1] + streams[3])
                stage[:, pl.ds(c0, 1280)] = (total * 0.25).astype(BF16)
            copy = pltpu.make_async_copy(
                stage, features.at[:, pl.ds(column, HIDDEN)], sem.at[0]
            )
            copy.start()
            copy.wait()

        pl.run_scoped(
            body,
            pltpu.VMEM((spec.padded, HIDDEN), BF16),
            pltpu.SemaphoreType.DMA((1,)),
        )

    def _target_handoff(self) -> None:
        """Every row's greedy id into SMEM ``target_ids`` and each request's
        first verify position into ``first_positions``."""
        spec, o, s = self.spec, self.o, self.s
        p = spec.padded
        lanes = round_up(p, LANES)

        def body(column, smem, sem):
            tokens = o["tokens"][...]
            if lanes > p:
                tokens = jnp.concatenate(
                    [tokens, jnp.zeros((lanes - p, LANES), I32)], axis=0
                )
            column[...] = jnp.transpose(tokens)[:8]
            copy = pltpu.make_async_copy(column, smem, sem.at[0])
            copy.start()
            copy.wait()

            @pl.loop(0, p)
            def _(t):
                o["target_ids"][t] = smem[0, t]

        pl.run_scoped(
            body,
            pltpu.VMEM((8, lanes), I32),
            pltpu.SMEM((8, lanes), I32),
            pltpu.SemaphoreType.DMA((1,)),
        )

        @pl.loop(0, spec.requests)
        def _(b):
            o["first_positions"][b] = s["positions"][b * spec.group]

    # one layer -------------------------------------------------------------------
    def layer(
        self, layer, *, first, engram_layer, compressor, indexer, kind, layers=None
    ) -> None:
        """One layer; ``layers``: every layer this code instance runs (the
        per-layer weight families select among only those)."""
        # Layer 20's boundary A only in code instances that may run it.
        ced_layer = (
            _member(layer, (CANDIDATE_SOURCE,))
            if layers is None or CANDIDATE_SOURCE in layers
            else False
        )

        def front():
            _when(
                _not(first),
                lambda: self.boundary_a(
                    layer, engram_layer=engram_layer, ced_layer=ced_layer
                ),
            )
            if self.spec.verify:
                _when(
                    _member(layer, DSPARK_TARGETS), lambda: self._draft_features(layer)
                )
            # Boundary 0's gates come whole from the token table.
            finish = None
            if first is not True:
                run = self._finish_boundary(2 * layer, 0)
                finish = run and (lambda: _when(_not(first), run))
            self.attention(
                layer,
                kind=kind,
                compressor=compressor,
                indexer=indexer,
                before_reduce=lambda: None,
                meanwhile=finish,
            )

        self.attention.with_qa_ring(layer, front)
        self._boundary(2 * layer + 1, 1)
        self._prefetch_boundary(2 * layer + 2, 0)

        self.moe_slot(layer, layers, self._finish_boundary(2 * layer + 1, 1))

    def _flags(self, layer):
        return dict(
            first=layer == 0,
            engram_layer=_member(layer, ENGRAM_LAYERS),
            compressor=_member(layer, COMPRESSOR_SOURCES),
            indexer=_member(layer, INDEXER_LAYERS),
            kind=core_kind(layer),
        )

    def layers_traced(self) -> None:
        @pl.loop(0, self.spec.run_layers)
        def _(layer):
            self.layer(layer, **self._flags(layer))

    def layers_segments(self) -> None:
        """L0, L1 peeled; ratio-2 groups; L20; 21-23; candidate groups."""
        static = self.layer
        reuse = dict(
            first=False, engram_layer=False, compressor=False, indexer=False, kind=2
        )
        static(0, **self._flags(0))
        static(1, **self._flags(1))

        ratio2 = tuple(2 + 6 * g for g in range(3))
        consumers = tuple(24 + 4 * g for g in range(4))

        @pl.loop(0, 3)
        def _(g):
            source = 2 + 6 * g
            static(
                source,
                first=False,
                engram_layer=g == 2,
                compressor=True,
                indexer=True,
                kind=1,
                layers=ratio2,
            )

            @pl.loop(1, 6)
            def _(j):
                static(
                    source + j,
                    **reuse,
                    layers=tuple(s + k for s in ratio2 for k in range(1, 6)),
                )

        static(20, **self._flags(20))

        @pl.loop(21, 24)
        def _(layer):
            static(layer, **reuse, layers=(21, 22, 23))

        @pl.loop(0, 4)
        def _(g):
            source = 24 + 4 * g
            static(
                source,
                first=False,
                engram_layer=False,
                compressor=False,
                indexer=True,
                kind=3,
                layers=consumers,
            )

            @pl.loop(1, 4)
            def _(j):
                static(
                    source + j,
                    **reuse,
                    layers=tuple(s + k for s in consumers for k in range(1, 4)),
                )

    def layers_grouped(self) -> None:
        """The leaders' copy (layer kind traced), each leader followed by its
        reuse layers in the shared reuse copy."""
        leaders = (0, 1, *INDEXER_LAYERS)
        ends = (*leaders[1:], LAYERS)
        reuse_layers = tuple(i for i in range(LAYERS) if i not in leaders)
        reuse = dict(
            first=False, engram_layer=False, compressor=False, indexer=False, kind=2
        )

        @pl.loop(0, len(leaders))
        def _(i):
            leader = _lookup(i, leaders)
            self.layer(leader, **self._flags(leader))

            @pl.loop(leader + 1, _lookup(i, ends))
            def _(layer):
                self.layer(layer, **reuse, layers=reuse_layers)

    # exit ------------------------------------------------------------------------
    def exit(self) -> None:
        spec, refs, w = self.spec, self.refs, self.w
        self.mhc.wait_params(2 * spec.layers, 0)
        self._residual_scope(
            lambda residual: self.mhc.final(
                refs["sub_out"], residual, self.gates, refs["value"], slot=0
            ),
            store=False,
        )
        self.attention.drain()
        if spec.engram_host and spec.run_layers <= ENGRAM_LAYERS[1]:
            # L14 did not run: its host tiles are still in flight.
            self._engram(self.engram_refs).retire_host(
                w["engram_table"], self.o["engram_staging"], 1
            )
        handoffs = self._own_handoffs() if spec.own else []
        for copy in handoffs:
            copy.start()  # under the head
        if spec.own:
            self._own_head()
        else:

            def body(**sc):
                hd_refs = {**sc, **strip_prefix(refs, "hd_")}
                hd = head.Head(
                    spec.head,
                    hd_refs,
                    w["lm_head"],
                    self.rank,
                    row0=0,
                    shard=self.shard,
                )
                hd.start()
                sample = None
                if spec.sampling:
                    sample = (self.caches["sample_rows"], self.s["sample_mode"][0])
                hd(refs["value"], self.o["tokens"], slot=0, sample=sample)
                if spec.verify:
                    self._target_handoff()

            pl.run_scoped(body, **spec.scoped_scratch()["head"])
        for copy in handoffs:
            copy.wait()

    def _own_head(self) -> None:
        """Full DP: the owners' final rows gathered to every rank (owner-major,
        padded blocks), the head on them, each owner block's tokens to its
        step rows."""
        spec, refs, w = self.spec, self.refs, self.w
        own = spec.moe.owner_rows_spec
        o = self.rs.rows

        def body(**sc):
            hd_refs = {**sc, **strip_prefix(refs, "hd_")}
            hd = head.Head(
                spec.head, hd_refs, w["lm_head"], self.rank, row0=0, shard=self.shard
            )
            hd.start()  # the first vocabulary tiles travel during the gather
            sync = {k: refs["moe_own_" + k] for k in own.sync()}
            gather = collectives.OwnerAllGather(
                own, {**sync, **strip_prefix(sc, "own_")}, self.rank
            )
            gather(refs["value"])
            gather.unpack(sc["hidden"])
            tokens = sc.get("own_tokens", self.o["tokens"])
            sample = None
            if spec.sampling:  # the table's rows are owner-major, as ``hidden``
                sample = (self.caches["sample_rows"], self.s["sample_mode"][0])
            hd(sc["hidden"], tokens, slot=0, sample=sample)
            if "own_tokens" in sc:
                for r in range(spec.ranks):
                    self.o["tokens"][pl.ds(r * o, o), :] = tokens[
                        pl.ds(r * own.owned_p, o), :
                    ]
            if spec.verify:
                self._target_handoff()

        pl.run_scoped(body, **spec.scoped_scratch()["head"])

    def _own_handoffs(self) -> list:
        """Full DP: copies of the rank's own handoff rows (``own_*``) into
        every rank's handoff at its step rows: one local copy and one remote
        copy per peer per handoff (waited at the end; the commit reads the
        handoffs after the step)."""
        refs, o = self.refs, self.o
        rows = self.rs.rows
        first = self.rank * rows
        copies: list = []
        for k, name in enumerate(self.spec.own_handoff_shapes()):
            dst_name = name[len("own_") :]
            src, dst = o[name], o[dst_name]
            scale = 8 if dst_name == "ring_rows" else 1
            if dst_name == "draft_features":
                src = src.at[pl.ds(0, rows)]
                dst = dst.at[pl.ds(first, rows)]
            else:
                src = src.at[:, pl.ds(0, scale * rows)]
                dst = dst.at[:, pl.ds(scale * first, scale * rows)]
            copies.append(pltpu.make_async_copy(src, dst, refs["xo_local_sem"].at[k]))
            for peer in range(1, self.spec.ranks):
                copies.append(
                    _RemoteCopy(
                        pltpu.make_async_remote_copy(
                            src_ref=src,
                            dst_ref=dst,
                            send_sem=refs["xo_send_sem"].at[k],
                            recv_sem=refs["xo_recv_sem"].at[k],
                            device_id=(self.rank ^ peer,),
                            device_id_type=pl.DeviceIdType.MESH,
                        )
                    )
                )
        return copies

    def run(self) -> None:
        self.entry()
        if self.spec.loop == "traced":
            self.layers_traced()
        elif self.spec.loop == "grouped":
            self.layers_grouped()
        else:
            self.layers_segments()
        self.exit()


# -- the call --


def bound_caches(pool: BoundPool, refs: dict) -> dict[str, Any]:
    """The stack's pools as views of vLLM's banks (``pool_bank*`` word rows,
    the rings as their int32 bits; ``scale_bank*``), popped from ``refs``."""
    n = len(pool.bank_rows)

    def banks(prefix):
        return tuple(refs.pop(f"{prefix}{k}") for k in range(n))

    words, scales = banks("pool_bank"), banks("scale_bank")
    rows = layered.Banked(words, pool.bank_rows)
    return {
        "swa_pool": layered.Banked(words, pool.units, unit_rows=128),
        "record_pool": rows,
        "index_key_pool": rows,
        "ring_pool": rows,
        "record_scale_pool": layered.Banked(scales, pool.bank_rows),
    }


def stack_kernel(spec: StackSpec, *, interpret=None, side_effects: bool = True):
    """The per-rank ``pallas_call`` (call it inside a ``shard_map`` over the
    host's ranks): ``f(*scalars, *weights)`` in the orders of
    :meth:`StackSpec.scalar_shapes` and :meth:`StackSpec.weight_shapes` (a
    ``per_layer`` family as ``layers`` operands of its per-layer shape),
    returning the outputs of :meth:`StackSpec.output_shapes` in order."""
    vmem_plan(spec)
    scalar_names = list(spec.scalar_shapes())
    weight_names = list(spec.weight_shapes())
    cache_names = list(spec.cache_shapes())
    outputs = spec.output_shapes()
    out_names = list(outputs)
    persistent = spec.persistent_scratch()
    scratch_names = list(persistent)
    ns, nw, nc = len(scalar_names), len(weight_names), len(cache_names)
    no = len(out_names)

    counts = [spec.layers if name in spec.per_layer else 1 for name in weight_names]
    nw = sum(counts)

    def kernel(*args):
        scalars = dict(zip(scalar_names, args[:ns]))
        weights, at = {}, ns
        for name, count in zip(weight_names, counts):
            group = args[at : at + count]
            weights[name] = (
                layered.PerLayer(group) if name in spec.per_layer else group[0]
            )
            at += count
        caches = dict(zip(cache_names, args[ns + nw : ns + nw + nc]))
        if spec.pool is not None:
            caches |= bound_caches(spec.pool, caches)
        elif spec.swa_banks:
            banks = [caches.pop(f"swa_bank{k}") for k in range(len(spec.swa_banks))]
            caches["swa_pool"] = layered.Banked(tuple(banks), spec.swa_banks)
        outs = dict(zip(out_names, args[ns + nw + nc : ns + nw + nc + no]))
        refs = dict(zip(scratch_names, args[ns + nw + nc + no :]))
        Stack(spec, scalars, weights, caches, outs, refs).run()

    spaces = {
        "vmem": pltpu.MemorySpace.VMEM,
        "hbm": pltpu.HBM,
        "smem": pltpu.SMEM,
        "any": pl.ANY,
    }
    host = {"engram_table"} if spec.engram_host else set()
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=ns,
        grid=(),
        in_specs=[
            pl.BlockSpec(memory_space=pl.HOST if name in host else pltpu.HBM)
            for name, count in zip(weight_names, counts)
            for _ in range(count)
        ]
        + [pl.BlockSpec(memory_space=pltpu.HBM)] * nc,
        out_specs=[pl.BlockSpec(memory_space=spaces[o[2]]) for o in outputs.values()],
        scratch_shapes=[persistent[name] for name in scratch_names],
    )
    return pl.pallas_call(
        kernel,
        out_shape=[jax.ShapeDtypeStruct(o[0], o[1]) for o in outputs.values()],
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            collective_id=collectives.COLLECTIVE_ID,
            vmem_limit_bytes=spec.vmem_limit,
            has_side_effects=side_effects,
            disable_bounds_checks=True,
        ),
        interpret=interpret if interpret is not None else False,
        name=f"dsv41_stack_t{spec.rows}_{spec.experts_layout}_{spec.loop}",
    )
