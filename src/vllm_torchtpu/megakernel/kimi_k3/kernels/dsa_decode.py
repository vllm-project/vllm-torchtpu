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
"""Kimi-K3.1's DSA indexer inside the K3 decode megakernel (TP32, DCP32).

Each rank holds one index head per MLA layer: its ``wq_b`` rows in ``m_qb``
columns 768:896 and its ``weights_proj`` row in ``m_knorm`` lanes 768:.
:class:`IndexScorer` is one layer's indexer: a step whose rows all have
context of at most ``INDEX_TOPK`` (:func:`scores_needed`) runs none of it,
since every token is then selected.

Scores are FP32 ``[planes, V, 128]`` (:func:`score_shape`), the select's
virtual-row layout: below eight rows a row splits into ``g = 8 / R`` parts of
``P`` tokens on virtual rows ``r g .. r g + g - 1``, from eight rows ``g = 1``
(:func:`virtual_rows`); local token ``t`` of row ``r`` is at plane
``(t % P) // 128``, virtual row ``r g + t // P``, lane ``t % 128``.

Wire fields: per batch row this rank's FP8 query values, its head weight's
BF16 projection ``v`` and the query scale's biased exponent ``e``
(:func:`query_fields`) ride the DCP query packets' fifth lane tile
(``mla_dcp.DcpAttention``), whose lanes the latent query leaves free, so every
rank receives all 32 heads with no exchange of its own:

* BF16 packets: slot 0 packet lanes 576:640 hold values 0:64, slot 1 values
  64:128, slot 2 lane 576 ``v`` and 577 ``e`` (all exact in BF16); the
  receiver zeroes lanes 576:640 before the latent attention
  (:meth:`IndexScorer.clean`).
* uint8 packets (plain FP8 B32 and B64): lanes 576:584 keep the latent
  query's scale bytes; slot 0 lanes 584:640 hold value bytes 0:56, slot 1
  bytes 56:112, slot 2 lanes 584:600 bytes 112:128, lanes 600 and 601
  ``v``'s two BF16 bytes and 602 ``e``; ``mla_dcp._unpack_fp8_query``
  clears lanes 576:640.

Every receiver forms the head weight ``w = v 2^(e - 127) 128^-0.5``
(:func:`head_weight`, ``dsa_reference.index_query``'s order), every
member's in the scorer's ``queries`` and ``weights``.

Chunked batches (B16 and up) score every row before the first chunk attends,
while the query packets of later chunks are not sent yet: there the fields
go on an all-gather of their own instead (:meth:`IndexScorer.send_fields`),
each row's :func:`field_packet` (its values as BF16 pairs, exact) into slot
``member`` of every member's persistent inbox (:func:`field_persistent_scratch`),
a row to a 32-bit lane row: Mosaic reads a traced row of a 32-bit array one lane
tile wide, not of a wider 8-bit one. At ``FIELD_BYTE_SHAPES`` the packet is
:func:`row_head_byte_packet` instead: each value as its E4M3 byte, four row-heads a
32-bit word.

The scorer (:meth:`IndexScorer.score`) scores each row over its own pages:
per 128 keys one ``[32, 128] x [128, 128]`` MXU dot of the FP8 query values
held in BF16 with the page's FP8 keys, ReLU, the head weights, a pairwise sum
of the four 8-head tiles, sublane rolls by 1, 2 and 4, then the keys'
power-of-two scales. Pages stream through a ring of ``RING_DEPTH`` DMAs in
flight (:meth:`IndexScorer.prime` at the layer start, rows in order); the new
token, not in the cache until the op commits it, is scored from the layer's own
key on every rank (``new_scores``) and stored on the rank owning its page. Once
every row is scored, the layer's ``dsa_select.TopkSelect`` selects each row's
top-k across the group (:meth:`IndexScorer.score_and_select`). Per row, rank
and the select's virtual-row layout, let ``L`` be :func:`local_length`, this
rank's local tokens among the row's first ``position + 1`` tokens (the new
token included on its owner): entries ``[0, L)`` hold scores, ``[L, ceil to
128 of L)`` -inf, and every other entry is arbitrary (unwritten; stale VMEM on TPU), so the select bounds
each row by ``L``, not by the context length. With a row split into parts of
``P`` local tokens (``P`` from :func:`score_shape`), part ``p``'s bound is
``clip(L - p P, 0, P)``.

The indexer's VMEM views overlay the projection/expert pool where an MLA
layer leaves it free (``decode_megakernel._dsa_layout``); each is a whole
number of native tiles.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.kimi_k3.config import active as _config
from vllm_torchtpu.megakernel.kimi_k3.dsa import (
    INDEX_DIM,
    INDEX_HEADS,
    INDEX_TOPK,
    QUERY_NORM_LANES,
)
from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_cache, mla_dcp

RING_DEPTH = 8  # index pages in flight while one is scored
RING_SLOTS = RING_DEPTH + 1
BLOCK_UNITS = 8  # block-major: the (sequence, page) items a loop step scores from 16 rows (half of it at 8)
BLOCK_STEPS_AHEAD = 4  # block-major steps of page DMAs in flight beyond the one scored (block_steps_ahead)
# Calls of this many rows or more (plain B256, the B64x4 verify): two steps; a deeper ring does not fit their VMEM.
BLOCK_STEPS_AHEAD_ROWS = 128
# Block-major items a step in one-pass calls at the carried fetch's shapes (block_units): a step's dots wait out the
# MXU result latency once, so wider steps pay it over more items. Verify calls (sequence_rows > 1) keep 16-item steps.
WIDE_BLOCK_UNITS = 24
VERIFY_WIDE_BLOCK_UNITS = 16
# Block-major calls' 8-row new-token groups a loop trip scores, at most (IndexScorer._score_new_tokens): one group's
# dot, head sums and stores are a dependent chain, so a trip's groups overlap.
NEW_TOKEN_GROUPS = 4
# Rows a trip of the block-major call's local-length loop (IndexScorer._score_items): each row's SMEM reads and
# arithmetic are a dependent chain, so a trip's rows overlap.
LENGTH_ROWS = 8
# Rows with pages a carried block-major step's fetches find in closed form from the cursor's (IndexScorer._fetch_step);
# the step's fetches past them take the walk's loop. Verify calls keep two, matching their 16-item steps.
FETCH_ROWS = 3
VERIFY_FETCH_ROWS = 2
# Rows a trip of the chunked calls' field read (IndexScorer.receive_fields): each row's gathers and stores are a
# dependent chain, so rows of one trip overlap.
FIELD_READ_UNROLL = 4
# Verify sequences whose fields a carried scoring step decodes for the steps after it
# (KernelConfig.dsa_fields_in_score_shapes; IndexScorer._score_items): a step's 16 items are about one sequence's pages.
FIELD_STEP_SEQUENCES = 1
FIELD_SLOTS = 8  # the fields buffer's rows a batch row: one FP32 tile (packet head slots are at most 4)
BF16_FIELD_LANE = 64  # of the packet's fifth lane tile: BF16 packet lanes 576:640
FP8_FIELD_LANE = 72  # uint8 packet lanes 584:640; 576:584 keep the latent query's scale bytes
# Calls whose fields' own all-gather sends row_head_byte_packet (each FP8 value as its byte, a quarter of field_packet's
# lane), keyed (batch, sequence_rows, group, heads) as field_relay: attention DP2's B16x4, B24x4 and B32x4 verifies.
FIELD_BYTE_SHAPES = ((32, 4, 16, 2), (48, 4, 16, 2), (64, 4, 16, 2))
DEBUG_OUTPUTS = ("x", "q_c", "queries", "weights", "scores", "mask", "new_selected", "absorbed", "merged",
                 "new_latent")
DEBUG_VIEWS = ("query_latent", "absorbed", "merged")  # the check outputs staged in VMEM views
SCOPED_NAMES = ("dsa row pages", "dsa row starts", "dsa next rows", "dsa fetch cursor", "dsa semaphores")
FIELD_NAMES = ("dsa field inbox", "dsa field semaphores")  # field_persistent_scratch's entries
BATCH_CLASSES = (1, 2, 4, 8, 16, 32, 64)  # TP32 decode batches the scorer is built and checked for
ATTENTION_DP2_ROWS = (24, 40, 48, 96, 128)  # also DP groups' rows at attention DP2 (plain B48, B80, B96, B48x4 and B256)
# The most rows one select call takes outside KernelConfig.dsa_select_capped_tokens (whose calls may take up to
# dsa_select.MAX_BLOCKS 8-row blocks): plain B256's 128 group rows keep their halves.
SELECT_MAX_ROWS = 96
# Diagnostic ablations of the scorer (KernelConfig.dcp_skip; results invalid, timing only): never run; no page DMAs
# (each fetch's table read and slot are kept, sunk into SMEM); no cursor walk or table reads; no dots (a constant
# store: every load that feeds them, keys, exponents, queries and weights, goes too); no store; the select
# compiled, never run (dsa_select.TopkSelect).
INDEX_SKIPS = ("index_off", "index_dma", "index_fetch", "index_dots", "index_store", "index_select")


def scores_needed(position_ref, batch: int):
    """Whether a step scores: some row's context (its position plus one)
    exceeds ``INDEX_TOPK``. Below it every token is selected and the step is
    Kimi-K3's dense attention."""
    last = position_ref[0]
    for b in range(1, batch):
        last = jnp.maximum(last, position_ref[b])
    return last + 1 > INDEX_TOPK


def local_pages(tokens, owner, page_tokens: int, group: int):
    """This rank's pages among a row's first ``tokens`` tokens: the global
    pages ``g < ceil(tokens / page_tokens)`` with ``g % group == owner``
    (``tokens >= 0``, ``0 <= owner < group``; Python or traced integers)."""
    return mla_dcp.div_mod(mla_dcp.div_mod(tokens + page_tokens - 1, page_tokens)[0] + group - 1 - owner, group)[0]


def local_length(position, owner, page_tokens: int, group: int):
    """``L``, the scores contract's bound: this rank's local tokens among a
    row's first ``position + 1`` tokens (the new token included on its owner),
    the full global pages ``g < (position + 1) // page_tokens`` with ``g %
    group == owner`` plus the partial page's tokens on its owner (Python or
    traced integers)."""
    full, partial = mla_dcp.div_mod(position + 1, page_tokens)
    whole = mla_dcp.div_mod(full + group - 1 - owner, group)[0]
    return whole * page_tokens + jnp.where(mla_dcp.div_mod(full, group)[1] == owner, partial, 0)


def compile_size(rows: int, sequence_rows: int) -> int:
    """The requests of a program whose attention group calls hold ``rows`` rows."""
    return rows * _config().attention_dp // sequence_rows


def fields_on_packets(batch: int, sequence_rows: int = 1) -> bool:
    """Whether a call of ``batch`` rows sends the index fields on its query
    packets; chunked calls and calls of eight rows at the compile sizes of
    ``KernelConfig.dsa_fields_own_gather_batches`` send them on their own
    all-gather."""
    own = batch == 8 and compile_size(batch, sequence_rows) in _config().dsa_fields_own_gather_batches
    return not (mla_dcp.chunked(batch) or own)


def select_rows(batch: int, local_tokens: int, sequence_rows: int = 1) -> int:
    """The rows one score-and-select pass holds: ``batch``, or half of it when
    ``batch`` rows of ``local_tokens`` scores exceed
    ``KernelConfig.dsa_select_row_tokens`` (the halves are whole 8-row tiles
    and whole verify sequences; decode_megakernel._dsa_layout), a quarter when
    the halves are themselves of ``dsa_select_split_rows`` rows or more and
    exceed it (attention DP2's 128 group rows at wide tables: 32-row passes),
    and at least halves above ``SELECT_MAX_ROWS``, but one pass at DCP32's
    B16x4 verify at any table width and within the width of the one-pass form
    (:func:`capped_tokens`)."""
    config = _config()
    if mla_dcp.verify_shape(batch, sequence_rows) == (16, 4):
        return batch
    if local_tokens <= _capped_width(batch, sequence_rows):
        return batch
    if batch >= config.dsa_select_split_rows and (batch * local_tokens > config.dsa_select_row_tokens
                                                  or batch > SELECT_MAX_ROWS):
        half = batch // 2
        if half >= config.dsa_select_split_rows and half * local_tokens > config.dsa_select_row_tokens:
            return half // 2
        return half
    return batch


def _capped_width(batch: int, sequence_rows: int) -> int:
    """``KernelConfig.dsa_select_capped_tokens``' local tokens for calls of
    ``batch`` rows of ``sequence_rows`` a sequence under attention DP; 0 for
    others."""
    config = _config()
    if config.attention_dp == 1:
        return 0
    widths = {(rows, *(more or (1,))): tokens for rows, tokens, *more in config.dsa_select_capped_tokens}
    return widths.get((batch, sequence_rows), 0)


def capped_tokens(batch: int, local_tokens: int, page_tokens: int, sequence_rows: int = 1) -> int:
    """``KernelConfig.dsa_select_capped_tokens``: the local tokens a row the
    one-pass form of a call under attention DP holds, where
    :func:`select_rows` splits ``batch`` rows of ``local_tokens`` in halves;
    0 elsewhere. Only a step whose rows all fit it (:func:`fits_capped`) runs it."""
    tokens = _capped_width(batch, sequence_rows)
    if select_rows(batch, local_tokens, sequence_rows) == batch:
        return 0
    if tokens % page_tokens:
        raise ValueError(f"the one-pass form's {tokens} local tokens are not whole {page_tokens}-token pages")
    return tokens


def fits_capped(positions, tokens: int, page_tokens: int, group: int):
    """Whether every row at ``positions`` (traced) holds at most ``tokens``
    local tokens (a multiple of ``page_tokens``) on every member: member 0
    holds the most pages of a row."""
    return local_pages(jnp.max(positions) + 1, 0, page_tokens, group) * page_tokens <= tokens


def block_units(rows: int, sequence_rows: int, one_pass: bool = False) -> int:
    """``KernelConfig.dsa_score_block_major``: the (sequence, page) items a
    block-major loop step scores in calls of ``rows`` rows (:func:`select_rows`),
    ``BLOCK_UNITS`` from 16 rows and half of it at 8 (also at one sequence of 4 at
    the compile sizes of ``KernelConfig.dsa_score_four_rows_batches``; all of it at
    ``KernelConfig.dsa_score_full_steps_shapes``), ``WIDE_BLOCK_UNITS``
    (``VERIFY_WIDE_BLOCK_UNITS`` at ``sequence_rows`` > 1) from 16 rows of a call of every row
    (``one_pass``) at :func:`fetch_carry`'s shapes; 0 (the
    per-sequence page loop) when off, below 8 rows otherwise, for sequences that
    do not divide 8, or without grouped new tokens."""
    config = _config()
    if not (config.dsa_score_block_major and config.dsa_group_new_tokens) or 8 % sequence_rows:
        return 0
    if rows < 8:
        four = rows == sequence_rows == 4 and compile_size(rows, sequence_rows) in config.dsa_score_four_rows_batches
        return BLOCK_UNITS // 2 if four else 0
    if (rows == 8 and config.attention_dp == 2
            and (compile_size(rows, sequence_rows), sequence_rows) in config.dsa_score_full_steps_shapes):
        return BLOCK_UNITS
    if rows >= 16 and one_pass and fetch_carry(rows, sequence_rows):
        return WIDE_BLOCK_UNITS if sequence_rows == 1 else VERIFY_WIDE_BLOCK_UNITS
    return BLOCK_UNITS if rows >= 16 else BLOCK_UNITS // 2


def block_steps_ahead(units: int, batch: int) -> int:
    """Block-major steps whose pages are in flight while one is scored in calls of ``batch`` rows: wider steps
    keep at least as many pages in flight as ``BLOCK_UNITS``-item ones; two from ``BLOCK_STEPS_AHEAD_ROWS`` rows."""
    ahead = BLOCK_STEPS_AHEAD if batch < BLOCK_STEPS_AHEAD_ROWS else 2
    return -(-ahead * BLOCK_UNITS // units) if units > BLOCK_UNITS else ahead


def ring_slots(batch: int, local_tokens: int, sequence_rows: int = 1) -> int:
    """Index pages the scorer's ring holds: ``RING_SLOTS``, or block-major
    (:func:`block_units`) a slot per item of each step in flight and the one
    scored."""
    rows = select_rows(batch, local_tokens, sequence_rows)
    units = block_units(rows, sequence_rows, one_pass=rows == batch)
    return units * (block_steps_ahead(units, batch) + 1) if units else RING_SLOTS


def ring_in_attention(batch: int, local_tokens: int, sequence_rows: int = 1) -> bool:
    """Whether the ring overlays the select's views in the MLA layer's
    attention allocation (``decode_megakernel._dsa_layout``) instead of region
    B: block-major in one score-and-select pass, where the select first writes
    its views after the scorer's last read of the ring; primed once the down
    dots are done."""
    rows = select_rows(batch, local_tokens, sequence_rows)
    return rows == batch and block_units(rows, sequence_rows) > 0


def semaphore_ring(batch: int, sequence_rows: int = 1) -> int:
    """The most ring slots :func:`ring_slots` gives at ``batch`` over every
    context (one pass or halves): the semaphores :func:`scoped_scratch` holds."""
    best = RING_SLOTS
    for rows in {batch, batch // 2}:
        units = block_units(rows, sequence_rows, one_pass=rows == batch)
        if units:
            best = max(best, units * (block_steps_ahead(units, batch) + 1))
    return best


def virtual_rows(rows: int) -> tuple[int, int]:
    """``(V, g)``: the score buffer's virtual rows and each row's parts. Below
    eight rows, rows pad to 1, 2, 4 or 8 and split into ``8 / R`` parts on
    eight virtual rows; from eight, rows pad to a multiple of 8, one part each."""
    if rows < 8:
        return 8, 8 // (1 << (rows - 1).bit_length())
    return -(-rows // 8) * 8, 1


def score_shape(local_tokens: int, rows: int) -> tuple[int, int, int]:
    """``(planes, V, 128)``: ``local_tokens`` a row padded to whole 128-token
    lane rows in each of its parts."""
    vrows, parts = virtual_rows(rows)
    return (-(-local_tokens // (parts * 128)), vrows, 128)


def scores_by_row(scores, rows: int):
    """numpy ``[planes, V, 128]`` -> ``[rows, T]``: the inverse of the placement."""
    planes, _, lanes = scores.shape
    parts = virtual_rows(rows)[1]
    out = np.asarray(scores)[:, : rows * parts].reshape(planes, rows, parts, lanes)
    return out.transpose(1, 2, 0, 3).reshape(rows, parts * planes * lanes)


def head_weight(v, exponent):
    """FP32 ``v 2^(e - 127) 128^-0.5``: a head weight with its query's
    power-of-two scale and ``128^-0.5`` folded in (dsa_reference.index_query)."""
    return v * dsa_cache.power_of_two(exponent - 127) * INDEX_DIM**-0.5


def query_fields(q_projection, v_projection):
    """``(values f32 [B, 128], v f32 [B, 1], exponent int32 [B, 1])`` of one
    index head: ``q_projection`` (``q_c @ wq_b``, BF16) as FP8 values with a
    power-of-two scale per row (``dsa_cache.encode_index_keys`` with the query
    floor; ``exponent`` its biased exponent), and ``v_projection`` (FP32 ``x .
    weights_proj``) rounded to BF16, times ``32^-0.5`` rounded to BF16 again."""
    values, exponent = dsa_cache.encode_index_keys(q_projection, floor=dsa_cache.QUERY_AMAX_FLOOR)
    v = (v_projection.astype(jnp.bfloat16).astype(jnp.float32) * INDEX_HEADS**-0.5).astype(jnp.bfloat16)
    return values, v.astype(jnp.float32), exponent


def row_dot(x, row, *, loop=False):
    """FP32 ``x [B, H] . row [1, H]`` per row: exact products of 128-lane
    tiles accumulated in order, then one lane sum (no ``[B, H]`` FP32
    temporary, no one-column MXU dot)."""
    tiles = x.shape[1] // 128
    if loop and tiles > 1 and (tiles - 1) % 5 == 0:
        # ``loop`` (x and row are refs; the B256 VMEM profile) a real loop (five tiles an iteration, the same addition order). Unrolled over every tile the
        # scheduler hoists all the products ahead of the serial sum and holds them: [B, 128] FP32 per tile, all of them live.
        def tile(start):
            return x[:, pl.ds(start, 128)].astype(jnp.float32) * row[:, pl.ds(start, 128)].astype(jnp.float32)

        def body(group, total):
            base = pl.multiple_of(128 + group * 640, 128)
            for k in range(5):
                total = total + tile(base + k * 128)
            return total

        total = jax.lax.fori_loop(0, (tiles - 1) // 5, body, tile(0))
        return jnp.sum(total, axis=1, keepdims=True)
    total = None
    for start in range(0, x.shape[1], 128):
        term = x[:, start:start + 128].astype(jnp.float32) * row[:, start:start + 128].astype(jnp.float32)
        total = term if total is None else total + term
    return jnp.sum(total, axis=1, keepdims=True)


def bf16_fields(values, v, exponent, *, roll=pltpu.roll):
    """The BF16 packets' fifth lane tile of head slots 0, 1 and 2: FP32
    ``[B, 128]`` each, zero below ``BF16_FIELD_LANE`` (module docstring)."""
    lane = jax.lax.broadcasted_iota(jnp.int32, values.shape, 1)
    upper = lane >= BF16_FIELD_LANE
    third = jnp.where(lane == BF16_FIELD_LANE, v,
                      jnp.where(lane == BF16_FIELD_LANE + 1, exponent.astype(jnp.float32), 0.0))
    return jnp.where(upper, roll(values, BF16_FIELD_LANE, 1), 0.0), jnp.where(upper, values, 0.0), third


def fp8_fields(values, v, exponent, *, roll=pltpu.roll):
    """The uint8 packets' fifth lane tile of head slots 0, 1 and 2 as int32
    byte values, zero below ``FP8_FIELD_LANE`` (module docstring)."""
    lane = jax.lax.broadcasted_iota(jnp.int32, values.shape, 1)
    codes = jax.lax.bitcast_convert_type(values.astype(jnp.float8_e4m3fn), jnp.uint8).astype(jnp.int32)
    upper = lane >= FP8_FIELD_LANE
    bits = jax.lax.bitcast_convert_type(v, jnp.int32)
    third = (jnp.where(upper & (lane < 88), roll(codes, 88, 1), 0)
             + jnp.where(lane == 88, (bits >> 16) & 255, 0) + jnp.where(lane == 89, (bits >> 24) & 255, 0)
             + jnp.where(lane == 90, exponent, 0))
    return jnp.where(upper, roll(codes, 72, 1), 0), jnp.where(upper, roll(codes, 16, 1), 0), third


def e4m3_values(codes):
    """FP32 values of finite E4M3 byte codes (int32), by bit arithmetic; the
    sign is set through the bits (Mosaic lowers a negation as ``0 - x``,
    which turns -0 into +0)."""
    exponent = (codes >> 3) & 15
    mantissa = codes & 7
    normal = jax.lax.bitcast_convert_type(((exponent + 120) << 23) | (mantissa << 20), jnp.float32)
    magnitude = jnp.where(exponent > 0, normal, mantissa.astype(jnp.float32) * 2.0**-9)
    signed = jax.lax.bitcast_convert_type(magnitude, jnp.int32) | ((codes & 128) << 24)
    return jax.lax.bitcast_convert_type(signed, jnp.float32)


def read_bf16_fields(first, second, third, *, roll=pltpu.roll):
    """``(values f32 [G, 128], w f32 [G, 1])`` of every member from its BF16
    packet's head slots 0, 1 and 2 (fifth lane tile, FP32 ``[G, 128]`` each)."""
    lane = jax.lax.broadcasted_iota(jnp.int32, first.shape, 1)
    values = jnp.where(lane < BF16_FIELD_LANE, roll(first, BF16_FIELD_LANE, 1), second)
    v = jnp.sum(jnp.where(lane == BF16_FIELD_LANE, third, 0.0), axis=1, keepdims=True)
    exponent = jnp.sum(jnp.where(lane == BF16_FIELD_LANE + 1, third, 0.0), axis=1, keepdims=True)
    return values, head_weight(v, exponent.astype(jnp.int32))


def read_fp8_fields(first, second, third, *, roll=pltpu.roll):
    """As :func:`read_bf16_fields` from uint8 packets (int32 byte values)."""
    lane = jax.lax.broadcasted_iota(jnp.int32, first.shape, 1)
    codes = jnp.where(lane < 56, roll(first, 56, 1), jnp.where(lane < 112, roll(second, 112, 1), roll(third, 40, 1)))

    def byte(at):
        return jnp.sum(jnp.where(lane == at, third, 0), axis=1, keepdims=True)

    v = jax.lax.bitcast_convert_type((byte(89) << 24) | (byte(88) << 16), jnp.float32)
    return e4m3_values(codes), head_weight(v, byte(90))


def field_packet(values, v, exponent, *, roll=pltpu.roll):
    """The fields' all-gather packet of every row, int32 ``[B, 128]``: lane
    ``w < 64`` the BF16 bits of ``values`` lanes ``w`` (low half) and ``w +
    64`` (high half), exact for FP8 values; lane 64 ``v``'s bits, 65
    ``exponent``, the rest zero."""
    bits = jax.lax.shift_right_logical(jax.lax.bitcast_convert_type(
        values.astype(jnp.bfloat16).astype(jnp.float32), jnp.int32), 16)
    lane = jax.lax.broadcasted_iota(jnp.int32, values.shape, 1)
    words = bits | jnp.left_shift(roll(bits, 64, 1), 16)
    return (jnp.where(lane < 64, words, 0) + jnp.where(lane == 64, jax.lax.bitcast_convert_type(v, jnp.int32), 0)
            + jnp.where(lane == 65, exponent, 0))


def read_field_packet(packet, *, roll=pltpu.roll):
    """``(values f32 [G, 128], w f32 [G, 128])`` of every member from its
    :func:`field_packet` ``[G, 128]`` (lanes past 65 ignored), ``w`` on every
    lane: ``v`` and the exponent come by lane gathers (as ``dsa_gather._lanes_at``), not
    lane sums, whose cross-lane reductions are the row loop's critical path."""
    lane = jax.lax.broadcasted_iota(jnp.int32, packet.shape, 1)
    low = jax.lax.bitcast_convert_type(jnp.left_shift(packet, 16), jnp.float32)
    high = jax.lax.bitcast_convert_type(packet & jnp.int32(-65536), jnp.float32)
    values = jnp.where(lane < 64, low, roll(high, 64, 1))

    def lane_value(at):
        return jnp.take_along_axis(packet, jnp.full(packet.shape, at, jnp.int32), axis=1,
                                   mode="promise_in_bounds", wrap_negative_indices=False)

    v = jax.lax.bitcast_convert_type(lane_value(64), jnp.float32)
    return values, head_weight(v, lane_value(65))


def e4m3_codes(values):
    """E4M3 byte codes (int32) of FP32 ``values`` that are E4M3 values (:func:`dsa_cache.encode_index_keys`'
    codes), :func:`e4m3_values`' inverse by bit arithmetic: the sign through the bits, so -0 keeps it."""
    bits = jax.lax.bitcast_convert_type(values, jnp.int32)
    magnitude = bits & 0x7FFFFFFF
    exponent = magnitude >> 23
    normal = ((exponent - 120) << 3) | ((magnitude >> 20) & 7)
    # Below the least normal 2^-6 a multiple of 2^-9: its count, exact, by the 2^23 addition.
    subnormal = jax.lax.bitcast_convert_type(
        jax.lax.bitcast_convert_type(magnitude, jnp.float32) * 512.0 + 2.0**23, jnp.int32) - 0x4B000000
    return jnp.where(exponent >= 121, normal, subnormal) | (jax.lax.shift_right_logical(bits, 24) & 128)


def row_head_bytes(batch: int, sequence_rows: int, group: int, heads: int) -> bool:
    """Whether a call's field packet is :func:`row_head_byte_packet` (``FIELD_BYTE_SHAPES``)."""
    return (batch, sequence_rows, group, heads) in FIELD_BYTE_SHAPES


def row_head_byte_packet(values, v, exponent):
    """The fields' all-gather packet with each FP8 value as its byte, int32 ``[Q + 8, 128]`` for the heads'
    :func:`query_fields` (sequences, one ``[B, 128]`` / ``[B, 1]`` entry a head), ``Q = heads B / 4``: row-head
    ``q = k B + r`` (head ``k``, row ``r``) keeps its value codes in byte ``q // Q`` of word row ``q % Q``, lane by
    lane; row ``Q`` holds every row-head's ``v`` bits at lane ``q``, row ``Q + 1`` its exponent, the rest zero."""
    codes = jnp.concatenate([e4m3_codes(value) for value in values], axis=0)
    quarter = codes.shape[0] // 4
    if codes.shape[0] > 128 or quarter % 8:
        raise ValueError(f"byte field packets take at most 128 row-heads, a multiple of 32, not {codes.shape[0]}")
    # A non-finite value's code (past 255) stays in its own byte.
    words = functools.reduce(jnp.bitwise_or, [jnp.left_shift(codes[b * quarter:(b + 1) * quarter] & 255, 8 * b)
                                              for b in range(4)])
    lane = jax.lax.broadcasted_iota(jnp.int32, codes.shape, 1)
    row = jax.lax.broadcasted_iota(jnp.int32, codes.shape, 0)

    def on_lanes(columns):  # [heads B, 1] int32: row-head q's at lane q
        return jnp.sum(jnp.where(lane == row, jnp.concatenate(columns, axis=0), 0), axis=0, keepdims=True)

    v_bits = on_lanes([jax.lax.bitcast_convert_type(x, jnp.int32) for x in v])
    return jnp.concatenate((words, v_bits, on_lanes(list(exponent)), jnp.zeros((6, 128), jnp.int32)), axis=0)


def read_row_head_byte_packets(packets, v_bits, exponents, byte, at):
    """``(values f32 [G, 128], w f32 [G, 128])`` of one row-head of every member from :func:`row_head_byte_packet`:
    ``packets`` its word rows ``[G, 128]``, ``v_bits`` and ``exponents`` the ``v`` and exponent rows, ``byte`` and
    ``at`` (traced) its byte and lane; ``w`` on every lane, as :func:`read_field_packet`."""
    codes = jnp.right_shift(packets, 8 * byte) & 255
    lanes = jnp.full(packets.shape, at, jnp.int32)

    def lane_value(x):
        return jnp.take_along_axis(x, lanes, axis=1, mode="promise_in_bounds", wrap_negative_indices=False)

    v = jax.lax.bitcast_convert_type(lane_value(v_bits), jnp.float32)
    return e4m3_values(codes), head_weight(v, lane_value(exponents))


def field_packed(batch: int, sequence_rows: int, group: int, heads: int) -> bool:
    """Whether a call's field packet is :func:`packed_field_packet`: DCP32's B16x4 verify and
    plain B32 (32 ranks, one index head a rank)."""
    return (mla_dcp.verify_shape(batch, sequence_rows) == (16, 4)
            or (batch, sequence_rows, group, heads) == (32, 1, 32, 1) and _config().attention_dp == 1)


def packed_field_packet(values, v, exponent, *, roll=pltpu.roll):
    """The fields' all-gather packet in int32 ``[B / 2 + 8, 128]``: row ``r`` of the
    first ``B / 2`` holds row ``r``'s :func:`field_packet` lanes below 64 in its lanes
    below 64 and row ``B / 2 + r``'s in its lanes from 64; the next row holds every
    row's ``v`` bits at lane ``row`` and its ``exponent`` at lane ``64 + row``."""
    batch = values.shape[0]
    bits = jax.lax.shift_right_logical(jax.lax.bitcast_convert_type(
        values.astype(jnp.bfloat16).astype(jnp.float32), jnp.int32), 16)
    lane = jax.lax.broadcasted_iota(jnp.int32, values.shape, 1)
    row = jax.lax.broadcasted_iota(jnp.int32, values.shape, 0)
    words = jnp.where(lane < 64, bits | jnp.left_shift(roll(bits, 64, 1), 16), 0)
    rows = words[:batch // 2] + roll(words[batch // 2:], 64, 1)
    last = jnp.sum(jnp.where(lane == row, jax.lax.bitcast_convert_type(v, jnp.int32),
                             jnp.where(lane == 64 + row, exponent, 0)), axis=0, keepdims=True)
    return jnp.concatenate((rows, last, jnp.zeros((7, 128), jnp.int32)), axis=0)


def byte_fields(batch: int, sequence_rows: int, group: int, heads: int) -> bool:
    """Whether a call's field packet is :func:`byte_field_packet`: attention DP2's verifies at
    ``KernelConfig.dsa_byte_fields_shapes`` (two index heads a rank, at most 128 group rows)."""
    return (heads == 2 and batch % 32 == 0 and batch <= 128 and sequence_rows > 1 and _config().attention_dp == 2
            and (compile_size(batch, sequence_rows), sequence_rows) in _config().dsa_byte_fields_shapes)


def byte_field_rows(batch: int, heads: int) -> int:
    """The rows of :func:`byte_field_packet`: a quarter of each head's rows, a word row a head, to whole tiles."""
    return -(-(heads * batch // 4 + heads) // 8) * 8


def byte_field_packet(heads):
    """The fields' all-gather packet of every row of each head in ``heads`` (``(values, v, exponent)`` each, as
    :func:`query_fields`), int32 ``[byte_field_rows, 128]``. With ``q = B / 4``, rows ``k q .. k q + q - 1`` hold head
    ``k``'s E4M3 value codes, row ``r``'s lane ``w`` in byte ``r // q`` of row ``k q + r % q`` lane ``w``; row
    ``len(heads) q + k`` lane ``r`` holds head ``k``'s row ``r`` ``v`` bits (high half, exact: ``v`` is BF16) and
    exponent (low half, two's complement: exact for :func:`query_fields`' biased exponents, which fit in int16); the
    rest zero."""
    batch = heads[0][0].shape[0]
    quarter = batch // 4
    lane = jax.lax.broadcasted_iota(jnp.int32, (batch, 128), 1)
    row = jax.lax.broadcasted_iota(jnp.int32, (batch, 128), 0)
    codes, words = [], []
    for values, v, exponent in heads:
        code = jax.lax.bitcast_convert_type(values.astype(jnp.float8_e4m3fn), jnp.uint8).astype(jnp.int32)
        codes.append(functools.reduce(jnp.bitwise_or, [
            jnp.left_shift(code[b * quarter:(b + 1) * quarter], 8 * b) for b in range(4)]))
        word = (jax.lax.bitcast_convert_type(v, jnp.int32) & jnp.int32(-65536)) | (exponent & 0xFFFF)
        words.append(jnp.sum(jnp.where(lane == row, word, 0), axis=0, keepdims=True))
    padding = byte_field_rows(batch, len(heads)) - len(heads) * (quarter + 1)
    return jnp.concatenate((*codes, *words, jnp.zeros((padding, 128), jnp.int32)), axis=0)


def read_byte_field(codes, words, byte, row):
    """``(values f32 [G, 128], w f32 [G, 128])`` of every member's row of one head from :func:`byte_field_packet`:
    ``codes`` its members' value row (byte ``byte`` is this row's), ``words`` their word row (lane ``row``)."""
    values = e4m3_values(jax.lax.shift_right_logical(codes, jnp.full(codes.shape, 8 * byte, jnp.int32)) & 255)
    word = jnp.take_along_axis(words, jnp.full(words.shape, row, jnp.int32), axis=1,
                               mode="promise_in_bounds", wrap_negative_indices=False)
    v = jax.lax.bitcast_convert_type(word & jnp.int32(-65536), jnp.float32)
    exponent = jax.lax.shift_right_arithmetic(jnp.left_shift(word, 16), 16)
    return values, head_weight(v, exponent)


def field_relay(batch: int, sequence_rows: int, group: int, heads: int) -> bool:
    """Whether a call relays the fields' all-gather through the chip's other rank: the
    verifies of four-row sequences and plain B32 (32 ranks, one index head a rank) at DCP32,
    and attention DP2's plain B128 (64 group rows) and B16x4, B24x4, B32x4, B48x4 and B64x4 verifies
    (32 to 128 group rows), 16 ranks, two index heads a rank."""
    return (mla_dcp.verify_shape(batch, sequence_rows) in ((2, 4), (4, 4), (8, 4), (16, 4))
            or (batch, sequence_rows, group, heads) == (32, 1, 32, 1) and _config().attention_dp == 1
            or (batch, sequence_rows, group, heads) in ((64, 1, 16, 2), (32, 4, 16, 2), (48, 4, 16, 2), (64, 4, 16, 2),
                                                        (96, 4, 16, 2), (128, 4, 16, 2))
            and _config().attention_dp == 2)


def field_persistent_scratch(batch: int, group: int, heads: int = 1, *, relay: bool = False,
                             packed: bool = False, bytes_: bool = False, byte_packets: bool = False) -> tuple:
    """The fields' all-gather buffers (``FIELD_NAMES``), which peers write: the
    inbox ``[group, heads * batch, 128]`` int32 (slot ``member`` each member's
    :func:`field_packet` rows, head ``k``'s at rows ``k * batch ..``; attention
    DP2 has two index heads a rank) and its received / sent DMA semaphores, a
    second pair with ``relay`` (:func:`field_relay`); with ``bytes_`` (:func:`byte_fields`) a member's slot is
    its :func:`byte_field_packet`. ``byte_packets``: slots of :func:`row_head_byte_packet` rows
    (:func:`row_head_bytes`)."""
    if heads not in (1, 2):
        raise ValueError(f"the index fields' all-gather carries one or two heads a rank, not {heads}")
    if batch % 8:
        raise ValueError(f"the index fields' all-gather takes whole 8-row tiles, not {batch} rows")
    rows = (batch // 2 + 8 if packed else byte_field_rows(batch, heads) if bytes_
            else heads * batch // 4 + 8 if byte_packets else heads * batch)
    return (pltpu.VMEM((group, rows, 128), jnp.int32),
            pltpu.SemaphoreType.DMA((4 if relay else 2,)))


def scratch_shapes(batch: int, local_tokens: int, page_tokens: int, debug: bool, sequence_rows: int = 1, *,
                   query_head: bool = True,
                   attention_heads: int = mla_dcp.HEADS_PER_RANK) -> dict[str, tuple[tuple[int, ...], Any]]:
    """The indexer's VMEM views by ``_dsa_layout`` name, ``(shape, dtype)``:
    with ``query_head`` (attention DP1; attention DP's index queries come with
    its query-up shards) ``query_head`` (this rank's ``wq_b`` head), ``ring`` (index pages),
    ``queries`` and ``weights`` (every member's head, per row), ``fields``
    (this rank's wire fields; read as int32 for uint8 packets; one unused
    tile at chunked batches, whose fields have their own all-gather), ``scores``,
    ``new_scores`` (each row's new token's score, lane-broadcast, on every
    rank), and with ``debug`` the q-down latent ``query_latent`` and this
    rank's ``attention_heads`` heads' absorbed queries ``absorbed`` and merged
    latent outputs ``merged``, heads-major (``DEBUG_VIEWS``)."""
    shapes: dict[str, tuple[tuple[int, ...], Any]] = {
        **({"query_head": ((QUERY_NORM_LANES, INDEX_DIM), jnp.bfloat16)} if query_head else {}),
        "ring": ((ring_slots(batch, local_tokens, sequence_rows), *dsa_cache.index_block_shape(page_tokens)),
                 jnp.uint8),
        "queries": ((batch, INDEX_HEADS, INDEX_DIM), jnp.bfloat16),
        "weights": ((batch, INDEX_HEADS, INDEX_DIM), jnp.float32),
        # Chunked batches send the fields on their own all-gather: one tile, unused.
        "fields": ((8 if mla_dcp.chunked(batch) else batch, FIELD_SLOTS, 128), jnp.float32),
        "scores": (score_shape(local_tokens, select_rows(batch, local_tokens, sequence_rows)), jnp.float32),
        "new_scores": ((-(-batch // 8) * 8, 128), jnp.float32),
    }
    if debug:
        shapes["query_latent"] = ((-(-batch // 16) * 16, QUERY_NORM_LANES), jnp.bfloat16)
        # Heads-major: a row's three heads would pad to a whole tile.
        shapes["absorbed"] = ((attention_heads, -(-batch // 8) * 8, mla_dcp.LANES), jnp.float32)
        shapes["merged"] = ((attention_heads, -(-batch // 8) * 8, mla_dcp.LATENT), jnp.float32)
    return shapes


def fetch_carry(batch: int, sequence_rows: int = 1) -> bool:
    """Whether the block-major scorer of calls of ``batch`` rows keeps its fetch cursor in loop carries:
    attention DP2 at ``KernelConfig.dsa_fetch_carry_shapes``."""
    config = _config()
    shape = (compile_size(batch, sequence_rows), sequence_rows)
    return config.attention_dp == 2 and shape in config.dsa_fetch_carry_shapes


def carried_cursor(batch: int, ring: int, sequence_rows: int = 1) -> int:
    """:func:`fetch_carry`'s entries after the cursor's ``4 + batch``: the fetch item, the row and page of the
    page in each of the ``ring`` slots, the next fetch's table entry and each scoring position's next row's first
    table entry (``IndexScorer._fetch_pages``)."""
    if not fetch_carry(batch, sequence_rows):
        return 0
    wide = WIDE_BLOCK_UNITS if sequence_rows == 1 else VERIFY_WIDE_BLOCK_UNITS
    ring = max(ring, *(units * (block_steps_ahead(units, batch) + 1) for units in (BLOCK_UNITS, wide)))
    return 1 + ring + 1 + batch + 1


def item_table_names(batch: int, local_tokens: int, sequence_rows: int = 1) -> tuple[str, ...]:
    """:func:`item_table`'s entries: each item's pool block, sequence's first row and page, then one word of two
    rows' bounds for each pair of a sequence's rows; none off ``KernelConfig.dsa_score_item_table_shapes``, outside
    the carried one-pass form (:func:`fetch_carry`, one :func:`select_rows` pass) or with its fetches ablated."""
    config = _config()
    if not ((compile_size(batch, sequence_rows), sequence_rows) in config.dsa_score_item_table_shapes
            and fetch_carry(batch, sequence_rows) and select_rows(batch, local_tokens, sequence_rows) == batch
            and "index_fetch" not in config.dcp_skip):
        return ()
    if sequence_rows % 2 or 8 % sequence_rows:
        raise ValueError(f"the item table packs two rows' bounds a word in tiles of whole sequences, not "
                         f"{sequence_rows}-row ones")
    return ("dsa item blocks", "dsa item rows", "dsa item pages",
            *(f"dsa item bounds {w}" for w in range(sequence_rows // 2)))


def item_table(batch: int, local_tokens: int, page_tokens: int, sequence_rows: int = 1) -> tuple:
    """The carried one-pass scorer's persistent SMEM item table (:func:`item_table_names`), one int32 entry an item
    in the fetch order: room for every sequence's local pages, the step past the last item (whose reads stay in
    bounds) and a ring of fetches past it (read, never issued). Positions and the block table are the step's, so
    the step's first MLA layer builds it for all (``IndexScorer._build_items``)."""
    names = item_table_names(batch, local_tokens, sequence_rows)
    if not names:
        return ()
    units = block_units(batch, sequence_rows, one_pass=True)
    items = batch // sequence_rows * (local_tokens // page_tokens)
    return tuple(pltpu.SMEM((items + ring_slots(batch, local_tokens, sequence_rows) + units,), jnp.int32)
                 for _ in names)


def list_block_table(batch: int, pages: int, sequence_rows: int = 1) -> tuple:
    """The gathered fold's persistent VMEM block tile (``dsa_gather.fill_block_tile``), int32 ``[batch, 128]``: each
    group row's pool blocks by table entry, which the step's first MLA layer fills from the block table (``pages``
    entries a row) for every layer's lists (``IndexScorer._list_blocks``); none off
    ``KernelConfig.dsa_gather_block_tile_shapes``, outside resolved lists by pages, with global tables or with more
    table entries than lanes."""
    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_gather

    if not ((compile_size(batch, sequence_rows), sequence_rows) in _config().dsa_gather_block_tile_shapes
            and dsa_gather.resolved(batch, sequence_rows) and dsa_gather.page_lists(batch, sequence_rows)
            and not mla_dcp.GLOBAL_PAGES and pages <= 128):
        return ()
    return (pltpu.VMEM((batch, 128), jnp.int32),)


def scoped_scratch(batch: int, debug: bool, ring: int = RING_SLOTS, sequence_rows: int = 1) -> tuple:
    """The indexer's scoped SMEM and DMA semaphores (``SCOPED_NAMES``): each
    row's pages, first item and next row with pages (``batch + 1`` entries),
    the fetch cursor, the block-major walk and each row's local length (and :func:`carried_cursor`'s entries), and
    the semaphores of the ``ring`` slots (:func:`ring_slots`), the query head and with ``debug`` one per check
    output."""
    return (
        pltpu.SMEM((batch + 1,), jnp.int32),
        pltpu.SMEM((batch + 1,), jnp.int32),
        pltpu.SMEM((batch + 1,), jnp.int32),
        pltpu.SMEM((4 + batch + carried_cursor(batch, ring, sequence_rows),), jnp.int32),
        pltpu.SemaphoreType.DMA((ring + 1 + (len(DEBUG_OUTPUTS) if debug else 0),)),
    )


def debug_shapes(batch: int, hidden: int, local_tokens: int, layers: int, key_heads: int,
                 attention_heads: int = mla_dcp.HEADS_PER_RANK) -> tuple:
    """The stack's check outputs (``index_debug``), in ``DEBUG_OUTPUTS``
    order, each with one entry per MLA layer: the scores before the select
    turns them into keys, the select's mask words, each row's new-token
    flag (:meth:`IndexScorer.row_selected_new`, row ``b`` lane-broadcast),
    this rank's ``attention_heads`` heads' absorbed queries (score scale folded in) and
    merged latent outputs (``mla_dcp.DcpAttention.attend``'s), head ``h`` of
    row ``b`` at ``[h, b]``, and the MLA layer's new-row handoff (``[b,
    key_heads, 256]``, the first three slots lanes 0:768 of row ``b``'s new
    latent as the attention merges it)."""
    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_select

    mask = dsa_select.scratch_shapes(batch, local_tokens, dsa_select.SELECT_FORMS[batch])["mask"][0]
    return (
        jax.ShapeDtypeStruct((layers, batch, hidden), jnp.bfloat16),
        jax.ShapeDtypeStruct((layers, -(-batch // 16) * 16, QUERY_NORM_LANES), jnp.bfloat16),
        jax.ShapeDtypeStruct((layers, batch, INDEX_HEADS, INDEX_DIM), jnp.bfloat16),
        jax.ShapeDtypeStruct((layers, batch, INDEX_HEADS, INDEX_DIM), jnp.float32),
        jax.ShapeDtypeStruct((layers, *score_shape(local_tokens, batch)), jnp.float32),
        jax.ShapeDtypeStruct((layers, *mask), jnp.int32),
        jax.ShapeDtypeStruct((layers, -(-batch // 8) * 8, 128), jnp.int32),
        jax.ShapeDtypeStruct((layers, attention_heads, -(-batch // 8) * 8, mla_dcp.LANES), jnp.float32),
        jax.ShapeDtypeStruct((layers, attention_heads, -(-batch // 8) * 8, mla_dcp.LATENT), jnp.float32),
        jax.ShapeDtypeStruct((layers, batch, key_heads, 256), jnp.bfloat16),
    )


def _head_sum(queries, weights, keys):
    """``sum_h w_h ReLU(q_h . k)`` for 128 keys: ``[8, 128]`` FP32, every
    sublane the row's total (the four 8-head tiles summed pairwise, then the
    sublanes by rolls of 4, 2 and 1: each stage adds sublanes ``s`` and ``s ^
    shift``, so every sublane holds the same bits and a score does not depend
    on its virtual row)."""
    logits = jax.lax.dot_general(queries, keys, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
    terms = [jnp.maximum(logits[8 * t:8 * t + 8], 0.0) * weights[8 * t:8 * t + 8] for t in range(INDEX_HEADS // 8)]
    total = (terms[0] + terms[1]) + (terms[2] + terms[3])
    for shift in (4, 2, 1):
        total = total + pltpu.roll(total, shift, 0)
    return total


def _head_sums(queries, weights, keys):
    """:func:`_head_sum` of several rows over the same 128 keys: one dot of the
    rows' stacked queries ``[32 rows, 128]``, then each row's head sum, the
    same arithmetic per element as one row's dot."""
    logits = jax.lax.dot_general(jnp.concatenate(queries, axis=0), keys, (((1,), (1,)), ((), ())),
                                 preferred_element_type=jnp.float32)
    out = []
    for r, weight in enumerate(weights):
        own = logits[INDEX_HEADS * r:INDEX_HEADS * (r + 1)]
        terms = [jnp.maximum(own[8 * t:8 * t + 8], 0.0) * weight[8 * t:8 * t + 8] for t in range(INDEX_HEADS // 8)]
        total = (terms[0] + terms[1]) + (terms[2] + terms[3])
        for shift in (4, 2, 1):
            total = total + pltpu.roll(total, shift, 0)
        out.append(total)
    return out


def _head_partials(logits, weights):
    """Each row's sum of its four 8-head tiles of ``w_h ReLU(q_h . k)``
    (``[32 rows, 128]`` ``logits``), as :func:`_head_sum` forms it before its
    sublane rolls."""
    out = []
    for r, weight in enumerate(weights):
        own = logits[INDEX_HEADS * r:INDEX_HEADS * (r + 1)]
        terms = [jnp.maximum(own[8 * t:8 * t + 8], 0.0) * weight[8 * t:8 * t + 8] for t in range(INDEX_HEADS // 8)]
        out.append((terms[0] + terms[1]) + (terms[2] + terms[3]))
    return out


def _butterfly(partials):
    """``[8, 128]``: on sublane ``r`` the sum over the 8 sublanes of
    ``partials[r]`` (8 ``[8, 128]`` values, repeats the same object), in
    :func:`_head_sum`'s order (rolls of 4, 2 and 1, the same bits on every
    sublane): each distinct partial reduced once, then one select per further
    distinct partial."""
    sublane = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    totals: dict[int, Any] = {}
    for x in partials:
        if id(x) not in totals:
            total = x
            for shift in (4, 2, 1):
                total = total + pltpu.roll(total, shift, 0)
            totals[id(x)] = total
    out = totals[id(partials[-1])]
    for key, total in totals.items():
        if key != id(partials[-1]):
            picks = functools.reduce(jnp.logical_or, [sublane == r for r, x in enumerate(partials) if id(x) == key])
            out = jnp.where(picks, total, out)
    return out


def _pair_rows(partials):
    """A four-row sequence's :func:`_head_partials` ``p0 .. p3`` two to a
    vreg: :func:`_butterfly`'s first stage (sublanes ``s`` and ``s ^ 4``
    summed) of ``p0`` / ``p2`` on sublanes 0-3 and of ``p1`` / ``p3`` on 4-7,
    so the later stages (:func:`_paired_sums`) reduce two rows at once."""
    low = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0) < 4
    return tuple(jnp.where(low, a, b) + pltpu.roll(jnp.where(low, b, a), 4, 0)
                 for a, b in ((partials[0], partials[1]), (partials[2], partials[3])))


def _paired_sums(pairs):
    """``[8, 128]``: on sublane ``s`` the total of row ``s % 4`` from
    :func:`_pair_rows`' ``pairs``, the bits :func:`_butterfly` gives
    ``partials[s % 4]``: each total is ``(t[a] + t[a ^ 2]) + (t[a ^ 1] + t[a ^
    3])`` of the first stage's ``t``, the rolls-of-2-and-1 sums, in the same
    order. The second stage leaves each row's two halves on sublanes 2-3 (or
    6-7) of its pair, the halves are merged into one vreg and the third stage
    leaves rows 3, 0, 2, 1 on sublanes 1, 3, 5, 7; one sublane gather spreads
    them."""
    sublane = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    first, second = (x + pltpu.roll(x, 2, 0) for x in pairs)
    merged = jnp.where(sublane % 4 >= 2, first, pltpu.roll(second, 2, 0))
    totals = merged + pltpu.roll(merged, 1, 0)
    quarter = sublane % 4
    source = jnp.where(quarter == 0, 3, jnp.where(quarter == 1, 7, jnp.where(quarter == 2, 5, 1)))
    return jnp.take_along_axis(totals, source, axis=0, mode="promise_in_bounds", wrap_negative_indices=False)


def _on_sublanes(values, sublanes):
    """``[8, 128]`` with ``values[j]`` (a tile or a scalar) on sublane
    ``sublanes[j]`` (traced, distinct); the other sublanes are ``values[-1]``'s."""
    sub = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    out = jnp.broadcast_to(values[-1], (8, 128))
    for value, at in zip(values[:-1], sublanes[:-1], strict=True):
        out = jnp.where(sub == at, value, out)
    return out


def _bounds_on_sublanes(words, rows: int):
    """``[8, 128]`` int32 with row ``s % rows``'s bound on sublane ``s``, from words of two rows' 16-bit bounds
    (``IndexScorer._build_items``)."""
    row = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0) % rows
    word = functools.reduce(lambda out, w: jnp.where(row // 2 == w, words[w], out), range(len(words) - 1),
                            jnp.broadcast_to(words[-1], (8, 128)))
    return jax.lax.shift_right_logical(word, 16 * (row % 2)) & 0xFFFF


def _scale(exponents):
    """``2^(e - 127)`` FP32 of UE8M0 exponent bytes (int32)."""
    return pltpu.bitcast(exponents << 23, jnp.float32)


@dataclasses.dataclass(frozen=True)
class IndexScratch:
    """One MLA layer's indexer buffers (see :func:`scratch_shapes`): ``cache``
    the index-key cache in HBM ``[blocks, 24, tokens + 32, 128]`` uint8, read
    only; the VMEM views; the scoped SMEM and semaphores
    (:func:`scoped_scratch`); ``debug`` with ``index_debug`` the check outputs
    by ``DEBUG_OUTPUTS`` name (HBM) and the views by ``DEBUG_VIEWS`` name;
    ``new_scores`` the view of the new tokens' scores; ``select`` the
    select's buffers (``dsa_select.SelectScratch``); at chunked batches
    ``field_inbox`` and ``field_semaphores`` (:func:`field_persistent_scratch`);
    ``tokens`` the local tokens a row the views were sized for (the table's, or
    :func:`capped_tokens`); ``seeds`` under attention DP the select's seeds in and out, VMEM
    int32 ``[24, 128]`` by MLA layer (``dsa_select.SelectForm.seeded``)."""

    cache: Any
    query_head: Any
    ring: Any
    queries: Any
    weights: Any
    fields: Any
    scores: Any
    counts: Any
    starts: Any
    following: Any
    cursor: Any
    semaphores: Any
    debug: tuple[dict[str, Any], dict[str, Any]] | None = None
    new_scores: Any = None
    select: Any = None
    field_inbox: Any = None
    field_semaphores: Any = None
    gather: Any = None  # dsa_gather.GatherScratch: the gathered fold's lists
    tokens: int = 0
    seeds: tuple | None = None
    items: tuple | None = None  # item_table's SMEM, persistent over the step's MLA layers
    list_blocks: Any = None  # list_block_table's VMEM, persistent over the step's MLA layers


class IndexScorer:
    """One MLA layer's indexer on this rank, for ``batch`` rows at
    ``position_ref`` (SMEM).

    ``active`` (traced, :func:`scores_needed`) gates every method. The page
    table is the DCP cache's (``table_ref`` flat, ``pages`` entries a row,
    ``global_pages`` its convention); this rank holds global pages ``g`` with
    ``g % group == owner``. ``slots`` and ``uint8_packets`` describe the query
    packets (``mla_dcp.packet_layout``, ``persistent_scratch``); at chunked
    batches (``mla_dcp.chunked``) the fields go on their own all-gather
    instead (``packet_fields`` False), among the group's mesh ranks ``base +
    m``, this rank ``base + member``. ``heads``: the rank's index heads (two
    under attention DP2, its held shards'); ``table_row(r)``: the table row of
    row ``r`` (attention DP: the group's rows of the batch-wide table, as
    ``mla_dcp.DcpCache.table_row``; default ``r``). ``new_value_ref`` is the layer's
    handoff, whose rows 0 and 1 hold the new token's encoded key. ``counts``:
    each row's local pages below its position, ``DcpAttention.counts``
    (required by :meth:`prime`). ``skip``: the ``KernelConfig.dcp_skip``
    names, of which the scorer takes its ``INDEX_SKIPS`` (timing only,
    resolved at trace time); ``scope(name)``: the context its
    ``index_fields`` and ``index_score`` work runs in
    (``decode_megakernel._phase``; default none). ``selection``: the layer's
    ``dsa_select.TopkSelect`` (set by the MLA layer), which
    :meth:`score_and_select` runs.

    ``sequence_rows`` > 1 (speculative verify): consecutive groups of that
    many rows are one sequence's tokens at consecutive positions, each row
    with its own query and top-k. A row's candidates are the cache below its
    sequence's first position, its earlier rows' tokens and its own; the
    earlier rows' tokens are not in the cache until the op commits them, so
    the row scores them from their keys in ``new_value_ref`` and stores them
    on their pages' owners (:meth:`_score_earlier`).

    ``group_new_tokens`` (default ``KernelConfig.dsa_group_new_tokens``): a
    call of a multiple of 8 rows whose sequences divide 8 scores the new
    tokens per aligned group of 8 rows (:meth:`_score_new_tokens`), the same
    bits as each row's own dots."""

    def __init__(self, scratch: IndexScratch, *, position_ref, batch: int, active, table_ref, pages: int,
                 layer, page_tokens: int, group: int, global_pages: bool, owner, slots: int, uint8_packets: bool,
                 new_value_ref, counts: Any = None, member: Any = None, base: Any = None,
                 skip: tuple[str, ...] = (), scope: Any = None, sequence_rows: int = 1, order: Any = None,
                 group_new_tokens: bool | None = None, heads: int = 1, table_row: Any = None):
        if heads not in (1, 2):
            raise ValueError(f"a rank holds one or two index heads (attention DP1 or DP2), not {heads}")
        self.heads, self.table_row = heads, table_row
        if sequence_rows < 1 or batch % sequence_rows:
            raise ValueError(f"{sequence_rows}-row sequences must divide the {batch} rows")
        self.sequence_rows = sequence_rows
        self.group_new_tokens = _config().dsa_group_new_tokens if group_new_tokens is None else group_new_tokens
        self.s, self.position_ref, self.batch, self.active = scratch, position_ref, batch, active
        self.table_ref, self.pages, self.layer, self.counts = table_ref, pages, layer, counts
        self.page_tokens, self.group, self.global_pages, self.owner = page_tokens, group, global_pages, owner
        self.slots, self.uint8_packets, self.new_value_ref = slots, uint8_packets, new_value_ref
        self.member, self.base = member, base
        # dsa_select.sort_rows's order (SMEM [3, batch]): rows on virtual rows by slot; None: by row.
        self.order = order
        self.packet_fields = fields_on_packets(batch, sequence_rows)
        self.byte_fields = not self.packet_fields and byte_fields(batch, sequence_rows, group, heads)
        self.row_head_bytes = row_head_bytes(batch, sequence_rows, group, heads)
        if self.byte_fields and self.row_head_bytes:
            raise ValueError("a field packet is byte_field_packet or row_head_byte_packet, not both")
        inbox_rows = (byte_field_rows(batch, heads) if self.byte_fields
                      else batch * heads // 4 + 8 if self.row_head_bytes else batch * heads)
        if (scratch.field_inbox is not None and not field_packed(batch, sequence_rows, group, heads)
                and scratch.field_inbox.shape[:2] != (group, inbox_rows)):
            raise ValueError(f"the field inbox {scratch.field_inbox.shape[:2]} is not {group} members' "
                             f"{inbox_rows} rows")
        self.selection: Any = None  # one TopkSelect per pass of select_rows rows (a list when there are several)
        self.after_select: Any = None  # runs once the last pass's select is done, whether or not the step scores
        self.before_select: Any = None  # runs once before the first pass's select, whether or not the step scores
        # Set by the attention before score_and_select when it builds the gather lists itself (compact_lists).
        self.defer_lists = False
        # The scores view holds one pass's rows (select_rows): all of them, a half or a quarter.
        self.select_rows = batch if scratch.scores is None else min(batch, scratch.scores.shape[1])
        self.parts = virtual_rows(batch)[1]
        self.part_tokens = None if scratch.scores is None else scratch.scores.shape[0] * 128
        self.skip = frozenset(name for name in skip if name.startswith("index_"))
        if self.skip - set(INDEX_SKIPS):
            raise ValueError(f"unknown scorer ablations {sorted(self.skip - set(INDEX_SKIPS))}")
        if "index_store" in self.skip and "index_dots" not in self.skip:
            raise ValueError("index_store needs index_dots: unstored dots are dead code")
        if "index_fetch" in self.skip and "index_dma" not in self.skip:
            raise ValueError("index_fetch needs index_dma: a wait needs its start")
        self.scope = scope or (lambda name: contextlib.nullcontext())
        # prime and score run when the step scores (index_off: compiled, never run)
        self.runs = active & (position_ref[0] < 0) if "index_off" in self.skip else active
        # Block-major (block_units): (sequence, page) items a step and steps in flight; the ring must hold them
        # (ring_slots).
        self.units = (block_units(self.select_rows, sequence_rows, one_pass=self.select_rows == batch)
                      if self.parts <= 2 else 0)
        if self.units and self.parts == 2 and (order is not None or self.part_tokens % page_tokens):
            raise ValueError(f"four-row block-major scoring takes rows in order and parts of whole pages, not "
                             f"{self.part_tokens} tokens of {page_tokens}-token pages")
        # The rows a new tokens' dot groups (_score_new_tokens).
        self.new_group = 4 if self.units and self.parts == 2 else 8
        self.ring_count = RING_SLOTS if scratch.ring is None else scratch.ring.shape[0]
        if self.units:
            self.ahead = block_steps_ahead(self.units, batch)
            if self.ring_count != self.units * (self.ahead + 1):
                raise ValueError(f"block-major scoring needs a ring of {self.units * (self.ahead + 1)} slots, "
                                 f"not {self.ring_count} (scratch_shapes with sequence_rows={sequence_rows})")
        # fetch_carry (block-major, pages fetched): the cursor's entries after 4 + batch.
        self.carry = (bool(self.units) and fetch_carry(batch, sequence_rows) and "index_fetch" not in self.skip
                      and self._groups_new_tokens(self.select_rows))  # block-major calls only
        if self.carry:
            if batch > 0xFF:
                raise ValueError(f"the carried fetch packs scoring positions in 8 bits, not {batch} rows")
            self.item_at, self.meta_at = 4 + batch, 5 + batch
            self.entry_at = self.meta_at + self.ring_count
            if scratch.cursor.shape[0] < self.entry_at + 2 + batch:
                raise ValueError(f"the carried fetch needs {self.entry_at + 2 + batch} cursor entries, not "
                                 f"{scratch.cursor.shape[0]} (scoped_scratch with the ring's slots)")
        # KernelConfig.dsa_fields_in_score_shapes: receive_fields only waits; _score_items decodes the fields.
        self.fields_in_score = (self.carry and self.select_rows == batch and not self.packet_fields
                                and not field_packed(batch, sequence_rows, group, heads)
                                and "index_off" not in self.skip
                                and (compile_size(batch, sequence_rows), sequence_rows)
                                in _config().dsa_fields_in_score_shapes)
        # KernelConfig.dsa_score_item_table_shapes: fetches and items read item_table (_build_items).
        self.items = scratch.items
        if self.items is not None and not (self.carry and self.select_rows == batch and self.parts == 1
                                           and order is None):
            raise ValueError("the item table takes the carried one-pass scorer of rows in order")
        # KernelConfig.dsa_gather_block_tile_shapes: the lists read each row's blocks from list_block_table.
        self.list_blocks = scratch.list_blocks
        if self.list_blocks is not None and (global_pages or scratch.gather is None or order is not None
                                             or pages > self.list_blocks.shape[1]
                                             or self.list_blocks.shape[0] != batch):
            raise ValueError(f"the block tile takes the gathered fold's lists of {batch} rows in order over local "
                             f"tables of at most {self.list_blocks.shape[1]} entries, not {pages}")
        # KernelConfig.dsa_new_token_tile_shapes: _score_new_tokens stores a token's scores for its sequence's rows
        # in one tile store (a group's rows are one aligned tile of virtual rows, in order).
        self.new_token_tiles = (self.order is None and self.parts == 1 and self.select_rows == batch
                                and self.new_group == 8 and 8 % sequence_rows == 0
                                and (compile_size(batch, sequence_rows), sequence_rows)
                                in _config().dsa_new_token_tile_shapes)

    def _debug_copy(self, outputs, name, source):
        return pltpu.make_async_copy(source, outputs[name].at[self.layer],
                                     self.s.semaphores.at[self.ring_count + 1 + DEBUG_OUTPUTS.index(name)])

    def write_debug(self, hidden_ref, new_key_ref):
        """With ``index_debug``: copy the layer's input ``hidden_ref``, q-down
        latent, queries, weights, the select's mask words, each row's
        new-token flag, the attention's absorbed queries and merged outputs
        (their views, stored by the MLA layer) and the new latent rows
        ``new_key_ref`` to the check outputs (the
        scores go before the select, :meth:`score_and_select`). The flags go
        out through the select's ``bounds`` view, which it no longer reads
        once it has run."""
        if self.s.debug is None:
            return
        outputs, views = self.s.debug
        select = self.selection.s
        sources = {"x": hidden_ref, "q_c": views["query_latent"], "queries": self.s.queries,
                   "weights": self.s.weights, "mask": select.mask, "new_selected": select.bounds,
                   "absorbed": views["absorbed"], "merged": views["merged"], "new_latent": new_key_ref}

        @pl.when(self.active)
        def _():
            sub = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)

            @pl.loop(0, self.batch)
            def flag(row):
                tile = pl.ds(pl.multiple_of(row // 8 * 8, 8), 8)
                chosen = self.row_selected_new(row).astype(jnp.int32)
                select.bounds[tile, :] = jnp.where(sub == row % 8, chosen, select.bounds[tile, :])

            copies = [self._debug_copy(outputs, name, source) for name, source in sources.items()]
            for copy in copies:
                copy.start()
            for copy in copies:
                copy.wait()

    def set_fields(self, values, v, exponent):
        """Store this rank's wire fields of every row (:func:`query_fields`;
        with ``heads`` > 1 a sequence of each per head) for
        :meth:`send_packet`, head ``k``'s in head slots ``3 k .. 3 k + 2``
        and the slots past them (B2's pad slot) zero; at chunked batches its
        :func:`field_packet` into slot ``member`` of its own field inbox for
        :meth:`send_fields` (:func:`field_persistent_scratch`'s layout)."""
        heads = list(zip(values, v, exponent)) if self.heads > 1 else [(values, v, exponent)]
        if len(heads) != self.heads:
            raise ValueError(f"{len(heads)} heads' fields for a rank of {self.heads} index heads")
        if not self.packet_fields:
            if field_packed(self.batch, self.sequence_rows, self.group, self.heads):
                self.s.field_inbox[self.member] = packed_field_packet(*heads[0])
                return
            if self.byte_fields:
                self.s.field_inbox[self.member] = byte_field_packet(heads)
                return
            if self.row_head_bytes:
                self.s.field_inbox[self.member] = row_head_byte_packet(*(list(part) for part in zip(*heads)))
                return
            packets = [field_packet(*head) for head in heads]
            self.s.field_inbox[self.member] = packets[0] if self.heads == 1 else jnp.concatenate(packets, axis=0)
            return
        encode = fp8_fields if self.uint8_packets else bf16_fields
        tiles = [tile for head in heads for tile in encode(*head)]
        for slot in range(self.slots):
            self.s.fields[:, slot, :] = tiles[slot] if slot < len(tiles) else jnp.zeros_like(tiles[0])

    def send_fields(self):
        """Chunked batches: start this rank's field packet (slot ``member``
        of its inbox, :meth:`set_fields`) into slot ``member`` of each peer's
        inbox (when active; a rolled loop over the ``group - 1`` peers)."""
        inbox, semaphores = self.s.field_inbox, self.s.field_semaphores

        @pl.when(self.active)
        def _():
            if field_relay(self.batch, self.sequence_rows, self.group, self.heads):
                for peer in range(self.group):
                    @pl.when((peer != self.member) & ((((peer ^ self.member) & 1) == 0) | (peer == self.member ^ 1)))
                    def send(peer=peer):
                        pltpu.make_async_remote_copy(
                            inbox.at[self.member], inbox.at[self.member], semaphores.at[1], semaphores.at[0],
                            device_id=(self.base + peer,), device_id_type=pl.DeviceIdType.MESH,
                        ).start()
                return

            @pl.loop(1, self.group)
            def send(offset):
                peer = (self.member + offset) % self.group
                pltpu.make_async_remote_copy(
                    inbox.at[self.member], inbox.at[self.member], semaphores.at[1], semaphores.at[0],
                    device_id=(self.base + peer,), device_id_type=pl.DeviceIdType.MESH,
                ).start()

    def receive_fields(self):
        """Chunked batches: wait for every peer's field packet and for this
        rank's to have left, then read every member's fields of each row (a
        loop of ``FIELD_READ_UNROLL`` rows a trip) into the scorer's queries and weights (when
        active; with :attr:`fields_in_score` :meth:`_score_items` reads them). A peer sends a
        layer's packet only after this rank's previous layer combined with it, so slots and
        semaphore counts never mix."""
        inbox, semaphores = self.s.field_inbox, self.s.field_semaphores
        members = self.group

        with self.scope("index_fields"):
            @pl.when(self.active)
            def _():
                if field_relay(self.batch, self.sequence_rows, self.group, self.heads):
                    direct = inbox.at[pl.ds(0, members // 2)]
                    pltpu.make_async_copy(direct, direct, semaphores.at[0]).wait()
                    pltpu.make_async_copy(direct, direct, semaphores.at[1]).wait()
                    for peer in range(members):
                        @pl.when((peer != self.member) & (((peer ^ self.member) & 1) == 0))
                        def relay(peer=peer):
                            pltpu.make_async_remote_copy(
                                inbox.at[peer], inbox.at[peer], semaphores.at[3], semaphores.at[2],
                                device_id=(self.base + (self.member ^ 1),), device_id_type=pl.DeviceIdType.MESH,
                            ).start()
                    forwarded = inbox.at[pl.ds(0, members // 2 - 1)]
                    pltpu.make_async_copy(forwarded, forwarded, semaphores.at[2]).wait()
                    pltpu.make_async_copy(forwarded, forwarded, semaphores.at[3]).wait()
                else:
                    peers = inbox.at[pl.ds(0, members - 1)]
                    pltpu.make_async_copy(peers, peers, semaphores.at[0]).wait()
                    pltpu.make_async_copy(peers, peers, semaphores.at[1]).wait()

                if field_packed(self.batch, self.sequence_rows, self.group, self.heads):
                    half = self.batch // 2

                    def read_rows(upper):
                        @pl.loop(0, half)
                        def packed_row(r):
                            packet = inbox[:, pl.ds(r, 1), :].reshape(members, 128)
                            if upper:
                                packet = pltpu.roll(packet, 64, 1)
                            at = r + half if upper else r
                            lane = jax.lax.broadcasted_iota(jnp.int32, packet.shape, 1)
                            low = jax.lax.bitcast_convert_type(jnp.left_shift(packet, 16), jnp.float32)
                            high = jax.lax.bitcast_convert_type(packet & jnp.int32(-65536), jnp.float32)
                            values = jnp.where(lane < 64, low, pltpu.roll(high, 64, 1))
                            last = inbox[:, pl.ds(half, 1), :].reshape(members, 128)
                            v = jax.lax.bitcast_convert_type(
                                jnp.sum(jnp.where(lane == at, last, 0), axis=1, keepdims=True), jnp.float32)
                            exponent = jnp.sum(jnp.where(lane == 64 + at, last, 0), axis=1, keepdims=True)
                            self.s.queries[at] = values.astype(jnp.bfloat16)
                            self.s.weights[at] = jnp.broadcast_to(head_weight(v, exponent), values.shape)

                    read_rows(False)
                    read_rows(True)
                    return

                if not self.fields_in_score:
                    @pl.loop(0, self.batch, unroll=FIELD_READ_UNROLL)
                    def row(r):
                        self._store_fields(r, self._read_fields(r))

    def _read_fields(self, row):
        """Row ``row``'s every member's fields from the field inbox (:meth:`receive_fields`), ``(values, weight)``
        ``[heads members, 128]``: each head's member packets by one strided load."""
        inbox = self.s.field_inbox
        members, stride = inbox.shape[0], inbox.shape[1]
        flat = inbox.reshape(members * stride, 128)
        if self.byte_fields:
            quarter = self.batch // 4
            part, byte = jax.lax.rem(row, quarter), jax.lax.div(row, quarter)
            heads = [read_byte_field(flat[pl.ds(k * quarter + part, members, stride=stride), :],
                                     flat[pl.ds(self.heads * quarter + k, members, stride=stride), :], byte, row)
                     for k in range(self.heads)]
            return (jnp.concatenate([head[0] for head in heads], axis=0),
                    jnp.concatenate([head[1] for head in heads], axis=0))

        def rows_at(start):  # every member's packet row ``start``
            return flat[pl.ds(start, members, stride=stride), :]

        # head k of member m is query k members + m (TP32 rank order)
        if self.row_head_bytes:  # row_head_byte_packet: row-head q's codes in byte q // Q of word row q % Q
            quarter = self.heads * self.batch // 4  # divides the batch: every head's codes share the row's word row
            packets, v_bits, exponents = rows_at(row % quarter), rows_at(quarter), rows_at(quarter + 1)
            heads = [read_row_head_byte_packets(packets, v_bits, exponents,
                                                k * self.batch // quarter + row // quarter, k * self.batch + row)
                     for k in range(self.heads)]
        else:
            heads = [read_field_packet(rows_at(k * self.batch + row)) for k in range(self.heads)]
        if self.heads == 1:
            return heads[0]
        return (jnp.concatenate([head[0] for head in heads], axis=0),
                jnp.concatenate([head[1] for head in heads], axis=0))

    def _store_fields(self, row, fields):
        """Store :meth:`_read_fields`' ``fields`` as row ``row``'s queries and weights."""
        values, weight = fields
        self.s.queries[row] = values.astype(jnp.bfloat16)
        self.s.weights[row] = weight

    def send_packet(self, dest, own, first, rows):
        """Store this rank's query packet ``own`` (``[slots rows, 640]`` FP32,
        batch rows ``first ..``; ``first`` may be traced) into ``dest`` as its
        wire encodes it, with the rows' index fields when active, else exactly
        as Kimi-K3 stores it (always at chunked batches, whose fields go on
        their own all-gather). Fields merge in 32-bit lanes before the cast."""
        uint8 = dest.dtype == jnp.uint8
        if not self.packet_fields:
            dest[...] = mla_dcp._pack_fp8_query(own) if uint8 else own.astype(jnp.bfloat16)
            return

        @pl.when(self.active)
        def with_fields():
            fields = self.s.fields[pl.ds(first, rows), pl.ds(0, self.slots), :].reshape(self.slots * rows, 128)
            fields = jnp.concatenate((jnp.zeros((self.slots * rows, 512), fields.dtype), fields), axis=1)
            if uint8:
                dest[...] = mla_dcp._pack_fp8_query(own, fields)
            else:
                lane = jax.lax.broadcasted_iota(jnp.int32, own.shape, 1)
                dest[...] = jnp.where(lane >= 512 + BF16_FIELD_LANE, fields, own).astype(jnp.bfloat16)

        @pl.when(jnp.logical_not(self.active))
        def plain():
            dest[...] = mla_dcp._pack_fp8_query(own) if uint8 else own.astype(jnp.bfloat16)

    def clean(self, query):
        """``query`` ``[heads, 640]`` FP32 from BF16 packets with the field
        lanes 576:640 zeroed when active (otherwise, and at chunked batches,
        unchanged)."""
        if not self.packet_fields:
            return query
        lane = jax.lax.broadcasted_iota(jnp.int32, query.shape, 1)
        first = jnp.where(self.active, 512 + BF16_FIELD_LANE, query.shape[1])
        return jnp.where(lane >= first, 0.0, query)

    def take_fields(self, gathered, first, rows, packet_row=None):
        """Every member's fields of batch rows ``first ..`` (``first`` may be
        traced) from a landed gather ``gathered`` ``[G, packet rows, 640]``
        into the scorer's queries and weights (when active); row ``first + j``'s
        head slots start at packet row ``slots (packet_row + j)``
        (``packet_row``, static, default ``first``)."""
        packet_row = first if packet_row is None else packet_row
        read = read_fp8_fields if self.uint8_packets else read_bf16_fields
        kind = jnp.int32 if self.uint8_packets else jnp.float32
        members = gathered.shape[0]

        with self.scope("index_fields"):
            @pl.when(self.active)
            def _():
                for j in range(rows):
                    heads = []
                    for k in range(self.heads):  # head k of member m is query k members + m
                        tiles = [gathered[:, pl.ds(self.slots * (packet_row + j) + 3 * k + h, 1), pl.ds(512, 128)]
                                 .astype(kind).reshape(members, 128) for h in range(3)]
                        heads.append(read(*tiles))
                    values = jnp.concatenate([head[0] for head in heads], axis=0)
                    weight = jnp.concatenate([head[1] for head in heads], axis=0)
                    self.s.queries[first + j] = values.astype(jnp.bfloat16)
                    self.s.weights[first + j] = jnp.broadcast_to(weight, values.shape)

    def prime(self):
        """Store each row's page count (``counts``) and start the first
        ``RING_DEPTH`` page DMAs (when active; call as early as the positions
        allow). Items are numbered in the order :meth:`score` takes the rows
        (:meth:`_row_at`), which the fetches follow: each ring slot's waits
        then meet its DMAs in order."""
        @pl.when(self.runs)
        def _():
            s, total = self.s, jnp.int32(0)
            for b in range(self.batch):
                s.counts[b] = self.counts[b]
            counts = [s.counts[self._row_at(i)] if self.order is not None else self.counts[i]
                      for i in range(self.batch)]
            for i in range(self.batch):
                s.starts[self._row_at(i)] = total
                total = total + counts[i]
            s.counts[self.batch], s.starts[self.batch], s.following[self.batch] = 0, total, self.batch
            if self.list_blocks is not None:  # the step's first MLA layer fills the tile every layer's lists read
                from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_gather

                pl.when(self.layer == 0)(lambda: dsa_gather.fill_block_tile(self._list_blocks(), self.batch,
                                                                            self.pages))
            if self.items is not None:  # the step's first MLA layer builds the table the walk's fetches read
                pl.when(self.layer == 0)(lambda: self._build_items(total))
                first = jnp.minimum(total, self.ahead * self.units)
                self._fetch_items(0, first)
                s.cursor[self.item_at] = first
                return
            following, count, entry = jnp.int32(self.batch), jnp.int32(0), jnp.int32(0)
            if self.carry:  # past the last row: table entry 0, in bounds
                s.cursor[self.entry_at + 1 + self.batch] = entry
            for i in reversed(range(self.batch)):
                if self.carry:  # in place of following: position i's next row with pages (_carried_at), its pages
                    s.following[i] = following | (count << 16)
                    s.cursor[self.entry_at + 1 + i] = entry  # and its first table entry
                    count = jnp.where(counts[i] > 0, counts[i], count)
                    following = jnp.where(counts[i] > 0, self._carried_at(i), following)
                    entry = jnp.where(counts[i] > 0, self._first_entry(self._row_at(i)), entry)
                else:
                    following = jnp.where(counts[i] > 0, i, following)
                    s.following[i] = following
            s.cursor[0], s.cursor[1] = following, 0
            if self.carry:  # the cursor row's pages, the next fetch's slot, item and table entry
                s.cursor[2], s.cursor[3], s.cursor[self.item_at], s.cursor[self.entry_at] = count, 0, 0, entry
                for slot in range(self.ring_count):  # row 0's page 0 until fetched: in bounds past a call's last item
                    s.cursor[self.meta_at + slot] = 0
                self._fetch_pages(jnp.minimum(total, self.ahead * self.units))
            elif "index_fetch" not in self.skip:
                if self.units:  # block-major: the first steps' items (one fetch body)
                    pl.loop(0, jnp.minimum(total, self.ahead * self.units))(lambda _: self._fetch())
                else:
                    for k in range(RING_DEPTH):
                        pl.when(k < total)(self._fetch)

    def _fetch(self):
        """Start the DMA of the page under the cursor into its item's ring
        slot and advance the cursor (the place of its row in :meth:`score`'s
        order, and the page): a row's pages in order, then the next row with
        pages (O(1) scalar work, no search)."""
        s = self.s
        at, page = s.cursor[0], s.cursor[1]
        row = self._row_at(at)
        item = s.starts[row] + page
        entry = page * self.group + self.owner if self.global_pages else page
        table_row = row if self.table_row is None else self.table_row(row)
        block = self.table_ref[table_row * self.pages + entry]
        slot = jax.lax.rem(item, self.ring_count)
        if "index_dma" in self.skip:  # no copy consumes them: a store keeps them (counts[batch] is never read)
            s.counts[self.batch] = block + slot
        else:
            pltpu.make_async_copy(s.cache.at[block, self.layer], s.ring.at[slot], s.semaphores.at[slot]).start()
        wrap = page + 1 >= s.counts[row]
        s.cursor[0] = jnp.where(wrap, s.following[at + 1], at)
        s.cursor[1] = jnp.where(wrap, 0, page + 1)

    def _fetch_pages(self, n):
        """:func:`fetch_carry`: :meth:`_fetch` ``n`` times (traced) with the cursor in loop carries (its
        row, page, the row's pages and table entry, the next fetch's slot and item; stored back after the loop): a
        fetch reads the packed next-row word :meth:`prime` keeps in ``following`` and records its row and page in its
        slot's cursor entry (``meta_at + slot``), which :meth:`_score_items` reads. The same DMAs in the same order as
        :meth:`_fetch`."""
        s = self.s
        carry = (s.cursor[0], s.cursor[1], s.cursor[2], s.cursor[self.entry_at], s.cursor[3], s.cursor[self.item_at])
        at, page, count, entry, slot, item = jax.lax.fori_loop(0, n, lambda _, carry: self._fetch_one(carry), carry)
        s.cursor[0], s.cursor[1], s.cursor[2], s.cursor[self.entry_at] = at, page, count, entry
        s.cursor[3], s.cursor[self.item_at] = slot, item

    def _fetch_one(self, carry, live=None):
        """One fetch of :meth:`_fetch_pages` from the carried cursor ``(at, page, the row's pages, table entry, slot,
        item)``, ``at`` a :meth:`_carried_at` word, the entry the page's flat table entry (:meth:`_first_entry`, then
        a stride a page, so a fetch maps no table row): the next cursor. With ``live`` (traced) the fetch is issued
        and recorded only when it holds (the cursor advances regardless)."""
        s = self.s
        at, page, count, entry, slot, item = carry
        self._fetch_at(at, page, entry, slot, live)
        following = s.following[at & 0xFF]  # at <= batch: following[batch] is batch, no pages
        wrap = page + 1 >= count
        return (jnp.where(wrap, following & 0xFFFF, at), jnp.where(wrap, 0, page + 1),
                jnp.where(wrap, jax.lax.shift_right_logical(following, 16), count),
                jnp.where(wrap, s.cursor[self.entry_at + 1 + (at & 0xFF)],
                          entry + (self.group if self.global_pages else 1)),
                jnp.where(slot + 1 == self.ring_count, 0, slot + 1), item + 1)

    def _fetch_at(self, at, page, entry, slot, live=None):
        """The carried fetch of page ``page`` (flat table entry ``entry``) of the row of cursor word ``at`` into ring
        slot ``slot``: its DMA starts and its row and page are recorded in the slot's cursor entry, only when ``live``
        (traced) holds if given."""
        s = self.s
        # A fetch past the last (not live) has at == batch, row 0 and entry 0: its table read stays in bounds.
        row = jax.lax.shift_right_logical(at, 8)
        block = self.table_ref[entry]

        def issue():
            self._start_fetch(block, slot)
            s.cursor[self.meta_at + slot] = row | (page << 16)

        if live is None:
            issue()
        else:
            pl.when(live)(issue)

    def _start_fetch(self, block, slot):
        """Start the DMA of pool block ``block``'s page into ring slot ``slot``."""
        s = self.s
        if "index_dma" in self.skip:  # no copy consumes them: a store keeps them (counts[batch] is never read)
            s.counts[self.batch] = block + slot
        else:
            pltpu.make_async_copy(s.cache.at[block, self.layer], s.ring.at[slot], s.semaphores.at[slot]).start()

    def _build_items(self, total):
        """:func:`item_table` for the step, from :meth:`prime`'s counts and starts (``total`` items): item ``starts[row]
        + p``, the sequence at batch row ``row``'s local page ``p``, holds the page's pool block, ``row``, ``p`` and
        each pair of the sequence's rows' bounds within the page, ``clip(L - p tokens, 0, tokens)`` (the lanes below
        it are the lanes below ``L - p tokens``), two 16-bit halves a word; the ``units`` items past the last, row 0's
        page 0 with no tokens."""
        s, W, tokens = self.s, self.sequence_rows, self.page_tokens
        blocks, rows, pages, *bounds = self.items
        stride = self.group if self.global_pages else 1

        def sequence(q, item):
            row, count = q * W, s.counts[q * W]
            lengths = [local_length(self.position_ref[row + j], self.owner, tokens, self.group) for j in range(W)]
            entry = self._first_entry(row)

            @pl.loop(0, count)
            def page(p):
                at = item + p
                blocks[at] = self.table_ref[entry + p * stride]
                rows[at], pages[at] = row, p
                clipped = [jnp.clip(length - p * tokens, 0, tokens) for length in lengths]
                for w, ref in enumerate(bounds):
                    ref[at] = clipped[2 * w] | (clipped[2 * w + 1] << 16)

            return item + count

        jax.lax.fori_loop(0, self.batch // W, sequence, jnp.int32(0))
        for k in range(self.units):
            rows[total + k], pages[total + k] = 0, 0
            for ref in bounds:
                ref[total + k] = 0

    def _fetch_items(self, first, n):
        """Start the DMAs of items ``first .. first + n`` (traced) of the item table, each into its ring slot."""
        def fetch(item, slot):
            self._start_fetch(self.items[0][item], slot)
            return jnp.where(slot + 1 == self.ring_count, 0, slot + 1)

        jax.lax.fori_loop(first, first + n, fetch, jax.lax.rem(first, self.ring_count))

    def _fetch_table_step(self, n, base, slots):
        """:meth:`_fetch_step` from the item table for the step of items ``base ..`` in ring slots ``slots``, with
        ``n`` fetches (traced): ``(fetch, rest)``. In the steady state (the cursor a ring beyond ``base``, so ``n`` is
        at most ``units``) ``fetch(k)`` takes item ``base + ring + k`` into item ``k``'s slot; otherwise ``rest()``
        takes every one in order. The same DMAs in the same order as the walk's."""
        s, ahead = self.s, self.items[0].at[pl.ds(self.ring_count, self.items[0].shape[0] - self.ring_count)]
        cursor = s.cursor[self.item_at]
        done = jnp.where(cursor == base + self.ring_count, n, 0)

        def fetch(k: int):
            block = ahead[base + k]
            pl.when(k < done)(lambda: self._start_fetch(block, slots[k]))

        s.cursor[self.item_at] = cursor + n
        return fetch, lambda: pl.when(n > done)(lambda: self._fetch_items(cursor + done, n - done))

    def _first_entry(self, row):
        """The flat table entry of row ``row``'s first page on this rank."""
        table_row = row if self.table_row is None else self.table_row(row)
        return table_row * self.pages + (self.owner if self.global_pages else 0)

    def _carried_at(self, position: int):
        """The carried fetch's cursor word of scoring position ``position``: it and its row (:meth:`_row_at`) from
        bit 8, so a fetch reads no order table."""
        return position | (self._row_at(position) << 8)

    def _fetch_step(self, n, base):
        """:meth:`_fetch_pages` for the block-major step of items ``base ..`` with ``n`` fetches (traced, at most ``2
        units``): ``(fetch, rest)``. In the steady state, the cursor a ring beyond ``base``, fetch ``k`` takes item
        ``k``'s slot, and the first ``units`` that stay within ``FETCH_ROWS`` rows with pages from the cursor's are
        each found from the cursor in closed form (no chain through the walk): the step calls ``fetch(k)`` once item
        ``k``'s slot is read and ``rest()`` once every read is done, which takes the others in :meth:`_fetch_pages`'
        loop (every fetch out of the steady state). The same DMAs and records in the same order as the walk's."""
        s, U, stride = self.s, self.units, self.group if self.global_pages else 1
        at, page, count, entry = s.cursor[0], s.cursor[1], s.cursor[2], s.cursor[self.entry_at]
        slot, item = s.cursor[3], s.cursor[self.item_at]
        # The walk's rows from the cursor's: each one's cursor word, pages and the table entry of its page 0, and the
        # fetch that takes its page 0 (fetch k is page k - firsts[j] of row j).
        rows, firsts = [(at, count, entry - page * stride)], [-page]
        fetch_rows = FETCH_ROWS if self.sequence_rows == 1 else VERIFY_FETCH_ROWS
        for _ in range(fetch_rows):
            word, pages, _ = rows[-1]
            following = s.following[word & 0xFF]  # word <= batch: following[batch] is batch, no pages
            firsts.append(firsts[-1] + pages)
            rows.append((following & 0xFFFF, jax.lax.shift_right_logical(following, 16),
                         s.cursor[self.entry_at + 1 + (word & 0xFF)]))
        done = jnp.where(item == base + self.ring_count, jnp.minimum(jnp.minimum(n, U), firsts[fetch_rows]), 0)

        def place(k, last: int):  # fetch k's row among rows ..last: its cursor word, the page, pages, page 0's entry
            row, first = rows[0], firsts[0]
            for j in range(1, last + 1):
                later = k >= firsts[j]
                row = tuple(jnp.where(later, new, old) for new, old in zip(rows[j], row, strict=True))
                first = jnp.where(later, firsts[j], first)
            return row[0], k - first, row[1], row[2]

        def fetch(k: int):
            word, row_page, _, start = place(k, fetch_rows - 1)
            fetch_slot, live = slot + k, k < done
            # A fetch that does not hold reads table entry 0: past the rows above, its entry may leave the table.
            self._fetch_at(word, row_page, jnp.where(live, start + row_page * stride, 0),
                           jnp.where(fetch_slot >= self.ring_count, fetch_slot - self.ring_count, fetch_slot), live)

        word, row_page, pages, start = place(done, fetch_rows)
        s.cursor[0], s.cursor[1], s.cursor[2] = word, row_page, pages
        s.cursor[self.entry_at] = start + row_page * stride
        after = slot + done
        s.cursor[3] = jnp.where(after >= self.ring_count, after - self.ring_count, after)
        s.cursor[self.item_at] = item + done
        return fetch, lambda: pl.when(n > done)(lambda: self._fetch_pages(n - done))

    def _step_slots(self, first, whole: bool):
        """The ring slots of a block-major step's items from slot ``first`` (increments). ``whole``: a call of every
        row, whose steps start at multiples of ``units`` (its items at 0), which divides the ring: the slots do not
        wrap."""
        if whole:
            return [first + k for k in range(self.units)]
        return [first] + [jnp.where(first + k >= self.ring_count, first + k - self.ring_count, first + k)
                          for k in range(1, self.units)]

    def _cursor_item(self):
        """The item under the fetch cursor: the next :meth:`_fetch` starts
        it (the total once every item has started)."""
        s = self.s
        at = s.cursor[0]
        return jnp.where(at >= self.batch, s.starts[self.batch], s.starts[self._row_at(at)] + s.cursor[1])

    def _region(self, name):
        """``KernelConfig.phase_scopes``: an XProf scope ``name`` (else none)."""
        return jax.named_scope(name) if _config().phase_scopes else contextlib.nullcontext()

    def _row_at(self, i):
        """The row :meth:`score` takes ``i``-th: row ``i``, or with the order
        the row at slot ``i``."""
        return i if self.order is None else self.order[1, jnp.minimum(i, self.batch - 1)]

    def _selections(self):
        return self.selection if isinstance(self.selection, (list, tuple)) else [self.selection]

    def set_round_hooks(self, *hooks):
        """Hook ``k`` runs while the first pass's select's step ``k``'s first exchange is in flight (once a step that
        selects; ``TopkSelect.round_hooks``)."""
        selection = self._selections()[0]
        if len(hooks) > selection.form.sure_rounds:
            raise ValueError(f"select: {len(hooks)} round hooks, but every call runs {selection.form.sure_rounds} "
                             f"rounds")
        selection.round_hooks = hooks

    def round_hook_runs(self):
        """Whether the select runs the round hooks: it selects, through at least one exchange stage."""
        selection = self._selections()[0]
        if not selection.stages:
            return jnp.bool_(False)
        return self.runs if selection.runs is None else self.runs & selection.runs

    def score_and_select(self, after_score=None):
        """Score every row, then (with ``index_debug``, after the scores' check
        copy: the select turns them into keys in place) select each row's
        top-k across the group (when the step scores). With two passes
        (:func:`select_rows`) each half of the rows is scored into the one
        scores view and selected by its own ``TopkSelect`` before the next.
        ``after_score`` runs once, between the first pass's score and its select."""
        selections = self._selections()
        if len(selections) > 1 and self.s.debug is not None:
            raise ValueError("index_debug takes one select pass: no halves")
        outputs = None if self.s.debug is None else self.s.debug[0]
        for g, selection in enumerate(selections):
            self.score(g * self.select_rows, self.select_rows if len(selections) > 1 else self.batch)
            if outputs is not None:

                @pl.when(self.active)
                def _():
                    copy = self._debug_copy(outputs, "scores", self.s.scores)
                    copy.start()
                    copy.wait()
            if after_score is not None and g == 0:
                after_score()
            if self.before_select is not None and g == 0:
                self.before_select()
            pl.when(self.runs)(lambda selection=selection: selection.run(self.s.scores))
            if self.s.gather is not None:
                from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_gather

                if self.defer_lists:
                    if len(selections) > 1 or not dsa_gather.deferred(self.batch, self.sequence_rows):
                        raise ValueError("deferred gather lists take one select pass at their shapes")
                    with self.scope("index_list_counts"):
                        pl.when(self.runs)(lambda selection=selection: dsa_gather.count_lists(
                            selection, self.s.gather, 0, self.sequence_rows))
                else:
                    with self.scope("index_gather_lists"):
                        pl.when(self.runs)(lambda selection=selection, g=g: dsa_gather.compact(
                            selection, self.s.gather, g * self.select_rows, self.sequence_rows, *self._list_form()))
        if self.after_select is not None:
            self.after_select()

    def list_group_rows(self) -> int:
        """The rows of one group of the deferred gather lists (:meth:`compact_lists`)."""
        from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_gather

        return dsa_gather.list_group_rows(self._selections()[0])

    def compact_lists(self, lo, hi, wait: bool = True):
        """With ``defer_lists``: the gather lists of row groups ``lo .. hi`` (traced, :meth:`list_group_rows` rows
        each), whose counts score_and_select left (when the step scores). ``wait`` False: their SMEM copies are
        left in flight for :meth:`wait_lists`."""
        from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_gather

        with self.scope("index_gather_lists"):
            pl.when(self.runs)(lambda: dsa_gather.compact_groups(
                self._selections()[0], self.s.gather, 0, self.sequence_rows, *self._list_form(), lo, hi, wait))

    def wait_lists(self, lo, hi):
        """Waits for the SMEM copies of row groups ``lo .. hi``' lists that ``compact_lists(lo, hi, wait=False)``
        started."""
        from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_gather

        with self.scope("index_gather_lists"):
            pl.when(self.runs)(lambda: dsa_gather.wait_groups(self._selections()[0], self.s.gather, 0, lo, hi))

    def _list_block(self, row, page):
        """Row ``row``'s pool block of its local page ``page`` (resolved gather lists: rows by slot)."""
        if self.order is not None:
            raise ValueError("resolved gather lists take rows in order")
        entry = page * self.group + self.owner if self.global_pages else page
        table_row = row if self.table_row is None else self.table_row(row)
        return self.table_ref[table_row * self.pages + jnp.minimum(entry, self.pages - 1)]

    def _list_form(self):
        """``dsa_gather.compact``'s ``block_of`` and ``pages`` for this call."""
        from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_gather

        pages = dsa_gather.page_lists(self.batch, self.sequence_rows)
        if not dsa_gather.resolved(self.batch, self.sequence_rows):
            return None, pages
        return (self._list_blocks() if pages else self._list_block), pages

    def _list_blocks(self):
        """:meth:`_list_block` as ``dsa_gather.PoolBlocks``: a row's table offset, then its page's entry."""
        if self.order is not None:
            raise ValueError("resolved gather lists take rows in order")
        from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_gather

        def row_base(row):
            return (row if self.table_row is None else self.table_row(row)) * self.pages

        def entry(page):
            return jnp.minimum(page * self.group + self.owner if self.global_pages else page, self.pages - 1)

        return dsa_gather.PoolBlocks(self.table_ref, row_base, entry, self.list_blocks)

    def _by_pass(self, row, pick):
        """``pick(selection, pass row)`` for ``row`` (traced): of its pass's
        select, computed for every pass and chosen when there are several."""
        selections = self._selections()
        slot = self._slot(row)
        if len(selections) == 1:
            return pick(selections[0], slot)
        rows = self.select_rows
        if len(selections) > 2:  # quarters: pass g holds slots g rows ..
            last = len(selections) - 1
            chosen = pick(selections[last], jnp.maximum(slot - last * rows, 0))
            for g in range(last - 1, -1, -1):
                chosen = jnp.where(slot < (g + 1) * rows,
                                   pick(selections[g], jnp.clip(slot - g * rows, 0, rows - 1)), chosen)
            return chosen
        first = pick(selections[0], jnp.minimum(slot, rows - 1))
        second = pick(selections[1], jnp.maximum(slot - rows, 0))
        return jnp.where(slot < rows, first, second)

    def _slot(self, row):
        """Batch row ``row``'s slot: its virtual row (one part a row), or its
        place in the select's position order."""
        return row if self.order is None else self.order[0, row]

    def lanes(self, row, first, tokens: int, *, whole_tiles: bool = False):
        """Row ``row``'s selection of local tokens ``first ..`` (``dsa_select.TopkSelect.lanes``)."""
        return self._by_pass(row, lambda selection, r: selection.lanes(r, first, tokens, whole_tiles=whole_tiles))

    def step_lanes(self, first):
        """All eight rows' selections of a fold step (``dsa_select.TopkSelect.step_lanes``)."""
        selections = self._selections()
        if len(selections) != 1:
            raise ValueError("a step's lanes take one select pass")
        return selections[0].step_lanes(first)

    def new_score(self, row):
        """Row ``row``'s new token's score (traced row), lane-broadcast ``[1,
        128]`` FP32, as every rank computed it in :meth:`score`."""
        sub = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)
        tile = self.s.new_scores[pl.ds(pl.multiple_of(row // 8 * 8, 8), 8), :]
        return jnp.sum(jnp.where(sub == row % 8, tile, 0.0), axis=0, keepdims=True)

    def row_selected_new(self, row):
        """Whether row ``row``'s new token is among its selected tokens (a bool
        scalar): always for a row within the top-k, decided from its live
        position, since in a step that does not score the select's state is
        another layer's; else the select's decision in this step."""
        short = jnp.logical_not(self.position_ref[row] + 1 > INDEX_TOPK)
        score = self.new_score(row)
        return short | (self.runs & self._by_pass(row, lambda selection, r: selection.new_selected(r, score)))

    def rows_selected_new(self, first, rows: int):
        """Int32 ``[rows, 1]`` 0/1: :meth:`row_selected_new` of batch rows
        ``first .. first + rows`` (``first`` may be traced) with no scalar per
        row: whole 8-row tiles of the select's state when the rows are its
        virtual rows in batch order (one part a row, no order), else row by
        row, unrolled."""
        sub = jax.lax.broadcasted_iota(jnp.int32, (rows, 1), 0)
        short = jnp.zeros((rows, 1), jnp.int32)
        for j in range(rows):
            short = jnp.where(sub == j, (self.position_ref[first + j] + 1 <= INDEX_TOPK).astype(jnp.int32), short)
        if self.order is None and self.parts == 1 and rows % 8 == 0:
            selections = self._selections()
            tiles = []
            for t in range(rows // 8):
                base = first + 8 * t
                tile = pl.ds(base if isinstance(base, int) else pl.multiple_of(base, 8), 8)
                score = self.s.new_scores[tile, :]
                if len(selections) == 1:
                    tiles.append(selections[0].new_selected_tile(base, score))
                    continue
                if len(selections) > 2:  # quarters: the tile's pass is base // select_rows
                    part, last = self.select_rows, len(selections) - 1
                    tile_chosen = selections[last].new_selected_tile(jnp.maximum(base - last * part, 0), score)
                    for g in range(last - 1, -1, -1):
                        tile_chosen = jnp.where(base < (g + 1) * part, selections[g].new_selected_tile(
                            jnp.clip(base - g * part, 0, part - 8), score), tile_chosen)
                    tiles.append(tile_chosen)
                    continue
                half = self.select_rows
                tiles.append(jnp.where(
                    base < half,
                    selections[0].new_selected_tile(jnp.minimum(base, half - 8), score),
                    selections[1].new_selected_tile(jnp.maximum(base - half, 0), score)))
            chosen = tiles[0] if len(tiles) == 1 else jnp.concatenate(tiles, axis=0)
        else:
            chosen = jnp.zeros((rows, 1), jnp.int32)
            for j in range(rows):
                score = self.new_score(first + j)
                chosen = jnp.where(
                    sub == j,
                    self._by_pass(first + j, lambda selection, r, score=score: selection.new_selected_lanes(r, score)),
                    chosen)
        return short | jnp.where(self.runs, chosen, 0)

    def score(self, first, rows: int):
        """Score the rows the scoring order (:meth:`_row_at`) takes ``first ..
        first + rows`` (``first`` may be traced, a multiple of 8 when ``rows``
        is) over their pages in the fetch order, each row's new token last
        (when active). Grouped (:meth:`_groups_new_tokens`): every sequence's
        pages, then each group of 8 rows' new tokens."""
        grouped = self._groups_new_tokens(rows)
        if self.carry and not grouped:
            raise ValueError(f"the carried fetch takes block-major calls: {rows} rows do not group their new tokens")
        step = self.sequence_rows if grouped else 1  # a sequence's other rows have no pages
        with self.scope("index_score"):
            @pl.when(self.runs)
            def _():
                if self.units and grouped:
                    self._score_items(first, rows)
                    if self.new_group < 8:
                        self._score_new_tokens(first)
                        return

                    trip = max(n for n in range(1, NEW_TOKEN_GROUPS + 1) if rows // 8 % n == 0)

                    @pl.loop(0, rows // (8 * trip))
                    def new_tokens(g):
                        self._score_new_tokens(*(pl.multiple_of(first + 8 * (trip * g + i), 8) for i in range(trip)))
                    return

                @pl.loop(0, rows // step)  # one row body: unrolled rows grow the program into instruction-memory overlays
                def row(j):
                    self._score_row(self._row_at(first + j * step), new_tokens=not grouped)

                if grouped:
                    @pl.loop(0, rows // 8)
                    def group(g):
                        with self._region("score_new"):
                            self._score_new_tokens(pl.multiple_of(first + 8 * g, 8))

    def _score_items(self, first, rows: int):
        """Block-major: the cached pages of the rows the scoring order takes
        ``first .. first + rows``, as (sequence, page) items in the fetch order,
        ``units`` items a loop step whatever sequences they belong to. A step
        tops the ring up to ``ahead`` steps beyond itself (each fetch into the
        slot of an item already scored), walks its items' rows and pages from
        the counts, issues every item's wait and reads, then scores each item
        as :meth:`_score_row`'s page loop does (the same arithmetic, so the same
        bits) and stores them last (masked to the item's rows). Items past the
        call's last score stale bytes and store nothing; the new tokens follow
        (:meth:`_score_new_tokens`). With :attr:`fields_in_score` a step first decodes
        the fields of its sequences that no step before it did, and the next
        ``FIELD_STEP_SEQUENCES`` sequences' under its dots; the rest follow the loop."""
        s, tokens, W, U, parts = self.s, self.page_tokens, self.sequence_rows, self.units, self.parts
        chunks = tokens // 128
        # A row's total on the sublanes of its parts (the one sequence's rows at 2 r and 2 r + 1 when two a row).
        sublane_rows = [r // parts if parts > 1 else r % W for r in range(8)]
        paired = sublane_rows == [0, 1, 2, 3] * 2  # four-row sequences: two rows a vreg (_pair_rows)
        dots, store = "index_dots" not in self.skip, "index_store" not in self.skip
        sublane = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)
        lane = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 1)
        # A page's chunk c holds its tokens 128 c + lane; the rows' limits are taken from the page's first token.
        chunk_lanes = [lane + 128 * c for c in range(chunks)]
        last = first + rows
        total = s.starts[self.batch]
        item_lo = s.starts[self._row_at(first)]
        item_hi = jnp.where(last >= self.batch, total, s.starts[self._row_at(jnp.minimum(last, self.batch - 1))])
        if not self.carry:
            s.cursor[2], s.cursor[3] = s.following[first], 0  # the walk: the scoring position and page of the next item

        def length(j):  # each row's local length (the scores' bound), once a call
            row = self._row_at(first + j)
            s.cursor[4 + row] = local_length(self.position_ref[row], self.owner, tokens, self.group)

        if self.items is None:  # the item table holds each item's bounds
            pl.loop(0, rows, unroll=LENGTH_ROWS)(length)

        # The carried fetch: the step's first ring slot in the loop carry (one remainder a call, then increments).
        slot0 = (jax.lax.rem(item_lo.astype(jnp.uint32), jnp.uint32(self.ring_count)).astype(jnp.int32)
                 if self.carry else jnp.int32(0))
        if self.fields_in_score:  # the scoring position of the next sequence whose fields are decoded, in the carry
            def decode(at):  # the fields of every row of the sequence at scoring position at
                for j in range(W):
                    self._store_fields(self._row_at(at) + j, self._read_fields(self._row_at(at) + j))
                return at + W

            def decode_through(at, item):  # from position at, every sequence whose first item is at most item
                return jax.lax.while_loop(lambda at: (at < last) & (s.starts[self._row_at(at)] <= item), decode, at)

        @functools.partial(jax.lax.fori_loop, 0, (item_hi - item_lo + U - 1) // U,
                           init_val=(slot0, first) if self.fields_in_score else slot0)
        def step(b, carry):
            slot0, decoded = carry if self.fields_in_score else (carry, None)
            base = item_lo + U * b
            if self.fields_in_score:  # the step's sequences: decoded by the steps before it but at the first
                decoded = decode_through(decoded, jnp.minimum(base + U, item_hi) - 1)
            if self.carry:  # rows and pages: read with each slot after the waits, not held across them in spills
                items = [(base + k < item_hi, None, None, slot)
                         for k, slot in enumerate(self._step_slots(slot0, rows == self.batch))]
            else:
                if "index_fetch" not in self.skip:
                    limit = jnp.minimum(total, base + (self.ahead + 1) * U)
                    pl.loop(0, jnp.clip(limit - self._cursor_item(), 0, 2 * U))(lambda _: self._fetch())
                items, at, page = [], s.cursor[2], s.cursor[3]
                for k in range(U):
                    row = self._row_at(jnp.minimum(at, self.batch - 1))
                    items.append((base + k < item_hi, row, page, jax.lax.rem(base + k, self.ring_count)))
                    wrap = page + 1 >= s.counts[row]
                    at = jnp.where(wrap, s.following[jnp.minimum(at + 1, self.batch)], at)
                    page = jnp.where(wrap, 0, page + 1)
                s.cursor[2], s.cursor[3] = at, page
            if "index_dma" not in self.skip:
                for valid, _, _, slot in items:
                    copy = pltpu.make_async_copy(s.ring.at[slot], s.ring.at[slot], s.semaphores.at[slot])
                    pl.when(valid)(copy.wait)
            if self.carry:  # into the slots of the items scored so far: up to a ring beyond them
                limit = jnp.minimum(total, jnp.minimum(base + U, item_hi) + self.ring_count)
                n = jnp.clip(limit - s.cursor[self.item_at], 0, 2 * U)
                fetch, rest = (self._fetch_step(n, base) if self.items is None
                               else self._fetch_table_step(n, base, [slot for *_, slot in items]))
            # The ring, queries, weights and scores may be views of one allocation (the decode stack's): every read
            # of the step goes before its stores, which would otherwise order the later reads behind them.
            reads = []
            for k, (valid, row, page, slot) in enumerate(items):
                if self.items is not None:  # the item's: past the call's last, row 0's page 0
                    row, page = self.items[1][base + k], self.items[2][base + k]
                elif self.carry:  # as the item's fetch recorded them: a fetched (or prime's) sequence's first row
                    meta = s.cursor[self.meta_at + slot]
                    row, page = meta & 0xFFFF, jax.lax.shift_right_logical(meta, 16)
                else:
                    row = jnp.minimum(row, self.batch - W)  # a sequence's first row (clamped past the last item)
                held = s.ring.at[slot]
                exponents = held[pl.ds(tokens, dsa_cache.SCALE_ROWS), :].astype(jnp.int32) if dots else None
                keys = pltpu.bitcast(held[pl.ds(0, tokens), :], jnp.float8_e4m3fn) if dots else None
                stacked = s.queries[pl.ds(row, W)].reshape(INDEX_HEADS * W, INDEX_DIM) if dots else None
                weights = s.weights[pl.ds(row, W)] if dots else None
                # The item's bound words (_build_items), else its rows' lengths.
                lengths = ([ref[base + k] for ref in self.items[3:]] if self.items is not None
                           else [s.cursor[4 + row + j] for j in range(W)])
                reads.append((row, page, exponents, keys, stacked, weights, lengths))
                # Every k, in order: _fetch_step wrote the cursor as if each live one ran. A live fetch k has
                # k < n <= min(base + units, item_hi) - base, so item k is in the call and waited on above.
                if self.carry:  # the item's slot is read: the page it takes next may start
                    fetch(k)
            ahead = []  # the next sequences' fields (the last one's again once every one is decoded)
            for i in range(FIELD_STEP_SEQUENCES if self.fields_in_score else 0):
                head = self._row_at(jnp.minimum(decoded + W * i, last - W))
                ahead += [(head + j, self._read_fields(head + j)) for j in range(W)]
            out = []  # (target planes, chunk, value, store mask)
            for (valid, *_), (row, page, exponents, keys, stacked, weights, lengths) in zip(items, reads, strict=True):
                if parts == 1:
                    vrow = self._score_vrow(row, 0)[1]
                    sub_first, tile_base = vrow & 7, pl.multiple_of(vrow - (vrow & 7), 8)
                    keep = (sublane >= sub_first) & (sublane < sub_first + W) & valid
                    page = page if self.carry else jnp.where(valid, page, 0)
                    limits = (_bounds_on_sublanes(lengths, W) if self.items is not None
                              else _on_sublanes([length - page * tokens for length in lengths],
                                                [sub_first + j for j in range(W)]))
                    planes = s.scores.at[pl.ds(page * chunks, chunks), pl.ds(tile_base, 8), :]
                else:
                    page = page if self.carry else jnp.where(valid, page, 0)
                    part_pages = self.part_tokens // tokens
                    part = page // part_pages
                    keep = (sublane % parts == part) & valid
                    bounds = [length - page * tokens for length in lengths]
                    limits = functools.reduce(lambda out, j: jnp.where(sublane // parts == j, bounds[j], out),
                                              range(W - 1), jnp.broadcast_to(bounds[-1], (8, 128)))
                    planes = s.scores.at[pl.ds((page - part * part_pages) * chunks, chunks), pl.ds(0, 8), :]
                # The page's chunks in one dot: each 128-key column block is that chunk's own dot.
                page_logits = jax.lax.dot_general(stacked, keys, (((1,), (1,)), ((), ())),
                                                  preferred_element_type=jnp.float32) if dots else None
                for c in range(chunks):
                    if dots:
                        assert page_logits is not None and weights is not None and exponents is not None
                        logits = page_logits[:, 128 * c:128 * (c + 1)]
                        partials = _head_partials(logits, [weights[j] for j in range(W)])
                        sums = (_paired_sums(_pair_rows(partials)) if paired
                                else _butterfly([partials[r] for r in sublane_rows]))
                        value = jnp.where(chunk_lanes[c] < limits, sums * _scale(exponents[c:c + 1]), -jnp.inf)
                    else:
                        value = jnp.full((8, 128), -jnp.inf, jnp.float32)
                    out.append((planes, c, value, keep))
            for row, fields in ahead:
                self._store_fields(row, fields)
            if store:
                for planes, c, value, keep in out:
                    pltpu.store(planes.at[c], value, mask=keep)
            if self.carry:
                rest()
                slot0 = jnp.where(slot0 + U >= self.ring_count, slot0 + U - self.ring_count, slot0 + U)
            if self.fields_in_score:
                return slot0, jnp.minimum(decoded + W * FIELD_STEP_SEQUENCES, last)
            return slot0

        if self.fields_in_score:  # the sequences no item reached (and every one when no step ran)
            jax.lax.while_loop(lambda at: at < last, decode, step[1])

    def _groups_new_tokens(self, rows: int) -> bool:
        """Whether a call of ``rows`` rows scores its new tokens per group of
        8 rows (:attr:`new_group`) in the scoring order: whole groups, sequences
        within a group (the select's order keeps a sequence's rows together, in
        order), and a scores view of whole groups."""
        return (self.group_new_tokens and rows % self.new_group == 0 and 8 % self.sequence_rows == 0
                and self.select_rows % self.new_group == 0)

    def _score_new_tokens(self, *ats):
        """The new tokens of the 8 rows the scoring order takes ``at ..``, for
        each ``at`` of ``ats``, as :meth:`_score_earlier` and :meth:`_score_row`
        score and store them: one dot of the 8 rows' stacked queries against
        their 8 new keys (key row ``r`` is the ``r % 8``-th row's), each row's
        head sums over all of them with lane ``l`` scaled by token ``l % 8``'s
        exponent (every element the arithmetic of the row's dot against that
        token's broadcast key), then the new-token scores (one tile store when
        the rows are a tile's, else one masked store each) and each row's own
        and earlier rows' tokens stored on their pages' owners in position
        order. Every group's reads go before any group's stores, so one group's
        dot and sums overlap another's."""
        s, W, rows = self.s, self.sequence_rows, range(self.new_group)
        dots = "index_dots" not in self.skip
        lane = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 1)
        groups = []
        for at in ats:
            if self.order is None:
                batch_rows = [at + r for r in rows]
            else:  # whole sequences, each at a slot that is a multiple of W, its rows in order
                batch_rows = [self._row_at(at + W * (r // W)) + r % W for r in rows]
            reads = None
            if dots:
                keys = jnp.concatenate([self.new_value_ref[b, 0:1, :] for b in batch_rows], axis=0)
                queries = jnp.concatenate([s.queries[b] for b in batch_rows], axis=0)
                weights = [s.weights[b] for b in batch_rows]
                exponents = [self.new_value_ref[b, 1:2, :].astype(jnp.float32).astype(jnp.int32) for b in batch_rows]
                reads = keys, queries, weights, exponents
            groups.append((at, batch_rows, reads))
        scored = []
        for at, batch_rows, reads in groups:
            if dots:
                keys, queries, weights, exponents = reads
                logits = jax.lax.dot_general(queries, jnp.concatenate([keys] * (128 // self.new_group), axis=0),
                                             (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
                partials = _head_partials(logits, weights)
                exponent = functools.reduce(
                    lambda out, r: jnp.where(lane[0:1] % self.new_group == r, exponents[r], out), rows[:-1],
                    exponents[-1])
                values, totals = [], []
                for j in rows:
                    total = partials[j]
                    for shift in (4, 2, 1):
                        total = total + pltpu.roll(total, shift, 0)
                    total = total * _scale(exponent)
                    if self.new_token_tiles:
                        totals.append(jnp.broadcast_to(total[0:1], (8, 128)))
                    else:
                        values.append([jnp.broadcast_to(total[0:1, t:t + 1], (8, 128)) for t in rows])
                if self.new_token_tiles:  # token t's tile: row j's sum of it (its sublane 0's) on sublane j
                    sublane = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)
                    stacked = functools.reduce(lambda out, j: jnp.where(sublane == j, totals[j], out), rows[:-1],
                                               totals[-1])
                    values = [jnp.broadcast_to(stacked[:, t:t + 1], (8, 128)) for t in rows]
            elif self.new_token_tiles:
                values = [jnp.full((8, 128), -jnp.inf, jnp.float32)] * self.new_group
            else:
                values = [[jnp.full((8, 128), -jnp.inf, jnp.float32)] * self.new_group for _ in rows]
            scored.append((at, batch_rows, values))
        for at, batch_rows, values in scored:
            self._store_new_tokens(at, batch_rows, values)

    def _store_new_tokens(self, at, batch_rows, values):
        """:meth:`_score_new_tokens`' stores of one group: its new-token scores, then its tokens on their owners."""
        s, tokens, W, rows = self.s, self.page_tokens, self.sequence_rows, range(self.new_group)
        store = "index_store" not in self.skip
        sublane = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)
        lane = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 1)
        if self.new_token_tiles:
            self._store_new_token_tiles(at, batch_rows, values)
            return
        if store and s.new_scores is not None:
            if self.order is None:
                s.new_scores[pl.ds(at, 8), :] = functools.reduce(
                    lambda out, j: jnp.where(sublane == j, values[j][j], out), rows[:-1], values[-1][-1])
            else:
                for j, b in enumerate(batch_rows):
                    pltpu.store(s.new_scores.at[pl.ds(pl.multiple_of(b // 8 * 8, 8), 8), :], values[j][j],
                                mask=sublane == b % 8)
        owner_scope = self._region("score_owner")
        owner_scope.__enter__()
        # Each token's stores into its row and its sequence's later rows (each row's stores still in position
        # order), masked to no lane on a rank that does not own it: straight-line code, no branch a token. The
        # addresses must stay rank-independent (the owner's), so a store that writes no lane is still in bounds.
        slots = [self._slot(b) for b in batch_rows]
        tests = []
        for t in rows:
            position = self.position_ref[batch_rows[t]]
            global_page, offset = mla_dcp.div_mod(position, tokens)
            local_page, member = mla_dcp.div_mod(global_page, self.group)
            plane, token_lane = mla_dcp.div_mod(local_page * tokens + offset, 128)
            later = range(t, t - t % W + W)
            if self.parts == 1:  # every local token in the one part: its plane, the row's slot
                targets = [(plane, self._score_vrow(batch_rows[j], 0, slots[j])[1]) for j in later]
            else:
                targets = [self._score_vrow(batch_rows[j], plane * 128, slots[j]) for j in later]
            tests.append((member == self.owner, token_lane, later, targets))
        for t, (owns, token_lane, later, targets) in enumerate(tests):
            first_lane = jnp.where(owns, token_lane, 128)  # past the last lane: an unowned token stores none
            for j, (plane, vrow) in zip(later, targets, strict=True):
                if store:
                    self._store_at(plane, vrow, jnp.where(lane == token_lane, values[j][t], -jnp.inf),
                                   lane >= first_lane)
        owner_scope.__exit__(None, None, None)

    def _store_new_token_tiles(self, at, batch_rows, values):
        """:meth:`_store_new_tokens` with :attr:`new_token_tiles`, ``values[t]`` token ``t``'s tile (row ``j``'s
        score on sublane ``j``): row ``j``'s new-token score is ``values[j]``'s sublane ``j``, and token ``t``'s
        stores into its row and its sequence's later rows (sublanes ``t ..`` of the group's tile) are one store,
        tokens in position order: every sublane gets the bits and the order of its own stores."""
        s, tokens, W, rows = self.s, self.page_tokens, self.sequence_rows, range(self.new_group)
        store = "index_store" not in self.skip
        sublane = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)
        lane = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 1)
        if store and s.new_scores is not None:
            s.new_scores[pl.ds(at, 8), :] = functools.reduce(
                lambda out, j: jnp.where(sublane == j, values[j], out), rows[:-1], values[-1])
        with self._region("score_owner"):
            tests = []
            for t in rows:
                global_page, offset = mla_dcp.div_mod(self.position_ref[batch_rows[t]], tokens)
                local_page, member = mla_dcp.div_mod(global_page, self.group)
                plane, token_lane = mla_dcp.div_mod(local_page * tokens + offset, 128)
                tests.append((member == self.owner, plane, token_lane))
            for t, (owns, plane, token_lane) in enumerate(tests):
                first_lane = jnp.where(owns, token_lane, 128)  # past the last lane: an unowned token stores none
                keep = (sublane >= t) & (sublane < t - t % W + W) & (lane >= first_lane)
                if store:
                    pltpu.store(s.scores.at[plane, pl.ds(at, 8), :],
                                jnp.where(lane == token_lane, values[t], -jnp.inf), mask=keep)

    def _score_row(self, row, new_tokens: bool = True):
        """Row ``row``'s scores. A verify sequence's rows share its pages
        (``sequence_rows`` > 1): its first row streams them once and scores
        every row of the sequence over them, one MXU dot of the rows' stacked
        queries per 128 keys (:func:`_head_sums`); the other rows' page counts
        are 0. Each row then scores its earlier rows' tokens and its own
        (``new_tokens``; else :meth:`_score_new_tokens` does)."""
        setup = self._region("score_setup")
        setup.__enter__()
        s, tokens = self.s, self.page_tokens
        dots, store = "index_dots" not in self.skip, "index_store" not in self.skip
        queries, weights = s.queries[row], s.weights[row]
        position, start, total = self.position_ref[row], s.starts[row], s.starts[self.batch]
        rows = range(self.sequence_rows)
        # A non-first row's loop never runs; clamp its rows to the batch so no read leaves it.
        lengths = [local_length(self.position_ref[jnp.minimum(row + j, self.batch - 1)], self.owner, tokens, self.group)
                   for j in rows]
        lane = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 1)
        aligned = (self.sequence_rows == 1 or self._one_tile()) and self.parts == 1
        if aligned:
            # One part a row: the sequence's rows sit on sublanes first .. first + W - 1 of one tile row for every
            # token (_score_vrow), and token t is on plane t // 128 (constants of the sequence, outside the loop).
            vrow = self._score_vrow(row, 0)[1]
            first, base = vrow & 7, pl.multiple_of(vrow - (vrow & 7), 8)
            sublane = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)
            keep = (sublane >= first) & (sublane < first + self.sequence_rows)
            limits = _on_sublanes(lengths, [first + j for j in rows])
        setup.__exit__(None, None, None)

        @pl.loop(0, s.counts[row])
        def page(p):
            item = start + p
            slot = jax.lax.rem(item, RING_SLOTS)
            if "index_dma" not in self.skip:
                with self._region("score_wait"):
                    pltpu.make_async_copy(s.ring.at[slot], s.ring.at[slot], s.semaphores.at[slot]).wait()
            # The ring and the scores are views of one allocation: a page's reads go before its stores, which would
            # otherwise order each chunk's key loads behind the previous chunk's score store.
            exponents = s.ring[slot, pl.ds(tokens, dsa_cache.SCALE_ROWS), :].astype(jnp.int32)
            keys = [pltpu.bitcast(s.ring[slot, pl.ds(128 * c, 128), :], jnp.float8_e4m3fn)
                    for c in range(tokens // 128)] if dots else []
            if "index_fetch" not in self.skip:
                pl.when(item + RING_DEPTH < total)(self._fetch)  # into the slot item - 1 used
            if aligned:
                # Every row's partial head sum on the sublanes its sublane residue picks (W divides 8 and first is a
                # multiple of W), one butterfly for the sequence's sums, one mask and scale, one masked store.
                stacked = [s.queries[row + j] for j in rows] if dots else []
                sequence_weights = [s.weights[row + j] for j in rows] if dots else []
                for c in range(tokens // 128):
                    token = p * tokens + 128 * c
                    if dots:
                        logits = jax.lax.dot_general(jnp.concatenate(stacked, axis=0), keys[c],
                                                     (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
                        partials = _head_partials(logits, sequence_weights)
                        sums = _butterfly([partials[r % self.sequence_rows] for r in range(8)])
                        value = jnp.where(token + lane < limits, sums * _scale(exponents[c:c + 1]), -jnp.inf)
                    else:
                        value = jnp.full((8, 128), -jnp.inf, jnp.float32)
                    if store:
                        target = self.s.scores.at[p * (tokens // 128) + c, pl.ds(base, 8), :]
                        if self.sequence_rows == 8:
                            target[...] = value
                        else:
                            pltpu.store(target, value, mask=keep)
                return
            if self._one_tile():
                # A sequence's rows share one tile of each 128 keys' scores: their sums go to their sublanes, then
                # one mask, scale and read-modify-write for all of them.
                for c in range(tokens // 128):
                    token = p * tokens + 128 * c
                    sublanes = [self._score_vrow(row + j, token)[1] % 8 for j in rows]
                    if dots:
                        sums = _head_sums([s.queries[row + j] for j in rows], [s.weights[row + j] for j in rows],
                                          keys[c])
                        value = jnp.where(token + lane < _on_sublanes(lengths, sublanes),
                                          _on_sublanes(sums, sublanes) * _scale(exponents[c:c + 1]), -jnp.inf)
                    else:
                        value = jnp.full((8, 128), -jnp.inf, jnp.float32)
                    if store:
                        self._store_tile(row, token, value, sublanes)
                return
            values = []  # [chunk][row of the sequence]
            for c in range(tokens // 128):
                if dots:
                    if self.sequence_rows == 1:
                        sums = [_head_sum(queries, weights, keys[c])]
                    else:
                        sums = _head_sums([s.queries[row + j] for j in rows], [s.weights[row + j] for j in rows],
                                          keys[c])
                    values.append([jnp.where(p * tokens + 128 * c + lane < lengths[j],
                                             sums[j] * _scale(exponents[c:c + 1]), -jnp.inf) for j in rows])
                else:
                    values.append([jnp.full((8, 128), -jnp.inf, jnp.float32) for _ in rows])
            if store:
                for c, by_row in enumerate(values):
                    for j, value in enumerate(by_row):
                        self._store(row + j, p * tokens + 128 * c, value)

        if not new_tokens:
            return
        if self.sequence_rows > 1:
            self._score_earlier(row, queries, weights, dots, store)
        global_page = position // tokens
        # The new token, not in the cache until the op commits it after the stack, is scored on every rank (the select
        # decides its flag everywhere) and stored on its page's owner.
        if dots:
            keys = jnp.broadcast_to(self.new_value_ref[row, 0:1, :], (128, INDEX_DIM))
            exponent = self.new_value_ref[row, 1:2, :].astype(jnp.float32).astype(jnp.int32)
            value = _head_sum(queries, weights, keys) * _scale(exponent)
        else:
            value = jnp.full((8, 128), -jnp.inf, jnp.float32)
        if store and s.new_scores is not None:
            tile = pl.ds(pl.multiple_of(row // 8 * 8, 8), 8)
            keep = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0) == row % 8
            s.new_scores[tile, :] = jnp.where(keep, value, s.new_scores[tile, :])

        @pl.when(global_page % self.group == self.owner)
        def new_token():
            local = global_page // self.group * tokens + position % tokens
            lane = jax.lax.broadcasted_iota(jnp.int32, value.shape, 1)
            if store:
                self._store(row, local // 128 * 128, jnp.where(lane == local % 128, value, -jnp.inf),
                            lane >= local % 128)

    def _score_earlier(self, row, queries, weights, dots: bool, store: bool):
        """Verify row ``row``'s earlier rows' tokens, in position order: each
        scored with the row's query from its key in ``new_value_ref`` and
        stored on its page's owner at its local token, over the stale entry
        the page loop left there, the rest of its 128 lanes cleared (the next
        token, if on the same lanes, rewrites its own)."""
        tokens = self.page_tokens

        @pl.loop(row - row % self.sequence_rows, row)
        def earlier(i):
            position = self.position_ref[i]
            global_page = position // tokens
            if dots:
                keys = jnp.broadcast_to(self.new_value_ref[i, 0:1, :], (128, INDEX_DIM))
                exponent = self.new_value_ref[i, 1:2, :].astype(jnp.float32).astype(jnp.int32)
                value = _head_sum(queries, weights, keys) * _scale(exponent)
            else:
                value = jnp.full((8, 128), -jnp.inf, jnp.float32)

            @pl.when(global_page % self.group == self.owner)
            def owned():
                local = global_page // self.group * tokens + position % tokens
                lane = jax.lax.broadcasted_iota(jnp.int32, value.shape, 1)
                if store:
                    self._store(row, local // 128 * 128, jnp.where(lane == local % 128, value, -jnp.inf),
                                lane >= local % 128)

    def _score_vrow(self, row, token, slot=None):
        """``(plane, virtual row)`` of batch row ``row``'s local tokens
        ``token ..`` (``token`` a multiple of 128) in the scores: every score
        store goes through it. With one part a row (``parts`` 1) the plane is
        ``token // 128`` and a verify sequence's rows are consecutive virtual
        rows (the one-tile store relies on both; the select's row order keeps
        a sequence's rows together)."""
        slot = self._slot(row) if slot is None else slot
        if self.select_rows < self.batch:  # a pass's slots: one select's virtual rows
            slot = slot % self.select_rows
        return token % self.part_tokens // 128, slot * self.parts + token // self.part_tokens

    def _one_tile(self) -> bool:
        """Whether a verify sequence's rows hold each 128 tokens' scores in one
        tile: rows in aligned groups of a divisor of eight, their parts on its
        sublanes (below eight rows a row's parts are ``8 / R`` apart)."""
        return (self.sequence_rows > 1 and 8 % self.sequence_rows == 0 and self.select_rows % self.sequence_rows == 0
                and self.sequence_rows * self.parts <= 8)

    def _store_tile(self, row, token, value, sublanes):
        """Write ``value``'s ``sublanes`` (traced) at the tile holding local
        tokens ``token ..`` of the sequence starting at batch row ``row``: one
        sublane-masked store, unmasked when they are the whole tile."""
        plane, vrow = self._score_vrow(row, token)
        base = pl.multiple_of(vrow // 8 * 8, 8)
        if len(sublanes) == 8:
            self.s.scores[plane, pl.ds(base, 8), :] = value
            return
        sub = jax.lax.broadcasted_iota(jnp.int32, value.shape, 0)
        keep = functools.reduce(jnp.logical_or, [sub == at for at in sublanes])
        pltpu.store(self.s.scores.at[plane, pl.ds(base, 8), :], value, mask=keep)

    def _store(self, row, token, value, lanes=None):
        """Write ``value`` (``[8, 128]``, every sublane equal) at batch row
        ``row``'s local tokens ``token .. token + 128`` (``token`` a multiple of
        128), only ``lanes`` if given: one masked store into its virtual row's
        tile."""
        self._store_at(*self._score_vrow(row, token), value, lanes)

    def _store_at(self, plane, vrow, value, lanes=None):
        """:meth:`_store` at the ``(plane, virtual row)`` of :meth:`_score_vrow`."""
        tile, sublane = mla_dcp.div_mod(vrow, 8)
        base = pl.multiple_of(tile * 8, 8)
        keep = jax.lax.broadcasted_iota(jnp.int32, value.shape, 0) == sublane
        if lanes is not None:
            keep = keep & lanes
        pltpu.store(self.s.scores.at[plane, pl.ds(base, 8), :], value, mask=keep)


def score_calls(scorer, rows: int, chunk: int):
    """Prime ``scorer`` and score its ``rows`` in calls of ``chunk`` rows: one
    call, or a rolled loop over several (one traced body), as the decode
    layer's chunked path calls it. Its attend path calls once per row group
    from a Python loop instead, so at B2 (two one-row groups) it traces two
    scorer bodies where this traces one."""
    scorer.prime()
    if rows == chunk:
        scorer.score(0, rows)
    else:
        @pl.loop(0, rows // chunk)
        def calls(c):
            scorer.score(c * chunk, chunk)


def score_rows(cache, table, positions, queries, weights, new_values, *, layer: int, page_tokens: int, group: int,
               owner: int, chunk: int, global_pages: bool = False, skip: tuple[str, ...] = (), scope: Any = None,
               order=None, interpret=None):
    """The scorer as a standalone call (tests): every row of the ``table``
    ``[rows, pages]`` (local, or global with ``global_pages``) at
    ``positions``, with the queries ``[rows, 32, 128]`` BF16, the
    lane-broadcast weights ``[rows, 32, 128]`` FP32 and the new tokens'
    encoded keys ``new_values`` ``[rows, 3, 128]`` BF16 in place, scored in
    calls of ``chunk`` rows as the decode layer makes them (a rolled loop over
    several): the scores (:func:`score_shape`). ``skip`` and ``scope`` as
    :class:`IndexScorer`'s; ``order``: ``dsa_select.sort_rows``'s ``[3, rows]``
    table (rows scored and stored in slot order); ``interpret``: Pallas TPU
    interpret mode."""
    rows, pages = table.shape
    if rows % chunk:
        raise ValueError("chunk must divide the rows")
    held = -(-pages // group) if global_pages else pages  # the most local pages any rank holds
    shapes = scratch_shapes(rows, held * page_tokens, page_tokens, False)

    def kernel(table_ref, position_ref, cache_ref, queries_ref, weights_ref, new_value_ref, order_ref, scores_ref,
               ring, *scoped):
        scratch = IndexScratch(cache_ref, None, ring, queries_ref, weights_ref, None, scores_ref, *scoped)
        scorer = IndexScorer(scratch, position_ref=position_ref, batch=rows, active=position_ref[0] >= 0,
                             table_ref=table_ref, pages=pages, layer=layer, page_tokens=page_tokens, group=group,
                             global_pages=global_pages, owner=owner, slots=3, uint8_packets=False,
                             new_value_ref=new_value_ref,
                             counts=[local_pages(position_ref[b], owner, page_tokens, group) for b in range(rows)],
                             skip=skip, scope=scope, order=None if order is None else order_ref)
        score_calls(scorer, rows, chunk)

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    order_table = np.zeros((3, max(rows, 8)), np.int32) if order is None else np.asarray(order, np.int32)
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(shapes["scores"][0], jnp.float32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM), vmem, vmem, vmem,
                      pl.BlockSpec(memory_space=pltpu.SMEM)],
            out_specs=vmem,
            scratch_shapes=(pltpu.VMEM(*shapes["ring"]), *scoped_scratch(rows, False, shapes["ring"][0][0])),
        ),
        interpret=interpret,
        name="k31_index_scores",
    )(jnp.asarray(table, jnp.int32).reshape(-1), positions, cache, queries, weights, new_values,
      jnp.asarray(order_table))
