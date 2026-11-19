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
rank-select over the plane's 32 flags gives its sublane row.
"""

from __future__ import annotations

import dataclasses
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
                "dsa gather semaphores")
CODE_BITS = 16  # a list word's code field; its token bits above
# Resolved lists (:func:`resolved`): a word's pool row, ``block << 7 | sublane row`` (blocks below 2**17), then
# the token bits.
ROW_BITS = 24


def resolved(batch: int, sequence_rows: int) -> bool:
    """Whether a call of ``batch`` (group) rows lists pool rows instead of local pages
    (``KernelConfig.dsa_gather_resolved_shapes``, attention DP2)."""
    dp = _config().attention_dp
    return dp == 2 and (batch * dp // sequence_rows, sequence_rows) in _config().dsa_gather_resolved_shapes


def capacity(sequence_rows: int = 1) -> int:
    """A list's most sublane rows: a row's, or a verify sequence's union."""
    return _config().dsa_gather_verify_capacity if sequence_rows > 1 else CAPACITY


def scoped_scratch(slots: int, sequence_rows: int = 1) -> tuple:
    """The lists of ``slots`` virtual rows (whole 8-row tiles): VMEM words
    ``[slots, capacity]``, counts ``[slots, 128]`` (lane-broadcast), their
    SMEM copies for the DMA issue and the copies' semaphore."""
    slots = -(-slots // SUBLANES) * SUBLANES
    size = capacity(sequence_rows)
    return (pltpu.VMEM((slots, size), jnp.int32),
            pltpu.VMEM((slots, LANES), jnp.int32), pltpu.SMEM((slots, size), jnp.int32),
            pltpu.SMEM((slots, LANES), jnp.int32), pltpu.SemaphoreType.DMA((1,)))


@dataclasses.dataclass(frozen=True)
class GatherScratch:
    codes: Any
    counts: Any
    smem_codes: Any
    smem_counts: Any
    semaphores: Any

    @classmethod
    def of(cls, refs):
        return cls(*refs)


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


def compact(selection, scratch: GatherScratch, offset: int, sequence_rows: int = 1, block_of=None) -> None:
    """``selection``'s lists into virtual rows ``offset ..`` of ``scratch``
    (``offset`` a multiple of 8; one part a row, or two in one 8-row block:
    row ``r``'s list on slot ``r``, its first half then its second). With ``sequence_rows`` 4
    (a verify sequence's rows on 4 aligned slots) every row of a sequence
    lists the union of their selections, with its own token masks. ``block_of(row, page)``
    (a traced scalar): resolved lists, each word naming the pool row ``block_of(row, local page) << 7 |
    sublane row`` below its token bits at ``ROW_BITS`` (one part a row)."""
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
    rows = pl.ds(offset, selection.vrows)
    copies = [pltpu.make_async_copy(scratch.codes.at[rows], scratch.smem_codes.at[rows], scratch.semaphores.at[0]),
              pltpu.make_async_copy(scratch.counts.at[rows], scratch.smem_counts.at[rows], scratch.semaphores.at[0])]
    for copy in copies:
        copy.start()
    for copy in copies:
        copy.wait()


def token_lanes(bits):
    """``[1, 4 n]`` 0/1 int32 of the ``[1, n]`` 4-bit token masks ``bits``
    (lane ``4 i + k``: bit ``k`` of ``bits[i]``): an MXU spread of each bit
    plane to lanes ``4 i``, then plane ``k`` rolled by ``k`` lanes."""
    n = bits.shape[1]
    planes = jnp.concatenate([(jax.lax.shift_right_logical(bits, k) & 1) for k in range(4)]
                             + [jnp.zeros((4, n), jnp.int32)], axis=0)
    row = jax.lax.broadcasted_iota(jnp.int32, (n, 4 * n), 0)
    col = jax.lax.broadcasted_iota(jnp.int32, (n, 4 * n), 1)
    spread = jnp.where(col == 4 * row, 1.0, 0.0).astype(jnp.bfloat16)
    lanes = jax.lax.dot(planes.astype(jnp.bfloat16), spread, preferred_element_type=jnp.float32)
    lanes = pltpu.roll(lanes, 0, 1, stride=1, stride_axis=0)
    return jnp.sum(lanes[:4], axis=0, keepdims=True).astype(jnp.int32)
