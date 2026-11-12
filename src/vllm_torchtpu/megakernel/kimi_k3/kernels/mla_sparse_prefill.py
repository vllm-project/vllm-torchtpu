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
"""Kimi-K3.1's sparse MLA prefill attention in latent form (absorbed MQA):
each query row attends exactly its selected keys, gathered token by token.

A row's queries at ``H`` heads become ``q_nope W_UK^T`` and ``[q_rope | 0]``
(pre-scaled by ``SCALE_LOG2``; :func:`absorb_parts`). Its selection words
(bit ``c % 32`` of word ``c // 32`` over the ``[arena | window]`` columns,
``mla_flash_prefill_packed``'s ``select``) compact into its selected
columns (:func:`selected_columns`, or :func:`sparse_core_table_rows` on the
SparseCore), which name rows of one gather table (:func:`gather_table`):
the gathered FP8 prefix pages' tokens (an arena column finds its page by the
arena order's runs, :func:`token_rows`), the window's latents rounded to
FP8 as the pool stores them, then zero rows that every padded slot reads.
The SparseCore gathers each row's tokens, and :func:`mla_sparse_rows`
attends each row's heads over its keys in one softmax pass; ``W_UV`` then
maps the latent outputs to the heads' values (:func:`attend_rows`). Real
selections are scattered token by token (a row's 2048 keys touch about 860
of the 32-token chunks at 138K context), so the gather is per token.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_prefix_exchange

CHUNK = 32  # key columns per selection word
LANES = 640  # latent 512 | rope 64 | zero 64
LATENT = 512
USED = 576
PAGE_CHUNKS = 16  # chunks per 512-token FP8 page


def valid_words(segments, length, *, count: int, capacity: int, tokens: int, rows=None):
    """int32 ``[R, (capacity + tokens) / 32]``: every candidate of each row
    (``dsa_prefill.candidate_valid``'s rule, packed): a row of sequence ``s``
    below ``length`` keeps arena columns ``[base_s, base_s + cached_s)`` and
    window columns ``capacity + [offset_s, row]``. ``rows``: the window rows
    (``[R]``, default all). For windows whose rows all keep every candidate
    (the selection is skipped there)."""
    rows = (jnp.arange(tokens) if rows is None else rows).astype(jnp.int32)[:, None]
    first = jnp.full(rows.shape, capacity + tokens, jnp.int32)
    arena_lo = arena_hi = window_lo = window_hi = first
    for s in range(count):
        offset, end = segments[s], segments[s] + segments[count + s]
        base, cached = segments[3 * count + s], segments[4 * count + s]
        inside = (rows >= offset) & (rows < end) & (rows < length[0])
        arena_lo = jnp.where(inside, base, arena_lo)
        arena_hi = jnp.where(inside, base + cached, arena_hi)
        window_lo = jnp.where(inside, capacity + offset, window_lo)
        window_hi = jnp.where(inside, capacity + rows + 1, window_hi)
    start = jnp.arange((capacity + tokens) // CHUNK, dtype=jnp.int32)[None] * CHUNK

    def span(lo, hi):  # bits of [lo, hi) within each word
        a = jnp.clip(lo - start, 0, CHUNK)
        b = jnp.clip(hi - start, 0, CHUNK)

        def ones(n):
            return jnp.where(n >= CHUNK, -1, (jnp.int32(1) << jnp.minimum(n, CHUNK - 1)) - 1)

        return jnp.where(b > a, ones(b) & ~ones(a), 0)

    return span(arena_lo, arena_hi) | span(window_lo, window_hi)


def selection_words(select, dense, desc, length, *, count: int, capacity: int, tokens: int, transposed: bool,
                    rows=None):
    """The words the sparse attention reads: the selection's (``[R, W]``, or
    ``[W, R]`` with ``transposed``), or in a dense window (``dense[0]``
    nonzero: its rows all keep every candidate, and the selection was
    skipped) every candidate's (:func:`valid_words`) of the rows ``rows``
    (default all ``tokens``), padded to the selection's width."""

    def every(_):
        valid = jax.lax.bitcast_convert_type(
            valid_words(desc, length, count=count, capacity=capacity, tokens=tokens, rows=rows), select.dtype)
        width = select.shape[0] if transposed else select.shape[1]
        valid = jnp.pad(valid, ((0, 0), (0, width - valid.shape[1])))
        return valid.T if transposed else valid

    return jax.lax.cond(dense[0] > 0, every, lambda _: select, None)


def absorb_parts(query, key_value_up):
    """The absorbed queries' two parts from the heads' queries ``[R, H, 256]``
    (``mla_heads``' layout: nope 128, rope 64, zero 64; already scaled) and
    their up-projection ``[512, H * 256]`` (per head: W_UK 128 columns, then
    W_UV 128): ``q_nope W_UK^T`` in FP32 ``[R, H, 512]`` (unrounded, for a
    two-part BF16 split in the kernel) and ``[q_rope | 0]`` BF16 ``[R, H,
    128]``."""
    rows, heads, _ = query.shape
    w_uk = key_value_up.reshape(LATENT, heads, 256)[:, :, :128]
    nope = jnp.einsum("rhd,khd->rhk", query[:, :, :128], w_uk, preferred_element_type=jnp.float32)
    return nope, jnp.concatenate((query[:, :, 128:192], jnp.zeros((rows, heads, LANES - USED), jnp.bfloat16)), axis=2)


def selected_columns(select, *, topk: int = 2048, transposed: bool = False, capacity: int = 0, cached=None):
    """``(columns, counts)``: each row's selected columns in ascending order,
    int32 ``[R, topk]`` (zero past its count), and its count ``[R]``, from its
    selection words (``[R, W]``, or ``[W, R]`` with ``transposed``; at most
    ``topk`` bits per row). ``cached`` (with ``capacity``, the arena's
    columns): arena words at and above ``cached / 32`` are ignored (a
    selection kernel may leave them unwritten). Slot ``s`` of a row finds its
    word by a binary search over the words' running bit counts, then its bit
    by a binary search over the word's low-bit counts."""
    words = jax.lax.bitcast_convert_type(select, jnp.uint32)
    if transposed:
        words = words.T
    rows, width = words.shape
    if cached is not None:
        column = jnp.arange(width, dtype=jnp.int32)[None]
        live = (column >= capacity // CHUNK) | (column < (cached + CHUNK - 1) // CHUNK)
        words = jnp.where(live, words, jnp.uint32(0))
    counts = jax.lax.population_count(words).astype(jnp.int32)
    ends = jnp.cumsum(counts, axis=1)  # [R, W]: bits in words 0..w
    total = ends[:, -1]
    slot = jnp.arange(topk, dtype=jnp.int32)[None]
    lo = jnp.zeros((rows, topk), jnp.int32)
    hi = jnp.full((rows, topk), width - 1, jnp.int32)
    for _ in range(max(1, (width - 1).bit_length())):  # first word whose end exceeds the slot
        mid = (lo + hi) // 2
        below = jnp.take_along_axis(ends, mid, axis=1) <= slot
        lo, hi = jnp.where(below, mid + 1, lo), jnp.where(below, hi, mid)
    word = jnp.take_along_axis(words, lo, axis=1)
    rank = slot - (jnp.take_along_axis(ends, lo, axis=1) - jnp.take_along_axis(counts, lo, axis=1))
    bit = jnp.zeros((rows, topk), jnp.int32)
    for width_bits in (16, 8, 4, 2, 1):  # the rank-th set bit: narrow from the low end
        low = jax.lax.population_count(
            (word >> bit.astype(jnp.uint32)) & jnp.uint32((1 << width_bits) - 1)).astype(jnp.int32)
        step = low <= rank
        rank = jnp.where(step, rank - low, rank)
        bit = jnp.where(step, bit + width_bits, bit)
    live = slot < total[:, None]
    return jnp.where(live, lo * CHUNK + bit, 0), total


SC_LANES = 16  # a SparseCore vector
SPAN_BLOCK = 2048  # words per copy of a row's arena span into subcore VMEM


def token_rows(columns, order, *, capacity: int, runs: int):
    """Rows of :func:`gather_table`'s arena part for arena ``columns`` (below
    ``capacity``): column ``c`` is token ``c % 512`` of gathered page
    ``order[1 + c // 512]``. The arena order is a few runs of consecutive
    gathered pages (a sequence's pages on one rank), so each column finds
    its run by comparisons rather than a gather; an order of more than
    ``runs`` runs over its used pages takes the gather."""
    page = PAGE_CHUNKS * CHUNK
    pages = order.shape[0] - 1
    slots = order[1:]
    arena_page = jnp.minimum(columns, capacity - 1) // page
    first = jnp.concatenate((jnp.ones((1,), bool), slots[1:] != slots[:-1] + 1))
    used = jnp.sum(first & (jnp.arange(pages) < order[0]))

    def by_runs(arena_page):
        lo = jnp.nonzero(first, size=runs, fill_value=pages)[0].astype(jnp.int32)
        hi = jnp.concatenate((lo[1:], jnp.full((1,), pages, jnp.int32)))
        base = slots[jnp.minimum(lo, pages - 1)] - lo
        slot = jnp.zeros_like(arena_page)
        for k in range(runs):
            slot = jnp.where((arena_page >= lo[k]) & (arena_page < hi[k]), base[k] + arena_page, slot)
        return slot

    def by_gather(arena_page):
        return slots[arena_page]

    slot = jax.lax.cond(used <= runs, by_runs, by_gather, arena_page)
    return slot * page + columns % page


ZERO_ROWS = 32  # zero token rows after the window in the gather table: every padded slot reads them


def table_extra(tokens: int) -> int:
    """The spare rows a flat prefix arena needs after its pages
    (``gathered_prefix_pages(flat_extra=...)``): the window's ``tokens``,
    then :data:`ZERO_ROWS`."""
    return tokens + ZERO_ROWS


def gather_table(pages, window_latent):
    """``(table, window_base)``: FP8 ``[S * 512 + T + ZERO_ROWS, 640]`` token
    rows, the gathered FP8 pages' tokens (row ``s * 512 + t`` is token ``t``
    of page ``s``, the pages' own packing), the window's latents as FP8 (the
    pool writer's rounding), then :data:`ZERO_ROWS` zero rows (from row
    ``window_base + T``), and the window's first row. ``pages`` is ``[S,
    128, 4, 640]``, or already token rows ``[S * 512 + table_extra(T), 640]``
    (``gathered_prefix_pages(flat_extra=table_extra(T))``) whose last rows
    take the window and the zeros in place."""
    window = jnp.pad(window_latent, ((0, ZERO_ROWS), (0, LANES - window_latent.shape[1])))
    window = window.astype(jnp.float8_e4m3fn)
    if pages.ndim == 2:
        base = pages.shape[0] - window.shape[0]
        return jax.lax.dynamic_update_slice(pages, window, (base, 0)), base
    slots = pages.shape[0]
    arena = pages.reshape(slots * 512, LANES)
    return jnp.concatenate((arena, window), axis=0), slots * 512


def _row_kernel(count_ref, *refs):
    """``rows`` rows per step: each row's queries over its gathered keys
    ``[topk, 640]`` (FP8), its first ``count`` valid, in one softmax pass
    (``S = Q K^T``; the denominators from ones in lanes 576:). ``refs``: the
    queries ``q_nope W_UK^T`` FP32 ``[H, 512]`` and ``[q_rope | 0]`` ``[H,
    128]``, the keys, the output. The nope part goes in two BF16 parts (its
    rounding, then the FP32 remainder), so the scores lose no BF16 rounding of
    it. A row of no keys (``count`` zero: past the window's tokens) gives zeros
    without reading its keys, which the gather may leave unwritten."""
    keys_ref, out_ref = refs[-2:]
    step = pl.program_id(0)
    rows = out_ref.shape[0]
    topk = keys_ref.shape[0] // rows
    for r in range(rows):
        count = count_ref[step * rows + r]

        @pl.when(count == 0)
        def _(r=r):
            out_ref[r] = jnp.zeros(out_ref.shape[1:], out_ref.dtype)

        @pl.when(count > 0)
        def _(r=r, count=count):
            _attend_row(refs, r, count, topk)


def _attend_row(refs, r, count, topk):
    """:func:`_row_kernel`'s row ``r`` of its step: its first ``count`` keys."""
    keys_ref, out_ref = refs[-2:]
    contract = (((1,), (1,)), ((), ()))
    keys = keys_ref[pl.ds(r * topk, topk)].astype(jnp.bfloat16)
    lane = jax.lax.broadcasted_iota(jnp.int32, keys.shape, 1)
    keys = jnp.where(lane < USED, keys, jnp.ones((), keys.dtype))
    nope = refs[0][r]
    high = nope.astype(jnp.bfloat16)
    low = (nope - high.astype(jnp.float32)).astype(jnp.bfloat16)
    latent = keys[:, :LATENT]
    scores = (jax.lax.dot_general(high, latent, contract, preferred_element_type=jnp.float32)
              + jax.lax.dot_general(low, latent, contract, preferred_element_type=jnp.float32)
              + jax.lax.dot_general(refs[1][r], keys[:, LATENT:], contract,
                                    preferred_element_type=jnp.float32))
    valid = jax.lax.broadcasted_iota(jnp.int32, scores.shape, 1) < count
    scores = jnp.where(valid, scores, -jnp.inf)
    top = jnp.max(scores, axis=1, keepdims=True)
    top = jnp.where(top == -jnp.inf, 0.0, top)
    probabilities = jnp.exp2(scores - top).astype(jnp.bfloat16)
    weighted = jax.lax.dot_general(probabilities, keys, (((1,), (0,)), ((), ())),
                                   preferred_element_type=jnp.float32)  # [H, 640]
    denominator = weighted[:, USED:USED + 1]
    out_ref[r] = weighted[:, :LATENT] / jnp.where(denominator > 0, denominator, 1.0)


def mla_sparse_rows(query, keys, counts, *, rows: int = 2):
    """``[R, H, 512]`` FP32: each row's queries over its gathered keys (``[R
    topk, 640]`` FP8, the gather's rows as they come: row ``r``'s from ``r
    topk``, its first ``counts[r]`` valid). ``query``: the pair of
    :func:`absorb_parts`, absorbed and scaled (scored in two BF16 parts)."""
    total, heads, _ = query[0].shape
    topk = keys.shape[0] // total
    if total % rows:
        raise ValueError("rows must divide the query rows")
    specs = [pl.BlockSpec((rows, heads, part.shape[-1]), lambda i, *_: (i, 0, 0)) for part in query]
    return pl.pallas_call(
        _row_kernel,
        out_shape=jax.ShapeDtypeStruct((total, heads, LATENT), jnp.float32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(total // rows,),
            in_specs=[*specs, pl.BlockSpec((rows * topk, LANES), lambda i, *_: (i, 0))],
            out_specs=pl.BlockSpec((rows, heads, LATENT), lambda i, *_: (i, 0, 0)),
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",),
                                             vmem_limit_bytes=64 * 1024**2),
        name="kimi_mla_sparse_rows",
    )(counts.astype(jnp.int32), *query, keys)


def attend_rows(query, window_latent, key_value_up, pages, order, select, *, capacity: int, gather,
                runs: int = 64, transposed: bool = False, topk: int = 2048, rows: int = 2, compact: str = "xla",
                words_as_written: bool = False, spread_empty: bool = False, spans=None, compact_cost: bool = False,
                prefix=None):
    """Each row's attention over its selected tokens by per-row token gathers:
    ``[R, H, 128]`` BF16. ``gather(table, indices, end)`` gathers the FP8 table
    rows of ``indices[:end]`` (the SparseCore's ``ragged_gather_v2``; the rows
    past ``end`` may stay unwritten), up to the last row with keys, so the rows
    past the window's tokens (no keys) read nothing. Window keys are their FP8
    rounding (as the pool stores them). ``runs``: the most runs of the arena
    order (sequences times ranks). ``compact``: the column compaction, ``xla``
    (:func:`selected_columns`, :func:`token_rows`) or ``sparse_core``
    (:func:`sparse_core_table_rows`: no XLA gathers, which the SparseCore serves
    slowly when indices repeat). ``words_as_written``: ``select`` holds every
    word of its rows (no unwritten ones above the window's cached total), int32.
    ``spread_empty``: :func:`sparse_core_table_rows`', for rows without keys
    between rows with keys. ``spans``: :func:`row_spans`' of the rows.
    ``compact_cost``: the compaction states a cost, so the scheduler overlaps
    it with the page gather. ``prefix`` (``compact="sparse_core"``): ``pages``
    is an exchanged table (``dsa_prefix_exchange``, token rows with
    ``table_extra`` rows after them) and ``prefix`` its ``(need, rows)``."""
    count, heads, _ = query.shape
    if count % rows:
        raise ValueError("whole kernel steps must divide the rows")
    q = absorb_parts(query, key_value_up)
    cached = order[0] * PAGE_CHUNKS * CHUNK
    table, base = gather_table(pages, window_latent)
    zero = base + window_latent.shape[0]
    if compact == "sparse_core":
        if words_as_written:
            words = select.T if transposed else select
        else:
            words = jax.lax.bitcast_convert_type(select, jnp.uint32)
            words = words.T if transposed else words
            column = jnp.arange(words.shape[1], dtype=jnp.int32)[None]
            live = (column >= capacity // CHUNK) | (column < (cached + CHUNK - 1) // CHUNK)
            words = jnp.where(live, words, jnp.uint32(0))
        counts = jnp.minimum(jnp.sum(jax.lax.population_count(words), axis=1).astype(jnp.int32), topk)
        index = sparse_core_table_rows(words, order, capacity=capacity, base=base, zero=zero, tile=topk,
                                       spread_empty=spread_empty, spans=spans,
                                       cost=compact_cost, prefix=prefix)[0].reshape(count, topk)
    else:
        columns, counts = selected_columns(select, topk=topk, transposed=transposed, capacity=capacity,
                                           cached=cached)
        index = jnp.where(columns < capacity, token_rows(columns, order, capacity=capacity, runs=runs),
                          base + columns - capacity)
        # A row's slots past its count read zero rows: their probabilities are zero, and the arena row a padded
        # column would name may be unwritten (stale bytes, NaN codes) where 0 x NaN is NaN in P V. They take the
        # zero rows in turn: the SparseCore serializes repeated reads of one row (about 37 ns each).
        slot = jnp.arange(topk, dtype=jnp.int32)[None]
        index = jnp.where(slot < counts[:, None], index, zero + slot % ZERO_ROWS)
    live = jnp.max(jnp.where(counts > 0, jnp.arange(1, count + 1, dtype=jnp.int32), 0))
    keys = gather(table, index.reshape(-1), live * topk)
    out = mla_sparse_rows(q, keys, counts, rows=rows)
    w_uv = key_value_up.reshape(LATENT, heads, 256)[:, :, 128:].astype(jnp.float32)
    attended = jnp.einsum("rhd,dhv->rhv", out, w_uv, precision=jax.lax.Precision.HIGHEST,
                          preferred_element_type=jnp.float32)
    return attended.astype(jnp.bfloat16)


def _table_rows_kernel(*refs, blocks: int, width: int, tile: int, capacity: int, base: int, zero: int,
                       workers: int, subcores: int, spread_empty: bool, span_block: int = 0, prefix: bool = False):
    """:func:`sparse_core_table_rows` on one vector subcore: whole rows; a
    row's words into VMEM, every set bit's gather-table row appended (lowest
    set bit first, so a wave of 16 words takes as many steps as its fullest
    word has bits; an arena column's page slot from the arena order in VMEM),
    padded with the zero rows in turn to one tile and written from the row's
    offset. ``spread_empty``: a row of no bits reads distinct table rows
    instead (its keys are never used, and repeated reads of the zero rows are
    the SparseCore's slow path). ``span_block`` (with a spans operand after the
    offsets): only the row's arena waves ``[lo, hi)`` and the window words are
    read and scanned, in copies of this many words. ``prefix``: the slots
    operand is the table's need words then its row prefixes (``dsa_prefix_exchange``), and
    an arena column ``c`` is table row ``prefix[c // 32] + popcount(need[c //
    32] & ((1 << c % 32) - 1))``."""
    if span_block:
        words_hbm, offsets_hbm, spans_hbm, slots_hbm, out_hbm, words_vmem, slots_vmem, out_vmem, scalar_vmem = refs
    else:
        words_hbm, offsets_hbm, slots_hbm, out_hbm, words_vmem, slots_vmem, out_vmem, scalar_vmem = refs
    arena_words = capacity // CHUNK
    worker = jax.lax.axis_index("core") * subcores + jax.lax.axis_index("subcore")
    lane = jax.lax.iota(jnp.int32, SC_LANES)
    page = PAGE_CHUNKS * CHUNK
    pltpu.sync_copy(slots_hbm, slots_vmem)

    @pl.loop(0, (blocks + workers - 1) // workers)
    def wave(w):
        b = w * workers + worker

        @pl.when(b < blocks)
        def one():
            pltpu.sync_copy(offsets_hbm.at[pl.ds(b * SC_LANES, SC_LANES)], scalar_vmem)
            offset = scalar_vmem[...][0]
            if span_block:
                pltpu.sync_copy(spans_hbm.at[pl.ds(b * SC_LANES, SC_LANES)], scalar_vmem)
                span = scalar_vmem[...]
                lo, hi = span[0], span[1]

                @pl.loop(0, ((hi - lo) * SC_LANES + span_block - 1) // span_block)
                def load(k):  # whole copies, the last one moved back to end within the row
                    start = pl.multiple_of(jnp.minimum(lo * SC_LANES + k * span_block, width - span_block), SC_LANES)
                    pltpu.sync_copy(words_hbm.at[pl.ds(b * width + start, span_block)],
                                    words_vmem.at[pl.ds(start, span_block)])

                pltpu.sync_copy(words_hbm.at[pl.ds(b * width + arena_words, width - arena_words)],
                                words_vmem.at[pl.ds(arena_words, width - arena_words)])
            else:
                pltpu.sync_copy(words_hbm.at[pl.ds(b * width, width)], words_vmem)

            def chunk(i, count):
                first = (i * SC_LANES + lane) * CHUNK

                def more(state):
                    return plsc.all_reduce_population_count(state[0] != 0)[0] > 0

                def take(state):
                    word, count = state
                    live = word != 0
                    low = word & -word
                    bit = jnp.zeros_like(word)
                    for shift, mask in ((1, -0x55555556), (2, -0x33333334), (4, -0x0F0F0F10), (8, -0x00FF0100),
                                        (16, -0x00010000)):  # 0xAAAAAAAA, 0xCCCCCCCC, 0xF0F0F0F0, 0xFF00FF00, 0xFFFF0000
                        bit = bit | jnp.where((low & mask) != 0, shift, 0)
                    column = first + bit
                    arena = column < capacity
                    if prefix:
                        at = jnp.where(arena, column // CHUNK, 0)
                        need = plsc.load_gather(slots_vmem, [at], mask=live & arena)
                        start = plsc.load_gather(slots_vmem, [at + slots_vmem.shape[0] // 2], mask=live & arena)
                        slot_row = start + dsa_prefix_exchange.popcount(need & (low - 1))
                    else:
                        slot = plsc.load_gather(slots_vmem, [jnp.where(arena, column // page, 0)],
                                                mask=live & arena)
                        slot_row = slot * page + column % page
                    row = jnp.where(arena, slot_row, base + column - capacity)
                    plsc.store_compressed(out_vmem.at[pl.ds(count, SC_LANES)], row, mask=live)
                    return word & (word - 1), count + plsc.all_reduce_population_count(live)[0]

                return jax.lax.while_loop(more, take, (words_vmem[pl.ds(i * SC_LANES, SC_LANES)], count))[1]

            if span_block:
                count = jax.lax.fori_loop(lo, hi, chunk, jnp.int32(0))
                count = jax.lax.fori_loop(arena_words // SC_LANES, width // SC_LANES, chunk, count)
            else:
                count = jax.lax.fori_loop(0, width // SC_LANES, chunk, jnp.int32(0))
            padded = jnp.int32(tile)

            @pl.loop(count // SC_LANES, padded // SC_LANES)
            def fill(k):
                at = pl.ds(k * SC_LANES, SC_LANES)
                position = k * SC_LANES + lane
                filler = zero + position % ZERO_ROWS
                if spread_empty:
                    filler = jnp.where(count > 0, filler, position)
                out_vmem[at] = jnp.where(position >= count, filler, out_vmem[at])

            @pl.loop(0, padded // tile)
            def flush(t):
                pltpu.sync_copy(out_vmem.at[pl.ds(t * tile, tile)], out_hbm.at[pl.ds(offset + t * tile, tile)])


def row_spans(segments, length, rows, *, count: int):
    """``[R, 2]`` int32: the arena waves (16 words) of each window row's
    sequence's cached tokens (``valid_words``' rule: no other arena word of the
    row holds a bit); ``[0, 0]`` for a row past the window's tokens. ``rows``
    ``[R]``: the window rows."""
    rows = rows.astype(jnp.int32)
    lo = hi = jnp.zeros(rows.shape, jnp.int32)
    wave = CHUNK * SC_LANES
    for s in range(count):
        offset, end = segments[s], segments[s] + segments[count + s]
        base, cached = segments[3 * count + s], segments[4 * count + s]
        inside = (rows >= offset) & (rows < end) & (rows < length[0])
        lo = jnp.where(inside, base // wave, lo)
        hi = jnp.where(inside, (base + cached + wave - 1) // wave, hi)
    return jnp.stack((lo, hi), axis=1)


# The compaction's stated bytes per word read: the scheduler's model must rank it above the page gather it overlaps.
COMPACT_COST_SCALE = 64


def sparse_core_table_rows(words, order, *, capacity: int, base: int, zero: int, tile: int,
                           spread_empty: bool = False, spans=None, cost: bool = False, prefix=None):
    """Gather-table rows (:func:`gather_table`) of each row's selected columns
    (``words`` ``[B, W]``, ``W`` a multiple of 16, at most ``tile`` bits per
    row) on the SparseCores, without XLA gathers: ``(rows [B * tile], offsets
    [B], tiles [B], total)``, row ``b``'s in one tile from ``b * tile`` in an
    unspecified order, padded with the :data:`ZERO_ROWS` zero rows from
    ``zero`` in turn, an arena column ``c`` at row ``order[1 + c // 512] * 512
    + c % 512`` and a window column at ``base + c - capacity``. ``spread_empty``:
    see :func:`_table_rows_kernel`. ``spans`` (:func:`row_spans`): the arena
    waves read per row, outside of which its arena words must be zero (default:
    all). ``cost``: the call states a cost estimate. ``prefix``: ``(need,
    rows)`` of an exchanged table (``dsa_prefix_exchange.plan``) in place of
    ``order``'s pages."""
    words = jnp.pad(words, ((0, 0), (0, -words.shape[1] % SC_LANES)))
    blocks, width = words.shape
    span_block = 0
    if spans is not None:
        if capacity // CHUNK % SC_LANES or capacity // CHUNK >= width:
            raise ValueError("the arena words must be whole waves before the window's")
        span_block = min(SPAN_BLOCK, capacity // CHUNK)
    tiles = jnp.ones((blocks,), jnp.int32)
    ends = jnp.cumsum(tiles) * tile
    offsets = ends - tiles * tile
    pages = capacity // (PAGE_CHUNKS * CHUNK)
    if prefix is None:
        slots = jnp.pad(order[1:1 + pages].astype(jnp.int32), (0, -pages % SC_LANES))
    else:
        slots = jnp.concatenate(prefix).astype(jnp.int32)
    info = pltpu.get_tpu_info().sparse_core
    mesh = plsc.VectorSubcoreMesh(num_cores=info.num_cores, num_subcores=info.num_subcores,
                                  core_axis_name="core", subcore_axis_name="subcore")
    rows = pl.kernel(
        functools.partial(_table_rows_kernel, blocks=blocks, width=width, tile=tile, capacity=capacity,
                          base=base, zero=zero, workers=info.num_cores * info.num_subcores,
                          subcores=info.num_subcores, spread_empty=spread_empty, span_block=span_block,
                          prefix=prefix is not None),
        out_type=jax.ShapeDtypeStruct((blocks * tile,), jnp.int32),
        compiler_params=pltpu.CompilerParams(disable_bounds_checks=True, needs_layout_passes=False),
        scratch_types=(pltpu.VMEM((width,), jnp.int32), pltpu.VMEM((slots.shape[0],), jnp.int32),
                       pltpu.VMEM((tile + SC_LANES,), jnp.int32), pltpu.VMEM((SC_LANES,), jnp.int32)),
        mesh=mesh,
        cost_estimate=(pl.CostEstimate(flops=0, transcendentals=0,
                                       bytes_accessed=COMPACT_COST_SCALE * blocks * width * 4) if cost else None),
        name="kimi_sparse_table_rows",
    )(jax.lax.bitcast_convert_type(words, jnp.int32).reshape(-1), jnp.repeat(offsets, SC_LANES),
      *(() if spans is None else (jnp.pad(spans, ((0, 0), (0, SC_LANES - 2))).reshape(-1),)), slots)
    return rows, offsets, tiles, ends[-1]
