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


TILE_ROWS = 8  # query rows per tile of the query projection's output
STEP_ROWS = 8  # query rows per step of the stage's attention kernel (divides TILE_ROWS)


def absorb_parts_tiles(query, key_value_up):
    """:func:`absorb_parts` in the layouts their producers write, for
    :func:`mla_sparse_rows`' ``tiles``: ``q_nope W_UK^T`` head-major FP32 ``[H,
    R, 512]`` (the product's batch-major output) and ``[q_rope | 0]`` FP32 ``[R
    / 8, H, 8, 128]`` (the query projection's ``[R, H * 256]`` 8-row tiles in
    their order). The same values."""
    rows, heads, _ = query.shape
    w_uk = key_value_up.reshape(LATENT, heads, 256)[:, :, :128]
    tiles = query.reshape(rows // TILE_ROWS, TILE_ROWS, heads, 256)
    nope = jnp.einsum("abhd,khd->habk", tiles[..., :128], w_uk, preferred_element_type=jnp.float32)
    rope = jnp.concatenate(
        (tiles[..., 128:192], jnp.zeros((rows // TILE_ROWS, TILE_ROWS, heads, LANES - USED), jnp.bfloat16)), axis=3)
    return nope.reshape(heads, rows, LATENT), rope.astype(jnp.float32).transpose(0, 2, 1, 3)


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


def window_rows(window_latent):
    """FP8 ``[T + ZERO_ROWS, 640]``: the window's latents as FP8 (the pool
    writer's rounding), zero past lane 576, then :data:`ZERO_ROWS` zero rows."""
    window = jnp.pad(window_latent, ((0, ZERO_ROWS), (0, LANES - window_latent.shape[1])))
    return window.astype(jnp.float8_e4m3fn)


def gather_table(pages, window_latent):
    """``(table, window_base)``: FP8 ``[S * 512 + T + ZERO_ROWS, 640]`` token
    rows, the gathered FP8 pages' tokens (row ``s * 512 + t`` is token ``t``
    of page ``s``, the pages' own packing), the window's latents as FP8 (the
    pool writer's rounding), then :data:`ZERO_ROWS` zero rows (from row
    ``window_base + T``), and the window's first row. ``pages`` is ``[S,
    128, 4, 640]``, or already token rows ``[S * 512 + table_extra(T), 640]``
    (``gathered_prefix_pages(flat_extra=table_extra(T))``) whose last rows
    take the window and the zeros in place."""
    window = window_rows(window_latent)
    if pages.ndim == 2:
        base = pages.shape[0] - window.shape[0]
        return jax.lax.dynamic_update_slice(pages, window, (base, 0)), base
    slots = pages.shape[0]
    arena = pages.reshape(slots * 512, LANES)
    return jnp.concatenate((arena, window), axis=0), slots * 512


PLANES = LANES // 128  # 128-lane planes of a key row


def _row_kernel(count_ref, *refs):
    """``rows`` rows per step: each row's queries over its gathered keys
    ``[topk, 640]`` (FP8: the row gather's rows, or :func:`token_keys`' five
    int32 ``[topk / 4, 128]`` byte planes, each bitcast to 128 FP8 lanes), its
    first ``count`` valid, in one softmax pass (``S = Q K^T``; the denominators
    from ones in lanes 576:). ``refs``: the queries ``q_nope W_UK^T`` FP32
    ``[H, 512]`` and ``[q_rope | 0]`` ``[H, 128]``, the keys, the output. The
    nope part goes in two BF16 parts (its rounding, then the FP32 remainder),
    so the scores lose no BF16 rounding of it. A row of no keys (``count``
    zero: past the window's tokens) gives zeros (:func:`_attend_step`)."""
    keys_ref, out_ref = refs[-2:]
    step = pl.program_id(0)
    rows = out_ref.shape[0]
    topk = keys_ref.shape[0] // rows if len(keys_ref.shape) == 2 else keys_ref.shape[2] * 4
    _attend_step(refs, [count_ref[step * rows + r] for r in range(rows)], topk)


def _row_tiles_kernel(count_ref, nope_ref, rope_ref, keys_ref, out_ref, nope_rows, rope_rows):
    """:func:`_row_kernel` over :func:`absorb_parts_tiles`' queries of the
    step's 8-row tile (``8 / rows`` steps a tile): the head-major ``q_nope
    W_UK^T`` ``[H, 8, 512]`` and ``[q_rope | 0]`` ``[1, H, 8, 128]`` (FP32),
    which the tile's first step lays out by row into ``nope_rows`` and
    ``rope_rows`` ``[8, H, *]`` (the values of :func:`absorb_parts`)."""
    tile, part = pl.program_id(0), pl.program_id(1)
    rows = out_ref.shape[0]

    def lay_out():
        for b in range(TILE_ROWS):
            nope_rows[b] = nope_ref[:, b, :]
            rope_rows[b] = rope_ref[0, :, b, :]

    if rows < TILE_ROWS:
        pl.when(part == 0)(lay_out)
    topk = keys_ref.shape[0] // rows if len(keys_ref.shape) == 2 else keys_ref.shape[2] * 4
    refs = (nope_rows, rope_rows, keys_ref, out_ref)
    first = part * rows
    # A step of the whole tile lays it out in its attended region, under the first row's key latches.
    _attend_step(refs, [count_ref[tile * TILE_ROWS + first + r] for r in range(rows)], topk,
                 query=lambda r: (nope_rows[first + r], rope_rows[first + r].astype(jnp.bfloat16)),
                 prologue=lay_out if rows == TILE_ROWS else None)


def _attend_step(refs, counts, topk, query=None, prologue=None):
    """The step's rows (``counts`` their key counts) in one ``pl.when`` region, so that the scheduler
    overlaps a row's softmax and P V with the next row's key latches. A row of no keys gives zeros
    (its keys, which the gather may leave unwritten, are attended but unused); a step of no keys is
    skipped. ``query(r)``: row ``r``'s two query parts, else ``refs``' first two at ``r``.
    ``prologue()``: run first in the region."""
    out_ref = refs[-1]
    live = functools.reduce(jnp.logical_or, [count > 0 for count in counts])

    @pl.when(jnp.logical_not(live))
    def _():
        out_ref[...] = jnp.zeros(out_ref.shape, out_ref.dtype)

    @pl.when(live)
    def _():
        if prologue is not None:
            prologue()

        def scores(r):
            return _row_scores(refs, r, topk, query=None if query is None else functools.partial(query, r))

        ahead = scores(0)
        for r, count in enumerate(counts):
            # The next row's score latches reach the MXU before this row's softmax, so they hide it.
            this, ahead = ahead, scores(r + 1) if r + 1 < len(counts) else None
            _row_output(refs, r, count, topk, this)


def _ones_past_used(rope, axis: int):
    """The rope plane's lanes ``[USED, LANES)`` (along ``axis``) as ones: P V's denominators."""
    lane = jax.lax.broadcasted_iota(jnp.int32, rope.shape, axis)
    return jnp.where(lane < USED - LATENT, rope, jnp.ones((), rope.dtype))


def _row_planes(keys_ref, r, topk):
    """Row ``r``'s keys as their five FP8 ``[topk, 128]`` planes."""
    if len(keys_ref.shape) == 2:
        row_keys = keys_ref[pl.ds(r * topk, topk)]
        return [row_keys[:, 128 * p:128 * (p + 1)] for p in range(PLANES)]
    return [pltpu.bitcast(keys_ref[r, p], jnp.float8_e4m3fn) for p in range(PLANES)]


def _row_scores(refs, r, topk, query=None):
    """:func:`_row_kernel`'s row ``r`` of its step: its scores ``[H, topk]`` FP32.
    ``query``: the row's two query parts, else ``refs``' first two at ``r``."""
    contract = (((1,), (0,)), ((), ()))
    planes = _row_planes(refs[-2], r, topk)
    # The scores latch keys^T as plain MXU weights (twice the rate of a transposing latch), transposed as FP8.
    keys_t = jnp.concatenate([*(plane.T.astype(jnp.bfloat16) for plane in planes[:-1]),
                              _ones_past_used(planes[-1].T.astype(jnp.bfloat16), axis=0)], axis=0)
    nope, rope = (refs[0][r], None) if query is None else query()
    high = nope.astype(jnp.bfloat16)
    low = (nope - high.astype(jnp.float32)).astype(jnp.bfloat16)
    latent = keys_t[:LATENT]
    return (jax.lax.dot_general(high, latent, contract, preferred_element_type=jnp.float32)
            + jax.lax.dot_general(low, latent, contract, preferred_element_type=jnp.float32)
            + jax.lax.dot_general(refs[1][r] if rope is None else rope, keys_t[LATENT:], contract,
                                  preferred_element_type=jnp.float32))


def _row_output(refs, r, count, topk, scores):
    """Row ``r``'s output from its :func:`_row_scores`: the softmax over its first ``count`` keys, and P V."""
    out_ref = refs[-1]
    planes = _row_planes(refs[-2], r, topk)
    keys = jnp.concatenate([*(plane.astype(jnp.bfloat16) for plane in planes[:-1]),
                            _ones_past_used(planes[-1].astype(jnp.bfloat16), axis=1)], axis=1)
    valid = jax.lax.broadcasted_iota(jnp.int32, scores.shape, 1) < count
    scores = jnp.where(valid, scores, -jnp.inf)
    top = jnp.max(scores, axis=1, keepdims=True)
    top = jnp.where(top == -jnp.inf, 0.0, top)
    probabilities = jnp.exp2(scores - top).astype(jnp.bfloat16)
    weighted = jax.lax.dot_general(probabilities, keys, (((1,), (0,)), ((), ())),
                                   preferred_element_type=jnp.float32)  # [H, 640]
    denominator = weighted[:, USED:USED + 1]
    out_ref[r] = jnp.where(count > 0, weighted[:, :LATENT] / jnp.where(denominator > 0, denominator, 1.0), 0.0)


def mla_sparse_rows(query, keys, counts, *, rows: int = 2, tiles: bool = False):
    """``[R, H, 512]`` FP32: each row's queries over its gathered keys (``[R
    topk, 640]`` FP8, the gather's rows as they come: row ``r``'s from ``r
    topk``, its first ``counts[r]`` valid; or int32 ``[R, 5, topk / 4, 128]``,
    :func:`token_keys`' planes, each a free bitcast of the FP8 keys' 128 lanes).
    ``query``: the pair of :func:`absorb_parts`, absorbed and scaled (scored in
    two BF16 parts); with ``tiles``, of :func:`absorb_parts_tiles`."""
    if tiles:
        return _mla_sparse_rows_tiles(query, keys, counts, rows=rows)
    total, heads, _ = query[0].shape
    if total % rows:
        raise ValueError("rows must divide the query rows")
    specs = [pl.BlockSpec((rows, heads, part.shape[-1]), lambda i, *_: (i, 0, 0)) for part in query]
    if keys.ndim == 2:
        keys_spec = pl.BlockSpec((rows * (keys.shape[0] // total), LANES), lambda i, *_: (i, 0))
    else:
        keys_spec = pl.BlockSpec((rows, *keys.shape[1:]), lambda i, *_: (i, 0, 0, 0))
    return pl.pallas_call(
        _row_kernel,
        out_shape=jax.ShapeDtypeStruct((total, heads, LATENT), jnp.float32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(total // rows,),
            in_specs=[*specs, keys_spec],
            out_specs=pl.BlockSpec((rows, heads, LATENT), lambda i, *_: (i, 0, 0)),
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",),
                                             vmem_limit_bytes=64 * 1024**2),
        name="kimi_mla_sparse_rows",
    )(counts.astype(jnp.int32), *query, keys)


def _mla_sparse_rows_tiles(query, keys, counts, *, rows: int):
    """:func:`mla_sparse_rows` over :func:`absorb_parts_tiles`' queries: a grid
    of 8-row tiles by their ``8 / rows`` steps; a tile's queries load once."""
    heads, total, _ = query[0].shape
    if TILE_ROWS % rows or total % TILE_ROWS:
        raise ValueError("rows must divide the query tiles")
    parts = TILE_ROWS // rows
    specs = [pl.BlockSpec((heads, TILE_ROWS, LATENT), lambda i, j, *_: (0, i, 0)),
             pl.BlockSpec((1, heads, TILE_ROWS, query[1].shape[-1]), lambda i, j, *_: (i, 0, 0, 0))]
    if keys.ndim == 2:
        keys_spec = pl.BlockSpec((rows * (keys.shape[0] // total), LANES), lambda i, j, *_: (i * parts + j, 0))
    else:
        keys_spec = pl.BlockSpec((rows, *keys.shape[1:]), lambda i, j, *_: (i * parts + j, 0, 0, 0))
    return pl.pallas_call(
        _row_tiles_kernel,
        out_shape=jax.ShapeDtypeStruct((total, heads, LATENT), jnp.float32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(total // TILE_ROWS, parts),
            in_specs=[*specs, keys_spec],
            out_specs=pl.BlockSpec((rows, heads, LATENT), lambda i, j, *_: (i * parts + j, 0, 0)),
            scratch_shapes=[pltpu.VMEM((TILE_ROWS, heads, LATENT), jnp.float32),
                            pltpu.VMEM((TILE_ROWS, heads, query[1].shape[-1]), jnp.float32)],
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary", "arbitrary"),
                                             vmem_limit_bytes=64 * 1024**2),
        name="kimi_mla_sparse_rows",
    )(counts.astype(jnp.int32), *query, keys)


ROPE_PLANE = (USED - LATENT) // 4  # rope lanes per byte plane
TOKEN_BLOCK = 512  # table rows per copy of the token table's writer
TOKEN_STREAMS = 4  # the token gather's index chunks of 16 in flight


def _delta_swap(x, y, shift: int, mask: int):
    t = (jax.lax.shift_right_logical(x, shift) ^ y) & mask
    return x ^ (t << shift), y ^ t


def _byte_planes(words):
    """The 4 x 4 byte transpose of four int32 arrays: byte ``k`` of output
    ``b`` is byte ``b`` of input ``k``."""
    d0, d1, d2, d3 = words
    d0, d2 = _delta_swap(d0, d2, 16, 0xFFFF)
    d1, d3 = _delta_swap(d1, d3, 16, 0xFFFF)
    d0, d1 = _delta_swap(d0, d1, 8, 0x00FF00FF)
    d2, d3 = _delta_swap(d2, d3, 8, 0x00FF00FF)
    return d0, d1, d2, d3


def _token_rows_kernel(used_ref, table_hbm, window_hbm, latent_hbm, rope_hbm, inp, latent, rope, sems, *,
                       block: int, base: int, window_block: int):
    """:func:`token_rows_table`: copies of ``block`` FP8 rows into VMEM, each
    word row's four tokens byte-transposed into their latent rows and rope
    units, written back while the next copy is in flight; the table's rows
    ``[0, used)``, then the window's (its last copy moved back to end at the
    window's end)."""

    def relayout(slot, rows):
        quarter = rows // 4

        def words(lane):
            return pltpu.bitcast(inp[slot, pl.ds(0, rows), pl.ds(lane, 128)], jnp.int32)

        planes = _byte_planes([words(128 * b) for b in range(4)])
        for k in range(4):
            latent[slot, pl.ds(k, quarter, stride=4), :] = planes[k]
        tail = words(LATENT)
        ropes = _byte_planes([tail if b == 0 else pltpu.roll(tail, 128 - ROPE_PLANE * b, 1) for b in range(4)])
        lane = jax.lax.broadcasted_iota(jnp.int32, tail.shape, 1) // ROPE_PLANE
        units = ropes[0]
        for k in range(1, 4):
            units = jnp.where(lane == k, pltpu.roll(ropes[k], ROPE_PLANE * k, 1), units)
        rope[slot, pl.ds(0, quarter)] = units

    def run(source, count, start, dest, rows):
        quarter = rows // 4

        def read(q, slot):
            return pltpu.make_async_copy(source.at[pl.ds(start(q), rows)], inp.at[slot, pl.ds(0, rows)],
                                         sems.at[0, slot])

        def write(q, slot):
            at = dest(q)
            return (pltpu.make_async_copy(latent.at[slot, pl.ds(0, rows)], latent_hbm.at[pl.ds(at, rows)],
                                          sems.at[1, slot]),
                    pltpu.make_async_copy(rope.at[slot, pl.ds(0, quarter)],
                                          rope_hbm.at[pl.ds(pl.multiple_of(at // 4, 8), quarter)],
                                          sems.at[2, slot]))

        @pl.when(count > 0)
        def _():
            read(0, 0).start()

        @pl.loop(0, count)
        def _(q):
            slot = q % 2
            read(q, slot).wait()

            @pl.when(q + 1 < count)
            def _():
                read(q + 1, 1 - slot).start()

            @pl.when(q >= 2)
            def _():
                for copy in write(q - 2, slot):
                    copy.wait()

            relayout(slot, rows)
            for copy in write(q, slot):
                copy.start()

        @pl.when(count >= 2)
        def _():
            for copy in write(count - 2, count % 2):
                copy.wait()

        @pl.when(count >= 1)
        def _():
            for copy in write(count - 1, (count - 1) % 2):
                copy.wait()

    def table_row(q):
        return pl.multiple_of(q * block, block)

    run(table_hbm, (used_ref[0] + block - 1) // block, table_row, table_row, block)
    window = window_hbm.shape[0]

    def window_row(q):
        return pl.multiple_of(jnp.minimum(q * window_block, window - window_block), 32)

    run(window_hbm, -(-window // window_block), window_row, lambda q: pl.multiple_of(base + window_row(q), 32),
        window_block)


def token_rows_table(table, window, used):
    """The token table of an exchanged FP8 table ``[S, 640]`` whose last
    ``W`` rows take ``window`` (FP8 ``[W, 640]``, :func:`window_rows`), from
    the table's rows ``[0, used)`` and the window (the other rows unwritten):
    ``(latent, rope)``, int32 ``[S, 128]`` with row ``t`` token ``t``'s latent
    in byte planes (byte ``b`` of word ``j`` is lane ``128 b + j``), and int32
    ``[S / 4, 128]`` with lanes ``[16 k, 16 k + 16)`` of row ``u`` token ``4 u +
    k``'s rope in byte planes (byte ``b`` of word ``j`` is lane ``512 + 16 b +
    j``). Every byte is copied as it is."""
    block = TOKEN_BLOCK
    rows = table.shape[0]
    window_block = min(block, window.shape[0])
    if window.shape[0] % 32 or (rows - window.shape[0]) % 32 or rows < window.shape[0] + block:
        raise ValueError("the token table's copies are whole FP8 row tiles inside the table")
    return pl.pallas_call(
        functools.partial(_token_rows_kernel, block=block, base=rows - window.shape[0], window_block=window_block),
        out_shape=(jax.ShapeDtypeStruct((rows, 128), jnp.int32), jax.ShapeDtypeStruct((rows // 4, 128), jnp.int32)),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM), pl.BlockSpec(memory_space=pltpu.HBM)],
            out_specs=(pl.BlockSpec(memory_space=pltpu.HBM), pl.BlockSpec(memory_space=pltpu.HBM)),
            scratch_shapes=(pltpu.VMEM((2, block, LANES), table.dtype), pltpu.VMEM((2, block, 128), jnp.int32),
                            pltpu.VMEM((2, block // 4, 128), jnp.int32), pltpu.SemaphoreType.DMA((3, 2))),
        ),
        name="kimi_prefill_token_rows",
    )(jnp.reshape(used, (1,)).astype(jnp.int32), table, window)


def _token_keys_kernel(latent_hbm, rope_hbm, index_hbm, valid_hbm, out_hbm, *, subcores: int, workers: int,
                       steps: int, topk: int):
    """:func:`token_keys` on one vector subcore: whole query rows (``topk``
    indices) in turn; each step gathers :data:`TOKEN_STREAMS` chunks of 16
    tokens' latent rows and rope units and byte-transposes each four tokens
    into one word row of the five FP8 planes."""
    worker = jax.lax.axis_index("core") * subcores + jax.lax.axis_index("subcore")
    streams = TOKEN_STREAMS
    chunk = streams * SC_LANES
    word_rows = chunk // 4

    def outer(index_ref, valid_ref):
        query = pl.program_id(0) * workers + worker

        def window(r, s):
            return index_ref[pl.ds((r * streams + s) * SC_LANES, SC_LANES)]

        def body(*refs):
            latents, ropes, out_ref = refs[:streams], refs[streams:2 * streams], refs[-1]

            @plsc.parallel_loop(0, 128, step=SC_LANES)
            def _(c):
                for s in range(streams):
                    for g in range(4):
                        planes = _byte_planes([latents[s][pl.ds(4 * g + k, 1), pl.ds(c, SC_LANES)]
                                               for k in range(4)])
                        for b in range(4):
                            out_ref[0, b, pl.ds(4 * s + g, 1), pl.ds(c, SC_LANES)] = planes[b]

            for s in range(streams):
                for g in range(4):
                    planes = _byte_planes([ropes[s][pl.ds(4 * g + k, 1), :] for k in range(4)])
                    for b in range(4):
                        out_ref[0, 4, pl.ds(4 * s + g, 1), pl.ds(ROPE_PLANE * b, ROPE_PLANE)] = planes[b]
            out_ref[0, 4, :, pl.ds(4 * ROPE_PLANE, 128 - 4 * ROPE_PLANE)] = jnp.zeros(
                (word_rows, 128 - 4 * ROPE_PLANE), jnp.int32)

        latent_specs = tuple(pl.BlockSpec((pl.Indirect(SC_LANES), 128), lambda r, s=s: (window(r, s), 0))
                             for s in range(streams))
        rope_specs = tuple(
            pl.BlockSpec((pl.Indirect(SC_LANES), ROPE_PLANE),
                         lambda r, s=s: ((window(r, s) >> 2) * (128 // ROPE_PLANE) + (window(r, s) & 3), 0))
            for s in range(streams))
        out_spec = pl.BlockSpec((1, PLANES, word_rows, 128), lambda r: (query, 0, r, 0))

        @pl.when(query * topk < valid_ref[pl.ds(0, SC_LANES)][0])
        def _():
            pltpu.emit_pipeline(body, grid=(steps,), in_specs=latent_specs + rope_specs, out_specs=(out_spec,))(
                *([latent_hbm] * streams), *([rope_hbm] * streams), out_hbm)

    pltpu.emit_pipeline(
        outer,
        grid=(index_hbm.shape[0] // (topk * workers),),
        in_specs=(pl.BlockSpec((topk,), lambda q: (q * workers + worker,)),
                  pl.BlockSpec((SC_LANES,), lambda q: (0,))),
    )(index_hbm, valid_hbm)


def token_keys(tables, index, end, *, topk: int = 2048):
    """int32 ``[N / topk, 5, topk / 4, 128]``: the token table's
    (:func:`token_rows_table`) rows ``index[:end]`` (``[N]``, ``end`` a multiple
    of ``topk``) on the SparseCores, each query row's ``topk`` keys as five
    128-lane planes of their FP8 rows (:func:`gather_table`'s packing; a plane
    is a free bitcast of FP8 ``[topk, 128]``; lanes 576: zero), each token's 576
    bytes read once; query rows from ``end`` on may stay unwritten."""
    latent, rope = tables
    info = pltpu.get_tpu_info().sparse_core
    workers = info.num_cores * info.num_subcores
    if index.shape[0] % (topk * workers) or topk % (TOKEN_STREAMS * SC_LANES):
        raise ValueError("the token gather takes whole query rows on every subcore")
    mesh = plsc.VectorSubcoreMesh(num_cores=info.num_cores, num_subcores=info.num_subcores,
                                  core_axis_name="core", subcore_axis_name="subcore")
    return pl.kernel(
        functools.partial(_token_keys_kernel, subcores=info.num_subcores, workers=workers,
                          steps=topk // (TOKEN_STREAMS * SC_LANES), topk=topk),
        out_type=jax.ShapeDtypeStruct((index.shape[0] // topk, PLANES, topk // 4, 128), jnp.int32),
        compiler_params=pltpu.CompilerParams(use_tc_tiling_on_sc=False, needs_layout_passes=True,
                                             disable_bounds_checks=True),
        mesh=mesh,
        cost_estimate=pl.CostEstimate(flops=0, transcendentals=0,
                                      bytes_accessed=index.shape[0] * (USED + LANES)),
        name="kimi_token_keys",
    )(latent, rope.reshape(-1, ROPE_PLANE), index.astype(jnp.int32), jnp.full((SC_LANES,), end, jnp.int32))


def attend_rows(query, window_latent, key_value_up, pages, order, select, *, capacity: int, gather,
                runs: int = 64, transposed: bool = False, topk: int = 2048, rows: int = 2, compact: str = "xla",
                words_as_written: bool = False, spread_empty: bool = False, spans=None, compact_cost: bool = False,
                prefix=None, used_rows=None, query_tiles: bool = False, scan: bool = False):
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
    ``table_extra`` rows after them) and ``prefix`` its ``(need, rows)``.
    ``used_rows`` (with ``prefix``): the exchanged table's rows in use; the
    keys then come from its token table (:func:`token_rows_table`,
    :func:`token_keys`) in place of ``gather``: the same bytes.
    ``query_tiles``: the queries absorbed in their producers' layouts
    (:func:`absorb_parts_tiles`). ``scan``: :func:`sparse_core_table_rows`'."""
    count, heads, _ = query.shape
    if count % rows:
        raise ValueError("whole kernel steps must divide the rows")
    q = (absorb_parts_tiles if query_tiles else absorb_parts)(query, key_value_up)
    cached = order[0] * PAGE_CHUNKS * CHUNK
    if used_rows is None:
        table, base = gather_table(pages, window_latent)
    else:
        if prefix is None or pages.ndim != 2:
            raise ValueError("used_rows needs prefix and a flat exchanged table")
        window = window_rows(window_latent)
        base = pages.shape[0] - window.shape[0]
        table, gather = token_rows_table(pages, window, used_rows), token_keys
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
                                       cost=compact_cost, prefix=prefix, scan=scan)[0].reshape(count, topk)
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
    out = mla_sparse_rows(q, keys, counts, rows=rows, tiles=query_tiles)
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


SCAN_TRIPS = 2  # trips of every wave in :func:`_table_rows_scan_kernel`'s main pass


def _scan_trips(w, run, row_of, out_vmem, origin, trips):
    """``trips`` trips of a wave of 16 words ``w``, :func:`_table_rows_kernel`'s
    order: each live lane's lowest set bit ``low``, its row (``row_of(2 low -
    1)``) written at ``origin + run`` plus its rank among the live lanes
    (``run``: a vector of one value). Returns the words without those bits and
    the new ``run``."""
    for _ in range(trips):
        live = w != 0
        less = w - 1
        rank = jnp.cumsum(live.astype(jnp.int32))
        plsc.store_scatter(out_vmem, [origin + run + rank - 1], row_of(w ^ less), mask=live)
        run = run + plsc.all_reduce_population_count(live)
        w = w & less
    return w, run


def _table_rows_scan_kernel(*refs, blocks: int, width: int, tile: int, capacity: int, base: int, zero: int,
                            workers: int, subcores: int, spread_empty: bool, span_block: int = 0,
                            prefix: bool = False):
    """:func:`_table_rows_kernel`'s rows (the same values in the same places)
    without a scalar on the bit loop: positions are vectors and rows go out
    by indexed stores. Each wave's first :data:`SCAN_TRIPS` trips run in a
    loop over the row's waves whose only carried values are the row's count
    and the overflow list (a wave's bit total, from a lane prefix sum, moves
    the count past every row of the wave); a wave with bits left after them
    keeps its remaining words and its next position in the list, and rounds
    of two more trips over the list (the waves with bits left listed again)
    finish them. A wave's need words and row prefixes (``prefix``), page
    slot, or window rows are loaded once, not gathered per trip. A row's
    offset is ``b * tile``; its spans come from one copy per subcore; its word
    copies run together; its tile goes out while the next row runs."""
    if span_block:
        (words_hbm, spans_hbm, slots_hbm, out_hbm, words_vmem, slots_vmem, out_vmem, spans_vmem, stage_vmem,
         over_vmem, sems) = refs
    else:
        words_hbm, slots_hbm, out_hbm, words_vmem, slots_vmem, out_vmem, stage_vmem, over_vmem, sems = refs
    arena_words = capacity // CHUNK
    arena_waves = arena_words // SC_LANES
    waves = width // SC_LANES
    rounds = (blocks + workers - 1) // workers
    worker = jax.lax.axis_index("core") * subcores + jax.lax.axis_index("subcore")
    lane = jax.lax.iota(jnp.int32, SC_LANES)
    page = PAGE_CHUNKS * CHUNK
    half = slots_vmem.shape[0] // 2
    pltpu.sync_copy(slots_hbm, slots_vmem)
    if span_block:
        pltpu.sync_copy(spans_hbm.at[pl.ds(worker * rounds * SC_LANES, rounds * SC_LANES)], spans_vmem)

    def flush(slot, offset):
        return pltpu.make_async_copy(out_vmem.at[pl.ds(slot * tile, tile)], out_hbm.at[pl.ds(offset, tile)],
                                     sems.at[2 + slot])

    def every(i):
        return jnp.full((SC_LANES,), i, jnp.int32)

    def window_row(word):  # base + column - capacity, the bit's index popcount(2 low - 1) - 1
        first = base - capacity - 1 + word * CHUNK
        return lambda through: first + dsa_prefix_exchange.popcount(through)

    def arena_row(need, start, slot):
        if prefix:
            return lambda through: start + dsa_prefix_exchange.popcount(
                need & jax.lax.shift_right_logical(through, 1))
        first = slot * page - 1 + lane * CHUNK
        return lambda through: first + dsa_prefix_exchange.popcount(through)

    def main(arena, origin):
        def wave(i, carry):
            count, listed = carry
            at = pl.multiple_of(i * SC_LANES, SC_LANES)
            w = words_vmem[pl.ds(at, SC_LANES)]
            if not arena:
                row_of = window_row(at + lane)
            elif prefix:
                row_of = arena_row(slots_vmem[pl.ds(at, SC_LANES)], slots_vmem[pl.ds(at + half, SC_LANES)], None)
            else:
                row_of = arena_row(None, None, plsc.load_gather(slots_vmem, [every(i)]))
            plsc.store_scatter(stage_vmem, [every(i)], jnp.cumsum(dsa_prefix_exchange.popcount(w)),
                               mask=lane == SC_LANES - 1)
            total = plsc.load_gather(stage_vmem, [every(i)])
            w, run = _scan_trips(w, count, row_of, out_vmem, origin, SCAN_TRIPS)
            left = plsc.all_reduce_population_count(w != 0) > 0
            words_vmem[pl.ds(at, SC_LANES)] = w
            plsc.store_scatter(over_vmem, [2 * listed + lane], jnp.where(lane == 0, i, run),
                               mask=left & (lane < 2))
            return count + total, listed + left.astype(jnp.int32)

        return wave

    def finish(origin, listed):
        """Rounds over the overflow list (two lists in turn): two more trips of each listed wave, the waves
        with bits left listed again, until none is."""
        lists = over_vmem.shape[0] // 2

        def turn(state):
            parity, listed = state
            source, target = parity * lists, (1 - parity) * lists

            def entry(k, kept):
                i = plsc.load_gather(over_vmem, [every(source + 2 * k)])
                run = plsc.load_gather(over_vmem, [every(source + 2 * k + 1)])
                word = i * SC_LANES + lane
                w = plsc.load_gather(words_vmem, [word])
                arena = i < arena_waves
                if prefix:
                    at = jnp.minimum(word, half - 1)
                    inside = arena_row(plsc.load_gather(slots_vmem, [at]),
                                       plsc.load_gather(slots_vmem, [at + half]), None)
                else:
                    inside = arena_row(None, None,
                                       plsc.load_gather(slots_vmem, [jnp.minimum(i, slots_vmem.shape[0] - 1)]))
                outside = window_row(word)

                def row_of(through):
                    return jnp.where(arena, inside(through), outside(through))

                w, run = _scan_trips(w, run, row_of, out_vmem, origin, 2)
                left = plsc.all_reduce_population_count(w != 0) > 0
                plsc.store_scatter(words_vmem, [word], w)
                plsc.store_scatter(over_vmem, [target + 2 * kept + lane], jnp.where(lane == 0, i, run),
                                   mask=left & (lane < 2))
                return kept + left.astype(jnp.int32)

            return 1 - parity, plsc.parallel_loop(0, listed[0], carry=jnp.zeros((SC_LANES,), jnp.int32))(entry)

        jax.lax.while_loop(lambda state: state[1][0] > 0, turn, (jnp.int32(0), listed))

    @pl.loop(0, rounds)
    def row(w):
        b = w * workers + worker
        slot = w % 2

        @pl.when(b < blocks)
        def one():
            offset = b * tile
            if span_block:
                span = spans_vmem[pl.ds(pl.multiple_of(w * SC_LANES, SC_LANES), SC_LANES)]
                lo, hi = span[0], span[1]
                copies = ((hi - lo) * SC_LANES + span_block - 1) // span_block

                def load(k):  # whole copies, the last one moved back to end within the row
                    start = pl.multiple_of(jnp.minimum(lo * SC_LANES + k * span_block, width - span_block), SC_LANES)
                    return pltpu.make_async_copy(words_hbm.at[pl.ds(b * width + start, span_block)],
                                                 words_vmem.at[pl.ds(start, span_block)], sems.at[0])

                tail = pltpu.make_async_copy(words_hbm.at[pl.ds(b * width + arena_words, width - arena_words)],
                                             words_vmem.at[pl.ds(arena_words, width - arena_words)], sems.at[1])
                tail.start()

                @pl.loop(0, copies)
                def _(k):
                    load(k).start()

                @pl.loop(0, copies)
                def _(k):
                    load(k).wait()

                tail.wait()
            else:
                pltpu.sync_copy(words_hbm.at[pl.ds(b * width, width)], words_vmem)
                lo, hi = 0, arena_waves

            @pl.when(w >= 2)
            def _():
                flush(slot, offset - 2 * workers * tile).wait()

            origin = slot * tile
            carry = (jnp.zeros((SC_LANES,), jnp.int32), jnp.zeros((SC_LANES,), jnp.int32))
            carry = plsc.parallel_loop(lo, hi, unroll=2, carry=carry)(main(True, origin))
            count, listed = plsc.parallel_loop(arena_waves, waves, unroll=2, carry=carry)(main(False, origin))
            finish(origin, listed)
            count = count[0]
            out = out_vmem.at[pl.ds(origin, tile)]

            @pl.loop(count // SC_LANES, tile // SC_LANES)
            def fill(k):
                at = pl.ds(k * SC_LANES, SC_LANES)
                position = k * SC_LANES + lane
                filler = zero + position % ZERO_ROWS
                if spread_empty:
                    filler = jnp.where(count > 0, filler, position)
                out[at] = jnp.where(position >= count, filler, out[at])

            flush(slot, offset).start()

    done = (blocks - worker + workers - 1) // workers
    for back in (2, 1):
        @pl.when(done >= back)
        def _(back=back):
            last = done - back
            flush(last % 2, (last * workers + worker) * tile).wait()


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
                           spread_empty: bool = False, spans=None, cost: bool = False, prefix=None,
                           scan: bool = False):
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
    ``order``'s pages. ``scan``: the same rows by
    :func:`_table_rows_scan_kernel`."""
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
    estimate = (pl.CostEstimate(flops=0, transcendentals=0, bytes_accessed=COMPACT_COST_SCALE * blocks * width * 4)
                if cost else None)
    if scan:
        workers = info.num_cores * info.num_subcores
        rounds = -(-blocks // workers)
        operands = [jax.lax.bitcast_convert_type(words, jnp.int32).reshape(-1)]
        scratch = [pltpu.VMEM((width,), jnp.int32), pltpu.VMEM((slots.shape[0],), jnp.int32),
                   pltpu.VMEM((2 * tile,), jnp.int32)]
        if spans is not None:
            by_worker = jnp.pad(spans.astype(jnp.int32), ((0, rounds * workers - blocks), (0, SC_LANES - 2)))
            operands.append(by_worker.reshape(rounds, workers, SC_LANES).transpose(1, 0, 2).reshape(-1))
            scratch.append(pltpu.VMEM((rounds * SC_LANES,), jnp.int32))
        scratch += [pltpu.VMEM((width // SC_LANES + SC_LANES,), jnp.int32),
                    pltpu.VMEM((2 * (2 * (width // SC_LANES) + SC_LANES),), jnp.int32), pltpu.SemaphoreType.DMA((4,))]
        rows = pl.kernel(
            functools.partial(_table_rows_scan_kernel, blocks=blocks, width=width, tile=tile, capacity=capacity,
                              base=base, zero=zero, workers=workers, subcores=info.num_subcores,
                              spread_empty=spread_empty, span_block=span_block, prefix=prefix is not None),
            out_type=jax.ShapeDtypeStruct((blocks * tile,), jnp.int32),
            compiler_params=pltpu.CompilerParams(disable_bounds_checks=True, needs_layout_passes=False),
            scratch_types=tuple(scratch),
            mesh=mesh,
            cost_estimate=estimate,
            name="kimi_sparse_table_rows",
        )(*operands, slots)
        return rows, offsets, tiles, ends[-1]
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
        cost_estimate=estimate,
        name="kimi_sparse_table_rows",
    )(jax.lax.bitcast_convert_type(words, jnp.int32).reshape(-1), jnp.repeat(offsets, SC_LANES),
      *(() if spans is None else (jnp.pad(spans, ((0, 0), (0, SC_LANES - 2))).reshape(-1),)), slots)
    return rows, offsets, tiles, ends[-1]
