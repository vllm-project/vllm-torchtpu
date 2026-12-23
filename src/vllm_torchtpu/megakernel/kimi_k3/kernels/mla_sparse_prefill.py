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
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from vllm_torchtpu.megakernel.kimi_k3.kernels import (
    dsa_prefix_exchange,
    kda_mxu,
    token_table,
)

CHUNK = 32  # key columns per selection word
LANES = token_table.LANES
LATENT = token_table.LATENT
USED = token_table.USED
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
    R, 512]`` (the product's batch-major output) and the queries themselves
    ``[R / 8, H, 8, 256]`` (the query projection's ``[R, H * 256]`` 8-row tiles
    in their order), whose ``[q_rope | 0]`` the kernel takes
    (:func:`_rope_part`). The same values."""
    rows, heads, _ = query.shape
    w_uk = key_value_up.reshape(LATENT, heads, 256)[:, :, :128]
    tiles = query.reshape(rows // TILE_ROWS, TILE_ROWS, heads, 256)
    nope = jnp.einsum("abhd,khd->habk", tiles[..., :128], w_uk, preferred_element_type=jnp.float32)
    return nope.reshape(heads, rows, LATENT), tiles.transpose(0, 2, 1, 3)


def _absorb_kernel(query_ref, w_uk_ref, nope_ref):
    """The step's heads' ``q_nope W_UK^T`` over every row, each in the form
    XLA gives :func:`absorb_parts_tiles`' einsum at the stage's 8192 window
    (one 128-deep MXU pass of FP32 query rows over ``W_UK^T`` pushed as BF16
    weights), so the same values."""
    for h in range(nope_ref.shape[0]):
        query = query_ref[:, h].astype(jnp.float32).reshape(-1, 128)
        nope_ref[h] = jnp.dot(query, w_uk_ref[h], preferred_element_type=jnp.float32)


def absorb_parts_tiles_kernel(query, key_value_up_t, *, heads_per_step: int = 1):
    """:func:`absorb_parts_tiles` with the product in one Pallas call of
    ``heads_per_step`` heads a step, reading the query tiles in place, from
    the up-projection transposed (``key_value_up_t`` ``[H * 256, 512]``). The
    same values where XLA compiles the einsum as :func:`_absorb_kernel` does
    (the stage's ``MLA_ABSORB_KERNEL_WINDOWS``); elsewhere an FP32 product of
    the same operands."""
    rows, heads, _ = query.shape
    if heads % heads_per_step:
        raise ValueError("the absorb's steps take whole groups of heads")
    tiles = query.reshape(rows // TILE_ROWS, TILE_ROWS, heads, 256).transpose(0, 2, 1, 3)
    w_uk = key_value_up_t.reshape(heads, 256, LATENT)  # per head: W_UK^T 128 rows, then W_UV^T
    nope = pl.pallas_call(
        _absorb_kernel,
        grid=(heads // heads_per_step,),
        in_specs=[pl.BlockSpec((rows // TILE_ROWS, heads_per_step, TILE_ROWS, 128), lambda h: (0, h, 0, 0)),
                  pl.BlockSpec((heads_per_step, 128, LATENT), lambda h: (h, 0, 0))],
        out_specs=pl.BlockSpec((heads_per_step, rows, LATENT), lambda h: (h, 0, 0)),
        out_shape=jax.ShapeDtypeStruct((heads, rows, LATENT), jnp.float32),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",), vmem_limit_bytes=64 * 1024**2),
        name="kimi_mla_absorb",
    )(tiles, w_uk)
    return nope, tiles


# :func:`value_up_kernel`: W_UV's product in the K order XLA's fusion of :func:`attend_rows`' FP32 einsum sums
# it in on device (found by an on-device comparison of replayed orders against the fusion's outputs).
UV_ROWS = 256  # value rows a latch holds: the MXU's columns
UV_DEPTH = 128  # K (latent) a window
UV_MXUS = 2  # heads a step: one per MXU
UV_SETS = 2  # accumulator pairs per MXU: a window's pops run under the next window's passes


def _bf16_parts(x):
    """FP32 ``x`` as the three BF16 parts of XLA's HIGHEST split (high, middle, low)."""
    pieces = kda_mxu._pieces(x)
    return [pieces[name].astype(jnp.bfloat16) for name in ("hi", "mid", "lo")]


def _value_up_kernel(rows_hbm, w_t, out, rows_in, w_in, sums, staged, rsem, wsem, osem):
    """``out`` ``[H * 128, R]`` BF16: :func:`attend_rows`' W_UV product of the FP32 rows ``rows_hbm``
    ``[R, H, 512]`` by each head's W_UV (``w_t`` ``[H, 256, 512]``: per head W_UK^T 128 rows, then
    W_UV^T), ``UV_MXUS`` heads a step, head ``m`` of a step on MXU ``m``. Per ``UV_ROWS`` rows and
    ``UV_DEPTH``-deep K window, the rows' BF16 parts are pushed as MXU weights (``[K, rows]``) with a zero
    half and W_UV^T is streamed: the low then middle part chained in one accumulator, popped and added
    to the head's F32 sum (zero plus the first window's), whose non-finite values the first window
    clears, then the high part popped and added; the sum is rounded to BF16 once."""
    rows, heads, latent = rows_hbm.shape
    steps, blocks, windows = heads // UV_MXUS, rows // UV_ROWS, latent // UV_DEPTH
    value = w_t.shape[1] // 2

    def copies(s, slot):
        out = []
        for m in range(UV_MXUS):
            h = s * UV_MXUS + m
            out.append(pltpu.make_async_copy(rows_hbm.at[:, h], rows_in.at[slot, m], rsem.at[slot, m]))
            out.append(pltpu.make_async_copy(w_t.at[h, pl.ds(value, value)], w_in.at[slot, m], wsem.at[slot, m]))
        return out

    def store(s, slot):
        heads = pl.ds(pl.multiple_of(s * UV_MXUS * value, UV_MXUS * value), UV_MXUS * value)
        return pltpu.make_async_copy(staged.at[slot], out.at[heads], osem.at[slot])

    def zero_half(x, axis):  # a 128-deep pass as a 256-deep one
        return jnp.concatenate([x, jnp.zeros_like(x)], axis=axis)

    def body(*flat):
        accs = [[flat[(m * UV_SETS + i) * 2:(m * UV_SETS + i) * 2 + 2] for i in range(UV_SETS)]
                for m in range(UV_MXUS)]
        for acc in flat:  # the accumulators are not cleared at a call's entry
            pltpu.matmul_pop(acc)
        for copy in copies(0, 0):
            copy.start()

        @pl.loop(0, steps)
        def _(s):
            slot = s % 2
            for copy in copies(s, slot):
                copy.wait()

            @pl.when(s + 1 < steps)
            def _():
                for copy in copies(s + 1, 1 - slot):
                    copy.start()

            pl.when(s >= 2)(lambda: store(s - 2, slot).wait())
            pushes = [0] * UV_MXUS
            order = [(b, c) for b in range(blocks) for c in range(windows)]

            def passes(i):
                b, c = order[i]
                r, k = pl.ds(b * UV_ROWS, UV_ROWS), pl.ds(c * UV_DEPTH, UV_DEPTH)
                for m in range(UV_MXUS):
                    # The rows transposed on the XLU, not by the MXU's transposing push (half its rate).
                    high, middle, low = _bf16_parts(rows_in[slot, m, r, k].T)
                    w = zero_half(w_in[slot, m, :, k], 1)
                    low_acc, high_acc = accs[m][i % UV_SETS]
                    for part, acc in ((low, low_acc), (middle, low_acc), (high, high_acc)):
                        j = pushes[m] % 2
                        pushes[m] += 1
                        pltpu.matmul_push_rhs(zero_half(part, 0), j, m)
                        pltpu.matmul_acc_lhs(acc, w, j)

            def pops(i):
                b, c = order[i]
                for m in range(UV_MXUS):
                    low_acc, high_acc = accs[m][i % UV_SETS]
                    low = pltpu.matmul_pop(low_acc)
                    total = jnp.zeros_like(low) + low if c == 0 else sums[m] + low
                    high = pltpu.matmul_pop(high_acc)
                    if c == 0:
                        total = jnp.where(jnp.abs(total) < jnp.inf, total, 0.0)
                    if c < windows - 1:
                        sums[m] = total + high
                    else:
                        r = pl.ds(b * UV_ROWS, UV_ROWS)
                        staged[slot, pl.ds(m * value, value), r] = (total + high).astype(staged.dtype)

            for i in range(len(order)):
                passes(i)
                if i:
                    pops(i - 1)
            pops(len(order) - 1)
            store(s, slot).start()

        for last in range(max(0, steps - 2), steps):
            store(last, last % 2).wait()

    pl.run_scoped(body, *[pltpu.ACC(m)((value, UV_ROWS), jnp.float32)
                          for m in range(UV_MXUS) for _ in range(2 * UV_SETS)])


def value_up_kernel(out, key_value_up_t):
    """:func:`attend_rows`' W_UV product of the FP32 rows ``out`` ``[R, H, 512]`` by the up-projection
    transposed (``key_value_up_t`` ``[H * 256, 512]``), transposed (``[H * 128, R]`` BF16, as XLA lays it
    out for the stage's output projection), in one Pallas call (:func:`_value_up_kernel`) that sums K as
    XLA's fusion of the einsum does on device, so the same values. TPU only (explicit MXU ops)."""
    rows, heads, latent = out.shape
    if rows % UV_ROWS or heads % UV_MXUS or latent % UV_DEPTH:
        raise ValueError("the W_UV kernel takes whole latches of rows, a head per MXU and whole K windows")
    value = key_value_up_t.shape[0] // heads // 2
    w_t = key_value_up_t.reshape(heads, 2 * value, latent)  # as absorb_parts_tiles_kernel reads it
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    return pl.pallas_call(
        _value_up_kernel,
        out_shape=jax.ShapeDtypeStruct((heads * value, rows), jnp.bfloat16),
        in_specs=[hbm, hbm],
        out_specs=hbm,
        scratch_shapes=(
            pltpu.VMEM((2, UV_MXUS, rows, latent), jnp.float32),
            pltpu.VMEM((2, UV_MXUS, value, latent), key_value_up_t.dtype),
            pltpu.VMEM((UV_MXUS, value, UV_ROWS), jnp.float32),
            pltpu.VMEM((2, UV_MXUS * value, rows), jnp.bfloat16),
            pltpu.SemaphoreType.DMA((2, UV_MXUS)),
            pltpu.SemaphoreType.DMA((2, UV_MXUS)),
            pltpu.SemaphoreType.DMA((2,)),
        ),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=64 * 1024**2),
        name="kimi_mla_value_up",
    )(out, w_t)


def _rope_part(query):
    """``[q_rope | 0]`` ``[H, 128]`` of the heads' queries ``[H, 256]`` (nope 128, rope 64, zero 64)."""
    rope = query[:, 128:]
    lane = jax.lax.broadcasted_iota(jnp.int32, rope.shape, 1)
    return jnp.where(lane < USED - LATENT, rope, jnp.zeros((), rope.dtype))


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
WORDS_TILE = (8, 128)  # the tiles of an int32 [B, W] array in HBM, which the scan compaction reads in place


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


ZERO_ROWS = token_table.GRANULE  # zero token rows after the window in the gather table: every padded slot reads them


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
ROPE_UNIT = token_table.ROPE_UNIT


def _keys_topk(keys, rows: int) -> int:
    """The keys a row of a step's keys (refs or arrays, :func:`mla_sparse_rows`' forms) holds."""
    if isinstance(keys, tuple):
        return keys[0].shape[1]
    return keys.shape[0] // rows


def _row_kernel(count_ref, *refs):
    """``rows`` rows per step: each row's queries over its gathered keys
    ``[topk, 640]`` (FP8: the row gather's rows, or :func:`token_keys`' int32
    words, transposed and bitcast to FP8), its first ``count`` valid, in
    one softmax pass (``S = Q K^T``; the denominators from ones in lanes
    576:). ``refs``: the queries ``q_nope W_UK^T`` FP32 ``[H, 512]`` and
    ``[q_rope | 0]`` ``[H, 128]``, the keys (one ref, or :func:`token_keys`'
    two), the output. The nope part goes in two BF16 parts (its rounding,
    then the FP32 remainder), so the scores lose no BF16 rounding of it. A
    row of no keys (``count`` zero: past the window's tokens) gives zeros
    (:func:`_attend_step`)."""
    out_ref = refs[-1]
    keys = refs[2] if len(refs) == 4 else tuple(refs[2:-1])
    step = pl.program_id(0)
    rows = out_ref.shape[0]
    _attend_step((*refs[:2], keys, out_ref), [count_ref[step * rows + r] for r in range(rows)],
                 _keys_topk(keys, rows))


def _row_tiles_kernel(count_ref, nope_ref, query_ref, *refs):
    """:func:`_row_kernel` over :func:`absorb_parts_tiles`' queries of the
    step's 8-row tile (``8 / rows`` steps a tile): the head-major ``q_nope
    W_UK^T`` ``[H, 8, 512]`` (FP32) and the queries ``[1, H, 8, 256]``, which
    the tile's first step lays out by row into ``nope_rows`` and, as ``[q_rope
    | 0]``, ``rope_rows`` ``[8, H, *]`` (the values of :func:`absorb_parts`).
    ``refs``: the keys (one ref, or :func:`token_keys`' two), the output, then
    ``nope_rows`` and ``rope_rows``."""
    out_ref, nope_rows, rope_rows = refs[-3:]
    keys = refs[0] if len(refs) == 4 else tuple(refs[:-3])
    tile, part = pl.program_id(0), pl.program_id(1)
    rows = out_ref.shape[0]

    def lay_out():
        for b in range(TILE_ROWS):
            nope_rows[b] = nope_ref[:, b, :]
            rope_rows[b] = _rope_part(query_ref[0, :, b, :])

    if rows < TILE_ROWS:
        pl.when(part == 0)(lay_out)
    topk = _keys_topk(keys, rows)
    refs = (nope_rows, rope_rows, keys, out_ref)
    first = part * rows
    # A step of the whole tile lays it out in its attended region, under the first row's key latches.
    _attend_step(refs, [count_ref[tile * TILE_ROWS + first + r] for r in range(rows)], topk,
                 query=lambda r: (nope_rows[first + r], rope_rows[first + r]),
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
            _row_output(refs, r, count, this)


def _ones_past_used(rope, axis: int):
    """The rope plane's lanes ``[USED, LANES)`` (along ``axis``) as ones: P V's denominators."""
    lane = jax.lax.broadcasted_iota(jnp.int32, rope.shape, axis)
    return jnp.where(lane < USED - LATENT, rope, jnp.ones((), rope.dtype))


def _row_planes(keys, r, topk):
    """Row ``r``'s FP8 keys ``[topk, 640]`` as their latent's four ``[topk, 128]`` planes and their rope plane."""
    row_keys = keys[pl.ds(r * topk, topk)]
    planes = [row_keys[:, 128 * p:128 * (p + 1)] for p in range(PLANES)]
    return planes[:-1], planes[-1]


def _token_keys_t(keys, r):
    """Row ``r``'s keys from :func:`token_keys`' words, transposed: FP8
    ``[512, topk]`` latent and ``[64, topk]`` rope (a 32-bit transpose of
    each key's words, whose bytes are its lanes in order)."""
    latent, rope = keys
    rope_t = rope[r].T  # word w of key m topk / 8 + i at row 16 m + w, column i
    rope_t = jnp.concatenate([rope_t[ROPE_UNIT * m:ROPE_UNIT * (m + 1)] for m in range(128 // ROPE_UNIT)], axis=1)
    return pltpu.bitcast(latent[r].T, jnp.float8_e4m3fn), pltpu.bitcast(rope_t, jnp.float8_e4m3fn)


def _row_scores(refs, r, topk, query=None):
    """:func:`_row_kernel`'s row ``r`` of its step: its scores ``[H, topk]``
    FP32, and P V's keys ``[topk, 640]``. ``query``: the row's two query
    parts, else ``refs``' first two at ``r``."""
    contract = (((1,), (0,)), ((), ()))
    keys = refs[-2]
    # The scores latch keys^T and P V the keys as plain MXU weights (twice the rate of a transposing latch),
    # pushed as FP8: the MXU widens FP8 weights to BF16 itself, in half the pushes of BF16 ones.
    if isinstance(keys, tuple):
        latent, rope_t = _token_keys_t(keys, r)
        rope_t = jnp.concatenate((rope_t, jnp.ones((LANES - USED, topk), rope_t.dtype)), axis=0)
        planes = [latent[128 * p:128 * (p + 1)].T for p in range(PLANES - 1)]
    else:
        planes, rope_plane = _row_planes(keys, r, topk)
        rope_t = _ones_past_used(rope_plane.T.astype(jnp.bfloat16), axis=0)  # this path's rope weights stay BF16
        latent = jnp.concatenate([plane.T for plane in planes], axis=0)
    # P V's rope columns are never read (only the latent's and the denominators' at lane 576), so its rope
    # plane is all ones: the same latent and denominator columns, without the rope plane's bytes.
    values = jnp.concatenate([*planes, jnp.ones((topk, LANES - LATENT), planes[0].dtype)], axis=1)
    nope, rope = (refs[0][r], None) if query is None else query()
    high = nope.astype(jnp.bfloat16)
    low = (nope - high.astype(jnp.float32)).astype(jnp.bfloat16)
    scores = (jax.lax.dot_general(high, latent, contract, preferred_element_type=jnp.float32)
              + jax.lax.dot_general(low, latent, contract, preferred_element_type=jnp.float32)
              + jax.lax.dot_general(refs[1][r] if rope is None else rope, rope_t, contract,
                                    preferred_element_type=jnp.float32))
    return scores, values


def _row_output(refs, r, count, scores):
    """Row ``r``'s output from its :func:`_row_scores`: the softmax over its first ``count`` keys, and P V."""
    out_ref = refs[-1]
    scores, keys = scores
    valid = jax.lax.broadcasted_iota(jnp.int32, scores.shape, 1) < count
    scores = jnp.where(valid, scores, -jnp.inf)
    top = jnp.max(scores, axis=1, keepdims=True)
    top = jnp.where(top == -jnp.inf, 0.0, top)
    probabilities = jnp.exp2(scores - top).astype(jnp.bfloat16)
    weighted = jax.lax.dot_general(probabilities, keys, (((1,), (0,)), ((), ())),
                                   preferred_element_type=jnp.float32)  # [H, 640]
    denominator = weighted[:, USED:USED + 1]
    out_ref[r] = jnp.where(count > 0, weighted[:, :LATENT] / jnp.where(denominator > 0, denominator, 1.0), 0.0)


def _keys_specs(keys, rows: int, total: int, step):
    """The block specs of :func:`mla_sparse_rows`' keys (of ``total`` query
    rows) for a grid whose step ``step(*index map args)`` attends ``rows``."""
    if isinstance(keys, tuple):
        return tuple(pl.BlockSpec((rows, *part.shape[1:]), lambda *i, n=part.ndim: (step(*i),) + (0,) * (n - 1))
                     for part in keys)
    return (pl.BlockSpec((rows * (keys.shape[0] // total), LANES), lambda *i: (step(*i), 0)),)


def mla_sparse_rows(query, keys, counts, *, rows: int = 2, tiles: bool = False):
    """``[R, H, 512]`` FP32: each row's queries over its gathered keys (``[R
    topk, 640]`` FP8, the gather's rows as they come: row ``r``'s from ``r
    topk``, its first ``counts[r]`` valid; or :func:`token_keys`' int32 latent
    and rope words, the bytes of FP8 keys' lanes).
    ``query``: the pair of :func:`absorb_parts`, absorbed and scaled (scored in
    two BF16 parts); with ``tiles``, of :func:`absorb_parts_tiles`."""
    if tiles:
        return _mla_sparse_rows_tiles(query, keys, counts, rows=rows)
    total, heads, _ = query[0].shape
    if total % rows:
        raise ValueError("rows must divide the query rows")
    specs = [pl.BlockSpec((rows, heads, part.shape[-1]), lambda i, *_: (i, 0, 0)) for part in query]
    keys_specs = _keys_specs(keys, rows, total, lambda i, *_: i)
    return pl.pallas_call(
        _row_kernel,
        out_shape=jax.ShapeDtypeStruct((total, heads, LATENT), jnp.float32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(total // rows,),
            in_specs=[*specs, *keys_specs],
            out_specs=pl.BlockSpec((rows, heads, LATENT), lambda i, *_: (i, 0, 0)),
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",),
                                             vmem_limit_bytes=64 * 1024**2, disable_bounds_checks=True),
        name="kimi_mla_sparse_rows",
    )(counts.astype(jnp.int32), *query, *(keys if isinstance(keys, tuple) else (keys,)))


def _mla_sparse_rows_tiles(query, keys, counts, *, rows: int):
    """:func:`mla_sparse_rows` over :func:`absorb_parts_tiles`' queries: a grid
    of 8-row tiles by their ``8 / rows`` steps; a tile's queries load once."""
    heads, total, _ = query[0].shape
    if TILE_ROWS % rows or total % TILE_ROWS:
        raise ValueError("rows must divide the query tiles")
    parts = TILE_ROWS // rows
    specs = [pl.BlockSpec((heads, TILE_ROWS, LATENT), lambda i, j, *_: (0, i, 0)),
             pl.BlockSpec((1, heads, TILE_ROWS, query[1].shape[-1]), lambda i, j, *_: (i, 0, 0, 0))]
    keys_specs = _keys_specs(keys, rows, total, lambda i, j, *_: i * parts + j)
    return pl.pallas_call(
        _row_tiles_kernel,
        out_shape=jax.ShapeDtypeStruct((total, heads, LATENT), jnp.float32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(total // TILE_ROWS, parts),
            in_specs=[*specs, *keys_specs],
            out_specs=pl.BlockSpec((rows, heads, LATENT), lambda i, j, *_: (i * parts + j, 0, 0)),
            scratch_shapes=[pltpu.VMEM((TILE_ROWS, heads, LATENT), jnp.float32),
                            pltpu.VMEM((TILE_ROWS, heads, query[1].shape[-1] - 128), query[1].dtype)],
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary", "arbitrary"),
                                             vmem_limit_bytes=64 * 1024**2, disable_bounds_checks=True),
        name="kimi_mla_sparse_rows",
    )(counts.astype(jnp.int32), *query, *(keys if isinstance(keys, tuple) else (keys,)))


TOKEN_BLOCK = 512  # table rows per copy of the token table's writer
SHARED_TOKENS = 1024  # table rows per window the token gather stages in VMEM_SHARED (two in turn)
SHARED_KEYS = 32  # keys per gather from a staged window and per scatter to the outputs
SHARED_SLOTS = 5  # the token gather's chunks between their gathers' start and their scatters' end
SHARED_AHEAD = 3  # the token gather's chunks gathering at once (fewer than SHARED_SLOTS)
STAGE_KEYS = 256  # the SparseCore's keys in a window from which the token gather stages it
SORT_STREAMS = 4  # waves a step of the token gather's window sort, each with its own window counters
SORT_ROWS = 6  # query rows of index buffers the token gather's sort passes keep in flight or in use
SC_SYNC_FLAGS = 32  # a vector subcore's DMA sync flags (flag 0 and the sync copies' are the compiler's)


def _window_token_rows(window_hbm, table_hbm, scratch, *, base: int, window_block: int):
    """The window's rows of :func:`token_rows_table` from row ``base``, its
    last copy moved back to end at the window's end."""
    window = window_hbm.shape[0]

    def window_row(q):
        return pl.multiple_of(jnp.minimum(q * window_block, window - window_block), token_table.GRANULE)

    token_table.copy_rows(lambda q: window_hbm.at[pl.ds(window_row(q), window_block)], -(-window // window_block),
                          lambda q: pl.multiple_of(base + window_row(q), token_table.GRANULE), window_block,
                          table_hbm, scratch)


def _token_rows_kernel(used_ref, table_hbm, window_hbm, out_hbm, *scratch, block: int, base: int,
                       window_block: int):
    """:func:`token_rows_table` of an FP8 table: its rows ``[0, used)`` in
    copies of ``block`` rows, then the window's."""

    def table_row(q):
        return pl.multiple_of(q * block, block)

    token_table.copy_rows(lambda q: table_hbm.at[pl.ds(table_row(q), block)], (used_ref[0] + block - 1) // block,
                          table_row, block, out_hbm, scratch)
    _window_token_rows(window_hbm, out_hbm, scratch, base=base, window_block=window_block)


def _window_rows_kernel(window_hbm, table_in, table_hbm, *scratch, base: int, window_block: int):
    """:func:`token_rows_table` of a token table: the window's rows, in place."""
    del table_in  # aliased to the output
    _window_token_rows(window_hbm, table_hbm, scratch, base=base, window_block=window_block)


def table_tokens(table) -> int:
    """The token rows of an exchanged FP8 table ``[S, 640]`` or of its token
    table (:func:`token_rows_table`)."""
    return table.shape[0] * 128 // token_table.ROW_WORDS if table.dtype == jnp.int32 else table.shape[0]


def token_rows_table(table, window, used):
    """The token table of an exchanged FP8 table ``[S, 640]`` whose last
    ``W`` rows take ``window`` (FP8 ``[W, 640]``, :func:`window_rows`), from
    the table's rows ``[0, used)`` and the window (the other rows unwritten):
    int32 ``[S * 9 / 8, 128]``: token ``t``'s latent words in row ``t`` (word
    ``j`` its lanes ``[4 j, 4 j + 4)``), and its 16 rope words (lanes ``[512,
    576)``) in row ``S + t // 8``, lanes ``[16 (t % 8), 16 (t % 8) + 16)``
    (:mod:`token_table`). ``table`` may also be such a
    table with its rows ``[0, used)`` written
    (``dsa_prefix_exchange.start_push``'s); then only the window's rows are
    written, in place. Every byte of lanes ``[0, 576)`` is copied as it is."""
    block = TOKEN_BLOCK
    pushed = table.dtype == jnp.int32
    rows = table_tokens(table)
    window_block = min(block, window.shape[0])
    granule = token_table.GRANULE
    if window.shape[0] % granule or (rows - window.shape[0]) % granule or rows < window.shape[0] + block:
        raise ValueError("the token table's copies are whole FP8 row tiles inside the table")
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    out_shape = jax.ShapeDtypeStruct((token_table.rows_of(rows), 128), jnp.int32)
    scratch = token_table.scratch_shapes(block, window.dtype)
    if pushed:
        if table.shape != out_shape.shape:
            raise ValueError("a pushed token table is int32 [S * 9 / 8, 128]")
        return pl.pallas_call(
            functools.partial(_window_rows_kernel, base=rows - window.shape[0], window_block=window_block),
            out_shape=out_shape,
            in_specs=[hbm] * 2,
            out_specs=hbm,
            scratch_shapes=scratch,
            input_output_aliases={1: 0},
            name="kimi_prefill_window_token_rows",
        )(window, table)
    return pl.pallas_call(
        functools.partial(_token_rows_kernel, block=block, base=rows - window.shape[0], window_block=window_block),
        out_shape=out_shape,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[hbm, hbm],
            out_specs=hbm,
            scratch_shapes=scratch,
        ),
        name="kimi_prefill_token_rows",
    )(jnp.reshape(used, (1,)).astype(jnp.int32), table, window)


def _token_keys_kernel(table_hbm, index_hbm, valid_hbm, out_hbm, rope_hbm, shared_latent, shared_rope, presence,
                       entries, offsets, starts, active, staged, end, latent, rope, rows, sems, index_sems,
                       stage_sems, *, subcores: int, workers: int, topk: int):
    """:func:`token_keys` on one vector subcore, whose query rows are ``j
    subcores + subcore`` of its SparseCore's contiguous share of the live
    rows (the rows are in window order, so on a window of several sequences
    each SparseCore's keys stay in its own sequences' table rows, and it stages
    only those windows). Its keys are first sorted by table window (a counting
    sort into ``entries``: a key's row in its window, and its position ``j
    topk + k`` among the subcore's keys). Then each window of
    :data:`SHARED_TOKENS` table rows that holds :data:`STAGE_KEYS` keys of
    the SparseCore is staged once into its VMEM_SHARED (each subcore copies a
    share, the next window's while the keys before it are gathered), and the
    subcore's keys of each window that holds any are gathered from there (or
    from HBM, if it was not staged) :data:`SHARED_KEYS` at a time and
    scattered to their output rows: :data:`SHARED_AHEAD` chunks gathering
    and the rest of :data:`SHARED_SLOTS` scattering, also across a window's
    end (the next window's first gathers start before the last one's are
    waited; a second barrier then frees its buffer for the window after).
    ``latent`` holds the index rows and the windows in use until the gathers
    take it."""
    subcore = jax.lax.axis_index("subcore")
    window, keys, slots, ahead, streams = SHARED_TOKENS, SHARED_KEYS, SHARED_SLOTS, SHARED_AHEAD, SORT_STREAMS
    log_window, log_topk = window.bit_length() - 1, topk.bit_length() - 1
    per_lane = topk // (128 // ROPE_UNIT)
    tokens = table_tokens(table_hbm)
    latent_table = table_hbm.at[pl.ds(0, tokens)]
    rope_table = table_hbm.reshape(-1, ROPE_UNIT).at[pl.ds(tokens * (LATENT // 4) // ROPE_UNIT, tokens)]
    direct = 2  # the source of a window's gathers that is not staged: the table in HBM (else its buffer)
    lane = jax.lax.iota(jnp.int32, SC_LANES)
    waves, groups = topk // SC_LANES, starts.shape[0] // SC_LANES
    scratch = latent.reshape(-1)  # free until the first gather
    index_rows = latent.reshape(-1, topk)  # its first SORT_ROWS rows

    def every(i):
        return jnp.full((SC_LANES,), i, jnp.int32)

    def window_base(w):
        return jnp.minimum(w * window, tokens - window)

    pltpu.sync_copy(valid_hbm, end)
    live = end[...][0] // topk  # the query rows with keys: the first ones
    core_share = -(-live // (workers // subcores))  # the live rows of each SparseCore
    core_first = jax.lax.axis_index("core") * core_share
    core_rows = jnp.clip(live - core_first, 0, core_share)
    subcore_rows = jnp.clip((core_rows - subcore + subcores - 1) // subcores, 0,
                            index_rows_count(index_hbm, topk, workers))
    pass_rows = entries.shape[0] // topk

    def query_row(j):  # the subcore's j-th query row
        return core_first + j * subcores + subcore

    def index_row(j, buffer):
        return pltpu.make_async_copy(index_hbm.at[pl.ds(pl.multiple_of(query_row(j) * topk, topk), topk)],
                                     index_rows.at[buffer], index_sems.at[buffer])

    def each_key(visit, loop, first_row, rows_live):
        """``visit(j, step, waves)`` on the keys of a pass's live rows ``first_row + j``, :data:`SORT_STREAMS`
        vectors a step (``loop`` runs a row's steps)."""

        for ahead in range(SORT_ROWS - 1):

            @pl.when(ahead < rows_live)
            def _():
                index_row(first_row + ahead, ahead).start()

        @pl.loop(0, rows_live)
        def _(j):
            buffer = j % SORT_ROWS
            index_row(first_row + j, buffer).wait()

            @pl.when(j + SORT_ROWS - 1 < rows_live)
            def _():  # into the buffer the last row was read from
                index_row(first_row + j + SORT_ROWS - 1, (j + SORT_ROWS - 1) % SORT_ROWS).start()

            @loop(0, waves // streams)
            def _(step):
                visit(j, step, [index_rows[buffer, pl.ds(pl.multiple_of((step * streams + u) * SC_LANES, SC_LANES),
                                                         SC_LANES)] for u in range(streams)])

    for first_row in range(0, index_rows_count(index_hbm, topk, workers), pass_rows):
        # The subcore's rows in passes of at most pass_rows: a pass's key positions fit an entry's low 16 bits.
        rows_live = jnp.clip(subcore_rows - first_row, 0, pass_rows)
        if first_row:  # every subcore has read the last pass's windows in use and gathered its keys
            plsc.subcore_barrier()

        for u in range(streams):

            @pl.loop(0, groups)
            def _(g):
                offsets[u, pl.ds(pl.multiple_of(g * SC_LANES, SC_LANES), SC_LANES)] = jnp.zeros((SC_LANES,), jnp.int32)

        def count(j, step, waves_idx):  # each stream counts its waves' keys by window
            for u, idx in enumerate(waves_idx):
                w = idx >> log_window
                seen, last = plsc.scan_count(w)
                plsc.addupdate_scatter(offsets.at[u], [w], seen, mask=last)

        each_key(count, functools.partial(plsc.parallel_loop, unroll=2), first_row, rows_live)

        def prefix(g, total):  # window w's keys from starts[w], each stream's after the streams before it
            at = pl.ds(pl.multiple_of(g * SC_LANES, SC_LANES), SC_LANES)
            each = [offsets[u, at] for u in range(streams)]
            window_keys = functools.reduce(jnp.add, each)
            through = plsc.cumsum(window_keys)
            first = total + through - window_keys
            starts[at] = first
            for u in range(streams):
                offsets[u, at] = first
                first = first + each[u]
            return total + through[SC_LANES - 1]

        jax.lax.fori_loop(0, groups, prefix, jnp.int32(0))

        def place(j, step, waves_idx):
            # All streams' offset loads before any store: the streams' offset rows and the entries are disjoint, and
            # in this order their gather/scatter latencies overlap instead of running one stream after another.
            ws = [idx >> log_window for idx in waves_idx]
            counts = [plsc.scan_count(w) for w in ws]
            ats = [plsc.load_gather(offsets.at[u], [w]) for u, w in enumerate(ws)]
            for u, (idx, w, (seen, _), at) in enumerate(zip(waves_idx, ws, counts, ats)):
                entry = ((idx - window_base(w)) << 16) | (j * topk + (step * streams + u) * SC_LANES + lane)
                plsc.store_scatter(entries, [at + seen - 1], entry)
            for u, (w, (seen, last), at) in enumerate(zip(ws, counts, ats)):
                plsc.store_scatter(offsets.at[u], [w], at + seen, mask=last)

        each_key(place, pl.loop, first_row, rows_live)

        # The windows any subcore of the SparseCore has keys in, and those it stages: the same lists on each (its
        # barriers match).
        width = starts.shape[0]

        @pl.loop(0, groups)
        def _(g):
            at = g * SC_LANES + lane
            scratch[pl.ds(pl.multiple_of(g * SC_LANES, SC_LANES), SC_LANES)] = (
                plsc.load_gather(starts, [jnp.minimum(at + 1, width - 1)]) - plsc.load_gather(starts, [at]))

        pltpu.sync_copy(scratch.at[pl.ds(0, width)], presence.at[subcore])
        plsc.subcore_barrier()
        pltpu.sync_copy(presence.reshape(-1), scratch.at[pl.ds(0, subcores * width)])

        def listed(g, counts):  # active: a window w as 2 w + 1 if it is staged, else 2 w
            count, staged_count = counts
            at = pl.multiple_of(g * SC_LANES, SC_LANES)
            window_keys = functools.reduce(jnp.add, [scratch[pl.ds(r * width + at, SC_LANES)] for r in range(subcores)])
            used, stages = window_keys > 0, window_keys >= STAGE_KEYS
            plsc.store_compressed(active.at[pl.ds(count, SC_LANES)], (at + lane) * 2 + stages.astype(jnp.int32),
                                  mask=used)
            plsc.store_compressed(staged.at[pl.ds(staged_count, SC_LANES)], at + lane, mask=stages)
            return (count + plsc.all_reduce_population_count(used)[0],
                    staged_count + plsc.all_reduce_population_count(stages)[0])

        windows, staged_windows = jax.lax.fori_loop(0, groups, listed, (jnp.int32(0), jnp.int32(0)))

        def window_at(i):
            return plsc.load_gather(active, [every(i)])[0]

        def staged_at(s):
            return plsc.load_gather(staged, [every(s)])[0]

        def stage(w, buffer):  # this subcore's share of window w's latent rows and rope rows
            base = window_base(w)
            share, rope_share = window // subcores, window // (128 // ROPE_UNIT) // subcores
            return (pltpu.make_async_copy(table_hbm.at[pl.ds(pl.multiple_of(base + subcore * share, 8), share)],
                                          shared_latent.at[buffer, pl.ds(subcore * share, share)], stage_sems.at[0]),
                    pltpu.make_async_copy(
                        table_hbm.at[pl.ds(
                            pl.multiple_of(tokens + base // (128 // ROPE_UNIT) + subcore * rope_share, 8), rope_share)],
                        shared_rope.at[buffer, pl.ds(subcore * rope_share, rope_share)], stage_sems.at[1]))

        def gathers(source, slot, action):  # source: a staged window's buffer, or direct
            for s in range(direct + 1):
                latent_rows, rope_rows = ((latent_table, rope_table) if s == direct else
                                          (shared_latent.at[s], shared_rope.at[s].reshape(-1, ROPE_UNIT)))
                copies = (pltpu.make_async_copy(latent_rows.at[rows.at[slot, 0]], latent.at[slot], sems.at[0, slot]),
                          pltpu.make_async_copy(rope_rows.at[rows.at[slot, 0]], rope.at[slot], sems.at[1, slot]))

                @pl.when(source == s)
                def _(copies=copies):
                    for copy in copies:
                        getattr(copy, action)()

        def scatters(slot):
            return (pltpu.make_async_copy(latent.at[slot], out_hbm.at[rows.at[slot, 1]], sems.at[2, slot]),
                    pltpu.make_async_copy(rope.at[slot], rope_hbm.reshape(-1, ROPE_UNIT).at[rows.at[slot, 2]],
                                          sems.at[3, slot]))

        def issue(g, first, size, c, source, base):
            """The subcore's chunk ``g``: chunk ``c`` of a window whose ``size`` keys start at ``first`` (its last key
            repeated past them), gathered from ``source`` (the window's first row there ``base``): its rows, and its
            gathers."""
            slot = g % slots

            @pl.when(g >= slots)
            def _():
                for copy in scatters(slot):
                    copy.wait()

            for k in range(keys // SC_LANES):
                at = pl.ds(k * SC_LANES, SC_LANES)
                entry = plsc.load_gather(entries, [first + jnp.minimum(c * keys + k * SC_LANES + lane, size - 1)])
                position = entry & 0xFFFF
                query = query_row(first_row + (position >> log_topk))
                key = position & (topk - 1)
                rows[slot, 0, at] = base + (entry >> 16)
                rows[slot, 1, at] = query * topk + key
                rows[slot, 2, at] = query * topk + key % per_lane * (128 // ROPE_UNIT) + key // per_lane
            gathers(source, slot, "start")

        def land(g, source):  # the subcore's chunk g, gathered from source: its scatters
            slot = g % slots
            gathers(source, slot, "wait")
            for copy in scatters(slot):
                copy.start()

        @pl.when(staged_windows > 0)
        def _():
            for copy in stage(staged_at(0), 0):
                copy.start()

        def run(i, carry):
            """The i-th listed window's keys. ``carry``: the chunks issued and landed before it, the windows staged
            before it, and the last window's source; the chunks in flight (at most ``ahead``) are the last window's,
            landed under this window's first gathers."""
            issued, landed, stages, last = carry
            entry = window_at(i)
            w, staging = entry >> 1, entry & 1
            buffer = stages % 2
            source = jnp.where(staging == 1, buffer, direct)

            @pl.when(staging == 1)
            def _():
                for copy in stage(w, buffer):
                    copy.wait()
                plsc.subcore_barrier()  # the window is staged

            base = jnp.where(staging == 1, 0, window_base(w))
            first = plsc.load_gather(starts, [every(w)])[0]
            size = plsc.load_gather(starts, [every(w + 1)])[0] - first
            chunks = (size + keys - 1) // keys
            tail = issued - landed
            lead = jnp.minimum(ahead - tail, chunks)

            @pl.loop(0, lead)
            def _(c):
                issue(issued + c, first, size, c, source, base)

            @pl.loop(0, tail)
            def _(t):
                land(landed + t, last)

                @pl.when(lead + t < chunks)
                def _():
                    issue(issued + lead + t, first, size, lead + t, source, base)

            @pl.when((staging == 1) & (stages + 1 < staged_windows))
            def _():

                @pl.when(stages > 0)
                def _():
                    plsc.subcore_barrier()  # every subcore is done gathering from the last staged window

                for copy in stage(staged_at(stages + 1), 1 - buffer):
                    copy.start()

            steady = jnp.maximum(chunks - lead - tail, 0)

            @pl.loop(0, steady)
            def _(u):
                land(issued + u, source)
                issue(issued + lead + tail + u, first, size, lead + tail + u, source, base)

            return issued + chunks, issued + steady, stages + staging, source

        issued, landed, _, last = jax.lax.fori_loop(0, windows, run, (jnp.int32(0),) * 4)

        @pl.loop(0, issued - landed)
        def _(t):
            land(landed + t, last)

        for back in range(1, slots + 1):

            @pl.when(issued >= back)
            def _():
                for copy in scatters((issued - back) % slots):
                    copy.wait()


def index_rows_count(index, topk: int, workers: int) -> int:
    """The query rows of each subcore of :func:`token_keys`."""
    return index.shape[0] // (topk * workers)


def token_keys(table, index, end, *, topk: int = 2048):
    """``(latent, rope)``: the token table's (:func:`token_rows_table`) rows
    ``index[:end]`` (``[N]``, ``end`` a multiple of ``topk``) on the
    SparseCores, as they are: int32 ``latent`` ``[N / topk, topk, 128]``, each
    key's latent words (word ``j`` its FP8 lanes ``[4 j, 4 j + 4)``), and int32
    ``rope`` ``[N / topk, topk / 8, 128]``, each key's 16 rope words, key ``m
    topk / 8 + i``'s at row ``i``, lanes ``[16 m, 16 m + 16)``. Query rows from
    ``end`` on may stay unwritten."""
    info = pltpu.get_tpu_info().sparse_core
    workers = info.num_cores * info.num_subcores
    rows = index_rows_count(index, topk, workers)
    tokens = table_tokens(table)
    # Per window (one more for the last one's end): its first key in the subcore's sorted keys.
    width = -(-(-(-tokens // SHARED_TOKENS) + 1) // SC_LANES) * SC_LANES
    if index.shape[0] % (topk * workers) or topk & (topk - 1) or topk % (SC_LANES * SORT_STREAMS):
        raise ValueError("the token gather takes whole query rows on every subcore")
    pass_rows = max(1, min(rows, (1 << 16) // topk))  # a pass's key positions fit an entry's low 16 bits
    if (SHARED_TOKENS & (SHARED_TOKENS - 1) or SHARED_TOKENS > min(tokens, 1 << 15)  # noqa: SIM300
            or SHARED_TOKENS % (info.num_subcores * 128 // ROPE_UNIT * 8)):
        raise ValueError("the token gather's windows are whole 8-row tiles of a power of two rows within the table")
    if not 0 < SHARED_AHEAD < SHARED_SLOTS:
        raise ValueError("the token gather reuses a chunk's slot after its scatters left")
    if SHARED_SLOTS * SHARED_KEYS * LATENT // 4 < max(SORT_ROWS * topk, info.num_subcores * width):  # noqa: SIM300
        raise ValueError("the token gather's latent slots hold its index rows and every subcore's windows in use")
    # Flag 0, the chunks', index rows' and staging semaphores, and the two flags every pass's sync copies reuse.
    if 1 + 4 * SHARED_SLOTS + SORT_ROWS + 2 + 2 > SC_SYNC_FLAGS:
        raise ValueError("the token gather's DMA semaphores and sync copies fit a subcore's sync flags")
    mesh = plsc.VectorSubcoreMesh(num_cores=info.num_cores, num_subcores=info.num_subcores,
                                  core_axis_name="core", subcore_axis_name="subcore")
    latent, rope = pl.kernel(
        functools.partial(_token_keys_kernel, subcores=info.num_subcores, workers=workers, topk=topk),
        out_type=(jax.ShapeDtypeStruct((index.shape[0], LATENT // 4), jnp.int32),
                  jax.ShapeDtypeStruct((index.shape[0] // (128 // ROPE_UNIT), 128), jnp.int32)),
        compiler_params=pltpu.CompilerParams(use_tc_tiling_on_sc=False, needs_layout_passes=False,
                                             disable_bounds_checks=True),
        scratch_types=(pltpu.VMEM_SHARED((2, SHARED_TOKENS, LATENT // 4), jnp.int32),
                       pltpu.VMEM_SHARED((2, SHARED_TOKENS // (128 // ROPE_UNIT), 128), jnp.int32),
                       pltpu.VMEM_SHARED((info.num_subcores, width), jnp.int32),
                       pltpu.VMEM((pass_rows * topk,), jnp.int32),
                       pltpu.VMEM((SORT_STREAMS, width), jnp.int32), pltpu.VMEM((width,), jnp.int32),
                       pltpu.VMEM((width + SC_LANES,), jnp.int32), pltpu.VMEM((width + SC_LANES,), jnp.int32),
                       pltpu.VMEM((SC_LANES,), jnp.int32),
                       pltpu.VMEM((SHARED_SLOTS, SHARED_KEYS, LATENT // 4), jnp.int32),
                       pltpu.VMEM((SHARED_SLOTS, SHARED_KEYS, ROPE_UNIT), jnp.int32),
                       pltpu.VMEM((SHARED_SLOTS, 3, SHARED_KEYS), jnp.int32),
                       pltpu.SemaphoreType.DMA((4, SHARED_SLOTS)), pltpu.SemaphoreType.DMA((SORT_ROWS,)),
                       pltpu.SemaphoreType.DMA((2,))),
        mesh=mesh,
        cost_estimate=pl.CostEstimate(flops=0, transcendentals=0,
                                      bytes_accessed=index.shape[0] * (4 * token_table.ROW_WORDS + USED)),
        name="kimi_token_keys",
    )(table, index.astype(jnp.int32), jnp.full((SC_LANES,), end, jnp.int32))
    return latent.reshape(-1, topk, LATENT // 4), rope.reshape(-1, topk // (128 // ROPE_UNIT), 128)


def attend_rows(query, window_latent, key_value_up, pages, order, select, *, capacity: int, gather,
                runs: int = 64, transposed: bool = False, topk: int = 2048, rows: int = 2, compact: str = "xla",
                words_as_written: bool = False, spread_empty: bool = False, spans=None, compact_cost: bool = False,
                prefix=None, used_rows=None, query_tiles: bool = False, scan: bool = False, ready=None,
                value_kernel: bool = False, key_value_up_t=None):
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
    :func:`token_keys`) in place of ``gather``: the same bytes. ``pages``
    may then also be that token table with its used rows written
    (``dsa_prefix_exchange.start_push``'s).
    ``query_tiles``: the queries absorbed in their producers' layouts
    (:func:`absorb_parts_tiles`; ``query`` may already be that pair).
    ``scan``: :func:`sparse_core_table_rows`'.
    ``ready`` (with ``used_rows``): the token table once the pushed rows have
    landed (``dsa_prefix_exchange.finish_push``), called after the compaction
    so that the copies run under it; the window's rows, disjoint from the
    pushed ones, are written before it.
    ``value_kernel``: W_UV's product in :func:`value_up_kernel` (TPU only), from
    ``key_value_up_t`` (``key_value_up`` transposed, ``[H * 256, 512]``; by
    default transposed here)."""
    if isinstance(query, tuple):
        if not query_tiles:
            raise ValueError("absorbed query parts are absorb_parts_tiles'")
        q = query
        heads, count, _ = query[0].shape
    else:
        count, heads, _ = query.shape
        q = (absorb_parts_tiles if query_tiles else absorb_parts)(query, key_value_up)
    if count % rows:
        raise ValueError("whole kernel steps must divide the rows")
    cached = order[0] * PAGE_CHUNKS * CHUNK
    if used_rows is None:
        if ready is not None:
            raise ValueError("ready waits for a pushed token table: it needs used_rows")
        table, base = gather_table(pages, window_latent)
    else:
        if prefix is None or pages.ndim != 2:
            raise ValueError("used_rows needs prefix and a flat exchanged table")
        window = window_rows(window_latent)
        base = table_tokens(pages) - window.shape[0]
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
        index, _, _, _, counts = sparse_core_table_rows(words, order, capacity=capacity, base=base, zero=zero,
                                                        tile=topk, spread_empty=spread_empty, spans=spans,
                                                        cost=compact_cost, prefix=prefix, scan=scan)
        index, counts = index.reshape(count, topk), jnp.minimum(counts, topk)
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
    if ready is not None:
        table, counts = jax.lax.optimization_barrier((table, counts))
        table = ready(table)
    live = jnp.max(jnp.where(counts > 0, jnp.arange(1, count + 1, dtype=jnp.int32), 0))
    keys = gather(table, index.reshape(-1), live * topk)
    out = mla_sparse_rows(q, keys, counts, rows=rows, tiles=query_tiles)
    if value_kernel:
        if key_value_up_t is None:
            key_value_up_t = key_value_up.T
        return value_up_kernel(out, key_value_up_t).T.reshape(count, heads, -1)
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
# Bytes of a subcore's VMEM the scan kernel's scratch leaves for the compiler's own allocations: a scratch 32 B under
# the capacity overflowed it by 512 B a subcore.
SCAN_VMEM_RESERVE = 4096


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
                            prefix: bool = False, halves: int = 1):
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
    copies (``words_hbm`` in :data:`WORDS_TILE` order) run together (with
    ``halves`` 2, into one of two halves of ``words_vmem`` while the previous
    row runs); its tile goes out while the next row runs. Each
    row's count goes to ``counts_hbm`` (a vector of it at ``(worker, b //
    workers)``) in one copy per subcore at the end."""
    if span_block:
        (words_hbm, spans_hbm, slots_hbm, out_hbm, counts_hbm, words_vmem, slots_vmem, out_vmem, spans_vmem,
         stage_vmem, over_vmem, counts_vmem, sems) = refs
    else:
        (words_hbm, slots_hbm, out_hbm, counts_hbm, words_vmem, slots_vmem, out_vmem, stage_vmem, over_vmem,
         counts_vmem, sems) = refs
    arena_words = capacity // CHUNK
    arena_waves = arena_words // SC_LANES
    waves = width // SC_LANES
    row_tiles = width // WORDS_TILE[1]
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

    def main(arena, origin, words):
        def wave(i, carry):
            count, listed = carry
            at = pl.multiple_of(i * SC_LANES, SC_LANES)
            here = pl.multiple_of(words + at, SC_LANES)
            w = words_vmem[pl.ds(here, SC_LANES)]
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
            words_vmem[pl.ds(here, SC_LANES)] = w
            plsc.store_scatter(over_vmem, [2 * listed + lane], jnp.where(lane == 0, i, run),
                               mask=left & (lane < 2))
            return count + total, listed + left.astype(jnp.int32)

        return wave

    def finish(origin, words_at, listed):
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
                w = plsc.load_gather(words_vmem, [words_at + word])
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
                plsc.store_scatter(words_vmem, [words_at + word], w)
                plsc.store_scatter(over_vmem, [target + 2 * kept + lane], jnp.where(lane == 0, i, run),
                                   mask=left & (lane < 2))
                return kept + left.astype(jnp.int32)

            return 1 - parity, plsc.parallel_loop(0, listed[0], carry=jnp.zeros((SC_LANES,), jnp.int32))(entry)

        jax.lax.while_loop(lambda state: state[1][0] > 0, turn, (jnp.int32(0), listed))

    def row_words(w):
        """Row ``w``'s word copies, into half ``w % halves`` of ``words_vmem``, by tile ranges, and its arena waves."""
        b = w * workers + worker
        # Row b's words lie in the (8, 128) tiles of rows b // 8 * 8 on: one copy per tile.
        tile_rows, tile_words = WORDS_TILE
        row_base = (b // tile_rows * row_tiles * tile_rows + b % tile_rows) * tile_words
        slot = w % halves

        def load(k):
            return pltpu.make_async_copy(words_hbm.at[pl.ds(row_base + k * tile_rows * tile_words, tile_words)],
                                         words_vmem.at[pl.ds(slot * width + k * tile_words, tile_words)],
                                         sems.at[slot])

        if span_block:
            span = spans_vmem[pl.ds(pl.multiple_of(w * SC_LANES, SC_LANES), SC_LANES)]
            lo, hi = span[0], span[1]
            tiles = ((lo * SC_LANES // tile_words, (hi * SC_LANES + tile_words - 1) // tile_words),
                     (arena_words // tile_words, row_tiles))
        else:
            lo, hi = 0, arena_waves
            tiles = ((0, row_tiles),)
        return load, tiles, (lo, hi)

    def start_words(w):
        @pl.when(w * workers + worker < blocks)
        def _():
            load, tiles, _ = row_words(w)
            for first, last in tiles:
                @pl.loop(first, last)
                def _(k):
                    load(k).start()

    if halves == 2:
        start_words(0)

    @pl.loop(0, rounds)
    def row(w):
        b = w * workers + worker
        slot = w % 2

        @pl.when(b < blocks)
        def one():
            offset = b * tile
            load, tiles, (lo, hi) = row_words(w)
            if halves == 1:
                start_words(w)
            for first, last in tiles:
                @pl.loop(first, last)
                def _(k):
                    load(k).wait()

            if halves == 2:
                start_words(w + 1)  # into the half the previous row ran in

            @pl.when(w >= 2)
            def _():
                flush(slot, offset - 2 * workers * tile).wait()

            origin = slot * tile
            carry = (jnp.zeros((SC_LANES,), jnp.int32), jnp.zeros((SC_LANES,), jnp.int32))
            words = pl.multiple_of(w % halves * width, WORDS_TILE[1])
            carry = plsc.parallel_loop(lo, hi, unroll=2, carry=carry)(main(True, origin, words))
            count, listed = plsc.parallel_loop(arena_waves, waves, unroll=2, carry=carry)(main(False, origin, words))
            finish(origin, words, listed)
            counts_vmem[pl.ds(pl.multiple_of(w * SC_LANES, SC_LANES), SC_LANES)] = count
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

    pltpu.sync_copy(counts_vmem, counts_hbm.at[pl.ds(worker * rounds * SC_LANES, rounds * SC_LANES)])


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
    [B], tiles [B], total, counts [B])``, row ``b``'s ``counts[b]`` rows in one
    tile from ``b * tile`` in an unspecified order, padded with the
    :data:`ZERO_ROWS` zero rows from ``zero`` in turn, an arena column ``c`` at
    row ``order[1 + c // 512] * 512 + c % 512`` and a window column at ``base +
    c - capacity``. ``spread_empty``:
    see :func:`_table_rows_kernel`. ``spans`` (:func:`row_spans`): the arena
    waves read per row, outside of which its arena words must be zero (default:
    all). ``cost``: the call states a cost estimate. ``prefix``: ``(need,
    rows)`` of an exchanged table (``dsa_prefix_exchange.plan``) in place of
    ``order``'s pages. ``scan``: the same rows by
    :func:`_table_rows_scan_kernel`."""
    words = jnp.pad(words, ((0, 0), (0, -words.shape[1] % (WORDS_TILE[1] if scan else SC_LANES))))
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
        # The words in their tiles' order: the same bytes as [B, W] (no copy), where a flat row-major view is a copy.
        tile_rows, tile_words = WORDS_TILE
        tiled = jnp.pad(jax.lax.bitcast_convert_type(words, jnp.int32), ((0, -blocks % tile_rows), (0, 0)))
        operands = [tiled.reshape(-1, tile_rows, width // tile_words, tile_words).transpose(0, 2, 1, 3).reshape(-1)]
        scratch = [pltpu.VMEM((slots.shape[0],), jnp.int32), pltpu.VMEM((2 * tile,), jnp.int32)]
        if spans is not None:
            by_worker = jnp.pad(spans.astype(jnp.int32), ((0, rounds * workers - blocks), (0, SC_LANES - 2)))
            operands.append(by_worker.reshape(rounds, workers, SC_LANES).transpose(1, 0, 2).reshape(-1))
            scratch.append(pltpu.VMEM((rounds * SC_LANES,), jnp.int32))
        scratch += [pltpu.VMEM((width // SC_LANES + SC_LANES,), jnp.int32),
                    pltpu.VMEM((2 * (2 * (width // SC_LANES) + SC_LANES),), jnp.int32),
                    pltpu.VMEM((rounds * SC_LANES,), jnp.int32)]
        # A second words buffer (the next row's copies under this row) where both fit in a subcore's VMEM.
        used = sum(math.prod(buffer.shape) for buffer in scratch)
        halves = 2 if (2 * width + used) * 4 + SCAN_VMEM_RESERVE <= info.vmem_capacity_bytes else 1
        scratch = [pltpu.VMEM((halves * width,), jnp.int32), *scratch, pltpu.SemaphoreType.DMA((4,))]
        rows, by_worker = pl.kernel(
            functools.partial(_table_rows_scan_kernel, blocks=blocks, width=width, tile=tile, capacity=capacity,
                              base=base, zero=zero, workers=workers, subcores=info.num_subcores,
                              spread_empty=spread_empty, span_block=span_block, prefix=prefix is not None,
                              halves=halves),
            out_type=(jax.ShapeDtypeStruct((blocks * tile,), jnp.int32),
                      jax.ShapeDtypeStruct((workers * rounds * SC_LANES,), jnp.int32)),
            compiler_params=pltpu.CompilerParams(disable_bounds_checks=True, needs_layout_passes=False),
            scratch_types=tuple(scratch),
            mesh=mesh,
            cost_estimate=estimate,
            name="kimi_sparse_table_rows",
        )(*operands, slots)
        counts = by_worker.reshape(workers, rounds, SC_LANES)[:, :, 0].T.reshape(-1)[:blocks]
        return rows, offsets, tiles, ends[-1], counts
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
    counts = jnp.sum(jax.lax.population_count(words), axis=1).astype(jnp.int32)
    return rows, offsets, tiles, ends[-1], counts
