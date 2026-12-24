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
"""Kimi-K3.1's prefill top-k selection on a stage core as one Pallas kernel
(:func:`select_words`): a core's window rows score their own sequence's
cached tokens and window tokens, select their ``index_topk`` best and pack
the selection as the flash kernel's words, with work bounded by each
sequence's real context, not the arena's capacity.

A grid step takes up to :data:`MOST_ROWS` consecutive window rows (one
sequence, or padding past it; :func:`row_steps`). Scores go to a VMEM buffer
as FP32 values (an invalid candidate is -inf; a score is finite), which
order and tie as the int32 keys the bisections count (``key ^ INT32_MIN``
of ``dsa_prefill.order_keys``, invalid ``INT32_MIN``), in compact columns:
the arena columns ``[a0, a1)`` around the sequence's cached range
(``GROUP``-aligned), then every window column. A score is
``2^(e - 127) * sum_h w_h ReLU(q_h . k)`` with the key's FP8 codes
straight from its gathered index page (the power-of-two scale commutes with
every rounding), each product's logits reduced as the MXU returns them with
the heads summed in a pairwise tree (:func:`_reduce_group`). The threshold
is the bisection of ``dsa_prefill.topk_threshold`` over each lane's 32
largest keys per row in each of two lists (alternate 2048-column units,
merged while the next pages score), or over the compact columns for each
8-row group holding a row where a lane may have dropped a key at or above
it; ties at it go to the
lower column (a lane prefix sum per group); each ``GROUP`` columns' bits pack
into 128 words by one MXU product with a power-of-two matrix (16 bits per
product column, exact in FP32). The step stages its rows' words of its
sequence's arena range and of the window, and copies them to their places in
the rows' words, every other arena word from a zero tile.
"""

from __future__ import annotations

import contextlib
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental import xla_metadata
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.kimi_k3.config import active as _config
from vllm_torchtpu.megakernel.kimi_k3.dsa import INDEX_DIM, INDEX_HEADS
from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_cache

ROWS = 8  # the fewest window rows a grid step selects for: one sublane tile
MOST_ROWS = 64  # the most window rows a grid step selects for (:func:`row_steps`)
LANES = 128
GROUP = 4096  # columns one packing product covers: 128 words
KEPT = GROUP // LANES  # the largest keys a row keeps per lane
TILE = 512  # columns a bisection loop step reads
RING = 32  # index pages in flight
ZERO_WORDS = 2048  # a zero tile's words: the copies that write the arena words a step's stage leaves out
STAGE_COPY_WORDS = 4096  # the most words one copy of a step's staged arena words takes
PACK_ROWS = 256  # bit rows (a step's rows times its groups) a pack loop step multiplies at once
BISECT_UNROLL = 1  # kept-key bisection passes a loop step takes (a power of two)
FLAG_GROUPS = 8  # column groups a ranked pack's tie flag loop step reduces
INT32_MIN = -(2**31)


def pack_matrix() -> np.ndarray:
    """``[GROUP, 2 LANES]``: a group's bits (column ``c``: word ``c // 32``,
    bit ``c % 32``) times their powers of two, summed per word: bits
    ``0..15`` of word ``w`` into column ``w``, bits ``16..31`` into column
    ``LANES + w`` (each sum below ``2^16``, exact in FP32)."""
    column = np.arange(GROUP)
    word, bit = column // 32, column % 32
    matrix = np.zeros((GROUP, 2 * LANES), np.float32)
    matrix[column, word + LANES * (bit >= 16)] = 2.0 ** (bit % 16)
    return matrix


def _tree(values):
    """The pairwise sum of ``values`` (a power-of-two count): ``(v0 + v1) +
    (v2 + v3)``, and so on up."""
    while len(values) > 1:
        values = [values[i] + values[i + 1] for i in range(0, len(values), 2)]
    return values[0]


def _logits(queries, keys, skip=()):
    """``[block * 32, LANES]`` FP32: every head's and row's ``q_h . k``."""
    if "fp8" in skip:
        keys = keys.astype(jnp.bfloat16)
    return jax.lax.dot_general(queries, keys, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)


def _reduce_group(logits, weights, group, skip=()):
    """``[ROWS, LANES]`` FP32: row sums of ``w_h ReLU(logit_h)`` for the 8-row
    group ``group`` of logits (:func:`_logits`) whose query rows are ordered by
    8-row group, then head (head ``h`` of group ``g`` at rows ``(32 g + h) * 8
    ..``; ``weights`` the same layout), the heads summed in a pairwise tree."""
    at = group * INDEX_HEADS * ROWS
    if "heads" in skip:
        return logits[at:at + ROWS]
    return _tree([jnp.maximum(logits[at + h * ROWS:at + (h + 1) * ROWS], 0.0)
                  * weights[at + h * ROWS:at + (h + 1) * ROWS] for h in range(INDEX_HEADS)])


PIPELINE_POPS = 4096  # MXU result pops a pipelined score loop step takes, at least


def pipeline_pages(block: int, page_tokens: int) -> int:
    """Index pages a pipelined score loop step takes at ``block`` rows a
    step (a power of two): about :data:`PIPELINE_POPS` MXU result pops, so
    the MXU latency at each step's start is a small part of the step, and
    at least a ``GROUP`` of columns (two whole merge units)."""
    pops = block * INDEX_HEADS * page_tokens // 1024
    return max(1 << max(0, (PIPELINE_POPS // pops).bit_length() - 1), GROUP // page_tokens)


def pipeline_ring(block: int, page_tokens: int) -> int:
    """Index pages in flight in the pipelined score loop: two step pairs'
    pages, at least ``RING``."""
    return max(RING, 4 * pipeline_pages(block, page_tokens))


WINDOW_CHUNKS = 4  # window 128-column products a pipelined window loop step takes


def _compare_exchange(values, high, low):
    """Order ``values[high] >= values[low]`` elementwise (in place)."""
    a, b = values[high], values[low]
    values[high], values[low] = jnp.maximum(a, b), jnp.minimum(a, b)


def odd_even_network(n: int) -> list[tuple[int, int]]:
    """Batcher's odd-even merge sort of ``n`` (a power of two) values as
    comparators ``(i, j)``, ``i < j``: 191 for 32 values (a bitonic sort takes
    240)."""
    def merge(lo, size, stride):
        step = stride * 2
        if step < size:
            yield from merge(lo, size, step)
            yield from merge(lo + stride, size, step)
            yield from ((i, i + stride) for i in range(lo + stride, lo + size - stride, step))
        else:
            yield lo, lo + stride

    def sort(lo, hi):
        if hi > lo:
            mid = lo + (hi - lo) // 2
            yield from sort(lo, mid)
            yield from sort(mid + 1, hi)
            yield from merge(lo, hi - lo + 1, 1)

    return list(sort(0, n - 1))


def _odd_even_sort(values):
    """``values`` (a power-of-two list of equal-shape arrays) sorted
    elementwise in descending order: :func:`odd_even_network`."""
    values = list(values)
    for i, j in odd_even_network(len(values)):
        _compare_exchange(values, i, j)
    return values


def _merge_top(kept, incoming):
    """The elementwise top ``len(kept)`` of two descending lists (``incoming``
    at most as long, as if padded with -inf), descending: a bitonic
    half-cleaner, then a bitonic merge."""
    n = len(kept)
    values = [jnp.maximum(kept[i], incoming[n - 1 - i]) if n - 1 - i < len(incoming) else kept[i]
              for i in range(n)]
    span = n // 2
    while span:
        for i in range(n):
            if i ^ span > i:
                _compare_exchange(values, i, i ^ span)
        span //= 2
    return values


NEG_INF_KEY = -0x7F800001  # the order key of -inf


def _key_floats(keys):
    """FP32 values ordered as int32 order ``keys`` (one op per max or min,
    against two for int32), invalid keys as -inf."""
    bits = jnp.maximum(keys, NEG_INF_KEY)
    return pltpu.bitcast(jnp.where(bits < 0, bits ^ 0x7FFFFFFF, bits), jnp.float32)


def _float_keys(values):
    """The order keys of :func:`_key_floats` values (-0 as +0, -inf invalid
    again)."""
    bits = pltpu.bitcast(values, jnp.int32)
    bits = jnp.where(bits == INT32_MIN, 0, bits)
    keys = jnp.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    return jnp.where(keys == NEG_INF_KEY, INT32_MIN, keys)


def _unit_runs(n, most):
    """``[(repeat, units, done)]``: ``n`` 128-word units as copies of
    ``most`` (a power of two) units repeated, then one copy of each smaller
    power of two that ``n``'s remainder holds; ``done`` the units before a
    run's first copy."""
    runs, done, units = [], 0, most
    while units >= 1:
        repeat = n // most if units == most else (n % most & units) // units
        runs.append((repeat, units, done))
        done = done + repeat * units
        units //= 2
    return runs


def _phase(name, on):
    """Open an XProf scope named ``name`` over the kernel code that follows
    (``KernelConfig.phase_scopes``); close it with ``__exit__``."""
    scope = jax.named_scope(name) if on else contextlib.nullcontext()
    scope.__enter__()
    return scope


def _kernel(order_ref, segment_ref, length_ref, position_ref, q_ref, w_ref, hm_ref, window_ref, window_scale_ref,
            pack_ref, pages_hbm, out_hbm, scores, maxima, pages, page_sems, stage, out_sems, flag_vmem, flag_smem,
            flag_sem, staged_even, staged_odd, scales_even, scales_odd, thresholds, zeros, recent_a, recent_b,
            kept_ref, kept_keys, *, count, tokens, capacity, page_tokens, topk, block=ROWS, skip=(), scopes=False):
    b = pl.program_id(0)
    length = length_ref[0]

    def sequence(step):
        """Grid step ``step``'s first row and its rows' sequence's ``(offset,
        end, base, cached)``; ``base`` and ``cached`` zero where its rows are
        padding."""
        first = position_ref[step * block]
        offset = base = cached = end = jnp.int32(0)
        for s in range(count):
            start, size = segment_ref[s], segment_ref[count + s]
            inside = (start <= first) & (first < start + size)
            offset = jnp.where(inside, start, offset)
            end = jnp.where(inside, start + size, end)
            base = jnp.where(inside, segment_ref[3 * count + s], base)
            cached = jnp.where(inside, segment_ref[4 * count + s], cached)
        cached = jnp.where(first < jnp.minimum(end, length), cached, 0)
        return first, offset, end, jnp.where(cached > 0, base, 0), cached

    first, offset, end, base, cached = sequence(b)
    stop = jnp.minimum(end, length)  # rows from here on are padding
    block_live = first < stop
    a0 = jnp.where(cached > 0, base // GROUP * GROUP, 0)
    a1 = jnp.where(cached > 0, (base + cached + GROUP - 1) // GROUP * GROUP, 0)
    arena = a1 - a0
    window_columns = -(-tokens // GROUP) * GROUP  # the window region, padded to whole groups
    columns = arena + window_columns
    span = scores.shape[1] - window_columns  # the arena columns a step holds, as its stage their words
    rows = first + jax.lax.broadcasted_iota(jnp.int32, (block, 1), 0)
    live = rows < stop
    lane = jax.lax.broadcasted_iota(jnp.int32, (block, LANES), 1)
    queries = q_ref[...].reshape(block * INDEX_HEADS, INDEX_DIM)
    weights = w_ref[...]
    invalid = jnp.full((block, LANES), -jnp.inf, jnp.float32)

    # The arena edges around the cached range, and every window column, start invalid.
    @pl.loop(0, (base - a0) // LANES)
    def _(c):
        scores[:, pl.ds(pl.multiple_of(c * LANES, LANES), LANES)] = invalid

    @pl.loop((base + cached - a0) // LANES, arena // LANES)
    def _(c):
        scores[:, pl.ds(pl.multiple_of(c * LANES, LANES), LANES)] = invalid

    @pl.loop(0, window_columns // LANES)
    def _(c):
        scores[:, pl.ds(pl.multiple_of(arena + c * LANES, LANES), LANES)] = invalid

    phase = _phase("select_score", scopes)

    # The cached tokens, page by page from the gathered index pages.
    def cached_pages(cached):
        return jnp.where("score" in skip, 0, cached // page_tokens)

    count_pages = cached_pages(cached)

    def copy(j, slot, sem, base=base):
        page = order_ref[1 + base // page_tokens + j]
        return pltpu.make_async_copy(pages_hbm.at[page], pages.at[slot], page_sems.at[sem])

    dma = "dma" not in skip

    ring = pages.shape[0]
    # The step pairs' pages signal their pair's semaphore (ring + the pair's
    # place among the ring's pairs), so a pair waits once; the pages after
    # them their slot's.
    pair_pages = 2 * pipeline_pages(block, page_tokens)
    ring_pairs = ring // pair_pages
    paired = count_pages & -pair_pages

    def page_sem(p, paired=paired):
        pair_slot = jax.lax.shift_right_logical(p, pair_pages.bit_length() - 1) & (ring_pairs - 1)
        return jnp.where(p < paired, ring + pair_slot, p & (ring - 1))

    def fill_ring(step_base, step_pages):
        """Start a step's first page copies, as many as the ring holds."""
        @pl.loop(0, jnp.minimum(step_pages, ring) if dma else 0)
        def _(j):
            copy(j, j, page_sem(j, step_pages & -pair_pages), step_base).start()

    # The first step fills its own ring; each later step's ring was filled by the step before it.
    @pl.when(b == 0)
    def _():
        fill_ring(base, count_pages)

    chunks_per_page = page_tokens // LANES
    groups_per_block = block // ROWS

    def group_rows(g):
        return pl.ds(g * ROWS, ROWS)

    last = jnp.minimum(first + block, stop) - 1
    window_end = jnp.where(block_live & ("score" not in skip), last // LANES + 1, offset // LANES)

    def ring_slot(p):
        return p & (ring - 1)

    def ring_wait(slot):
        if dma:
            pltpu.make_async_copy(pages_hbm.at[0], pages.at[slot], page_sems.at[slot]).wait()

    def ring_fetch(p, slot):
        @pl.when(dma & (p + ring < count_pages))
        def _():
            copy(p + ring, slot, page_sem(p + ring)).start()

    def pair_wait(k):
        """Step pair ``k``'s pages, one wait (none where the index pages are
        fewer than a pair's: then no sequence has a step pair)."""
        if dma and pages_hbm.shape[0] >= pair_pages:
            slot = ring_slot(k * pair_pages)
            pltpu.make_async_copy(pages_hbm.at[pl.ds(0, pair_pages)], pages.at[pl.ds(slot, pair_pages)],
                                  page_sems.at[ring + (k & (ring_pairs - 1))]).wait()

    def score_page(p, slot, recent=None, at=0):
        """Page ``p``'s scores (in ring slot ``slot``), each product's
        logits reduced as the MXU returns them; with ``recent``, the same
        scores also at its column ``at`` on."""
        for c in range(0, chunks_per_page, 2):
            keys = pltpu.bitcast(pages[slot, pl.ds(LANES * c, 2 * LANES), :], jnp.float8_e4m3fn)
            logits = _logits(queries, keys, skip)
            for d in range(2):
                exponents = pages[slot, pl.ds(page_tokens + c + d, 1), :].astype(jnp.int32)
                scale = pltpu.bitcast(exponents << 23, jnp.float32)
                column = pl.multiple_of(base - a0 + p * page_tokens + LANES * (c + d), LANES)
                part = logits[:, d * LANES:(d + 1) * LANES]
                for g in range(groups_per_block):
                    value = jnp.where(live[g * ROWS:(g + 1) * ROWS], _reduce_group(part, weights, g, skip) * scale,
                                      -jnp.inf)
                    scores[group_rows(g), pl.ds(column, LANES)] = value
                    if recent is not None:
                        recent[group_rows(g), pl.ds(at + LANES * (c + d), LANES)] = value

    unroll = pipeline_pages(block, page_tokens)
    step_chunks = unroll * chunks_per_page
    if step_chunks < KEPT or step_chunks % KEPT:
        raise ValueError(f"a step of {step_chunks} chunks is not whole {KEPT}-chunk units")
    merges = "bisect" not in skip
    bins = 2  # kept lists per lane
    unit_chunks = KEPT // bins  # chunks a merge takes
    step_units = step_chunks // unit_chunks

    def merge_unit(source, g, chunk, kept_bin):
        """Merge chunks ``chunk ..`` (``unit_chunks``) of rows ``g``'s
        FP32 scores ``source`` into kept list ``kept_bin``."""
        incoming = [source(g, chunk + t) for t in range(unit_chunks)]
        at = kept_bin * KEPT
        kept = [kept_ref[group_rows(g), pl.ds((at + t) * LANES, LANES)] for t in range(KEPT)]
        for t, value in enumerate(_merge_top(kept, _odd_even_sort(incoming))):
            kept_ref[group_rows(g), pl.ds((at + t) * LANES, LANES)] = value

    def recent_chunks(recent):
        return lambda g, t: recent[group_rows(g), pl.ds(t * LANES, LANES)]

    def merge_recent_unit(recent, u):
        """Unit ``u`` of a step's ``recent`` values into kept list ``u % 2``
        (a step holds an even count of units)."""
        if merges:
            for g in range(groups_per_block):
                merge_unit(recent_chunks(recent), g, u * unit_chunks, u % 2)

    def score_step(i, recent=None, previous=None, waited=False):
        """Step ``i``'s pages (``waited``: their pair's wait is done), each
        unit merged as soon as its pages are scored but the last, which the
        next step merges (``previous``)."""
        first_page, first_slot = i * unroll, ring_slot(i * unroll)  # unroll divides the ring: no wrap inside a step
        for j in range(0 if waited else unroll):
            ring_wait(first_slot + j)
        if previous is not None:
            merge_recent_unit(previous, step_units - 1)
        merged = 0
        for j in range(unroll):
            score_page(first_page + j, first_slot + j, recent, j * page_tokens)
            ring_fetch(first_page + j, first_slot + j)
            if recent is not None:
                while merged < min((j + 1) * chunks_per_page // unit_chunks, step_units - 1):
                    merge_recent_unit(recent, merged)
                    merged += 1

    # Step pairs: a step scores into one recent buffer and merges the
    # other's last unit (the step before it), so the merge's vector work
    # overlaps this step's products; the first step merges -inf.
    empty = jnp.full((ROWS, LANES), -jnp.inf, jnp.float32)
    for g in range(groups_per_block):
        for t in range(bins * KEPT):
            kept_ref[group_rows(g), pl.ds(t * LANES, LANES)] = empty
        for t in range(step_chunks - unit_chunks, step_chunks):
            recent_b[group_rows(g), pl.ds(t * LANES, LANES)] = empty
    pairs = count_pages // (2 * unroll)

    @pl.loop(0, pairs)
    def _(k):
        pair_wait(k)
        score_step(2 * k, recent_a, recent_b, waited=True)
        score_step(2 * k + 1, recent_b, recent_a, waited=True)

    @pl.when(pairs > 0)
    def _():
        merge_recent_unit(recent_b, step_units - 1)

    @pl.loop(2 * pairs, count_pages // unroll)
    def _(i):
        score_step(i)

    @pl.loop(count_pages // unroll * unroll, count_pages)
    def _(p):
        ring_wait(ring_slot(p))
        score_page(p, ring_slot(p))
        ring_fetch(p, ring_slot(p))

    # Every page is scored: the next step's first pages load under this step's window, threshold and pack.
    @pl.when(b + 1 < pl.num_programs(0))
    def _():
        _, _, _, next_base, next_cached = sequence(b + 1)
        fill_ring(next_base, cached_pages(next_cached))

    def score_window(c):
        """Window chunk ``c``'s scores (causal: columns up to each row)."""
        keys = window_ref[pl.ds(pl.multiple_of(c * LANES, LANES), LANES), :]
        logits = _logits(queries, keys, skip)
        column = c * LANES + lane[:ROWS]
        for g in range(groups_per_block):
            value = _reduce_group(logits, weights, g, skip)
            ok = live[g * ROWS:(g + 1) * ROWS] & (column >= offset) & (column <= rows[g * ROWS:(g + 1) * ROWS])
            scores[group_rows(g), pl.ds(pl.multiple_of(arena + c * LANES, LANES), LANES)] = jnp.where(
                ok, value, -jnp.inf)

    window_start = offset // LANES
    window_steps = jnp.maximum(window_end - window_start, 0) // WINDOW_CHUNKS

    @pl.loop(0, window_steps)
    def _(i):
        for j in range(WINDOW_CHUNKS):
            score_window(window_start + i * WINDOW_CHUNKS + j)

    @pl.loop(window_start + window_steps * WINDOW_CHUNKS, window_end)
    def _(c):
        score_window(c)

    phase.__exit__(None, None, None)
    phase = _phase("select_threshold", scopes)

    # The k-th largest key: bisection over the key bits (unsigned domain).
    groups = jnp.where("bisect" in skip, 0, columns // GROUP)

    def count_where(test):
        """Per row, the columns whose key passes ``test``: a sweep of
        ``GROUP`` columns a loop step."""
        def step(g, acc):
            for t in range(GROUP // TILE):
                block = scores[:, pl.ds(pl.multiple_of(g * GROUP + t * TILE, TILE), TILE)]
                acc = acc + test(_float_keys(block)).astype(jnp.int32)
            return acc

        acc = jax.lax.fori_loop(0, groups, step, jnp.zeros((block, TILE), jnp.int32))
        return jnp.sum(acc, axis=1, keepdims=True)

    def count_at_least(threshold):
        return count_where(lambda tile: tile >= threshold)

    def bisect(i, tau):
        candidate = tau | (jnp.int32(1) << (31 - i))
        return jnp.where(count_at_least(candidate ^ INT32_MIN) >= topk, candidate, tau)

    def to_scalar(value):
        """A ``[block, 1]`` int32's minimum as a scalar (through SMEM)."""
        flag_vmem[...] = jnp.broadcast_to(jnp.min(value, axis=0, keepdims=True), (block, LANES))
        flag_copy = pltpu.make_async_copy(flag_vmem, flag_smem, flag_sem.at[0])
        flag_copy.start()
        flag_copy.wait()
        return flag_smem[0, 0]

    def exact_threshold():
        """``(tau, quota, ties)`` from every column: bisection."""
        start, tau = jnp.int32(0), jnp.zeros((block, 1), jnp.int32)
        tau = jax.lax.fori_loop(start, 32, bisect, tau) ^ INT32_MIN
        quota = topk - count_where(lambda tile: tile > tau)
        ties = count_where(lambda tile: (tile == tau) & (tile > INT32_MIN))
        return tau, quota, ties

    def row_groups_fall_back(dropped, values, top):
        """The thresholds from the kept keys, then exact ones (a bisection
        of every column) for each 8-row group holding a row that may have
        dropped a key; the other rows' kept thresholds are already exact (no
        key at or above them was dropped). The bisection starts at the high
        bits every row of the group shares between its kept threshold and
        ``max(top, kept threshold)`` (``top``: each row's largest 32nd kept
        key): its exact threshold lies between the two (above ``top`` every
        key is kept). Returns whether some row's ties overflow its quota, as
        a scalar: with the drop flags where no group falls back."""
        for i, value in enumerate(values):
            thresholds[i] = jnp.broadcast_to(value, (block, LANES))
        unknown = values[0] ^ jnp.maximum(top, values[0])
        overflow = -(values[2] > values[1]).astype(jnp.int32)
        flag_vmem[...] = jnp.where(lane == 0, dropped, jnp.where(lane == 1, unknown, overflow))
        flag_copy = pltpu.make_async_copy(flag_vmem, flag_smem, flag_sem.at[0])
        flag_copy.start()
        flag_copy.wait()

        @pl.loop(0, block // ROWS)
        def _(j):
            lo = pl.multiple_of(j * ROWS, ROWS)
            rows = pl.ds(lo, ROWS)

            def count_rows(test):
                def step(g, acc):
                    for t in range(GROUP // TILE):
                        tile = scores[rows, pl.ds(pl.multiple_of(g * GROUP + t * TILE, TILE), TILE)]
                        acc = acc + test(_float_keys(tile)).astype(jnp.int32)
                    return acc

                acc = jax.lax.fori_loop(0, groups, step, jnp.zeros((ROWS, TILE), jnp.int32))
                return jnp.sum(acc, axis=1, keepdims=True)

            def bisect_rows(i, tau):
                candidate = tau | (jnp.int32(1) << (31 - i))
                threshold = candidate ^ INT32_MIN
                return jnp.where(count_rows(lambda tile: tile >= threshold) >= topk, candidate, tau)

            group_dropped = sum(flag_smem[lo + r, 0] for r in range(ROWS))

            @pl.when((group_dropped > 0) & ("fallback" not in skip))
            def _():
                # The group's highest bit unknown to some row (unsigned), and the bits above it every row knows.
                widest = functools.reduce(jnp.maximum, [flag_smem[lo + r, 1] ^ INT32_MIN for r in range(ROWS)])
                widest = widest ^ INT32_MIN
                known = sum((jax.lax.shift_right_logical(widest, jnp.int32(31 - i)) == 0).astype(jnp.int32)
                            for i in range(32))
                high = jnp.where(known >= 32, -1, ~jax.lax.shift_right_logical(jnp.int32(-1), jnp.minimum(known, 31)))
                start = (thresholds[0, rows, :][:, :1] ^ INT32_MIN) & high
                tau = jax.lax.fori_loop(known, 32, bisect_rows, start) ^ INT32_MIN
                quota = topk - count_rows(lambda tile: tile > tau)
                ties = count_rows(lambda tile: (tile == tau) & (tile > INT32_MIN))
                for i, value in enumerate((tau, quota, ties)):
                    thresholds[i, rows, :] = jnp.broadcast_to(value, (ROWS, LANES))

        # A group's exact thresholds replace its kept ones: their overflow, through SMEM again.
        @pl.when((sum(flag_smem[r, 0] for r in range(block)) > 0) & ("fallback" not in skip))
        def _():
            to_scalar(-(thresholds[2][:, :1] > thresholds[1][:, :1]).astype(jnp.int32))

        return functools.reduce(jnp.minimum, [flag_smem[r, 2] for r in range(block)]) < 0

    # Each lane's 32 largest keys per row in each of two kept lists (the
    # score loop merges each step's 16-chunk units, alternately into each
    # list; the columns after the step pairs' up to the last scored window
    # chunk are merged here, two units a loop step, the chunks at or past
    # its end -inf: every column after it is invalid). Their k-th
    # largest is the threshold unless some lane dropped a valid key at or
    # above it (a list's 32nd kept key valid and not below it); then the
    # row's 8-row group bisects every column.
    tail = (base - a0) // LANES + 2 * pairs * step_chunks
    end, held = arena // LANES + window_end, scores.shape[1] // LANES

    def score_chunk(g, c):
        value = scores[group_rows(g), pl.ds(pl.multiple_of(jnp.minimum(c, held - 1) * LANES, LANES), LANES)]
        return jnp.where(c < end, value, -jnp.inf)

    @pl.loop(0, jnp.where(merges, (jnp.maximum(end - tail, 0) + bins * unit_chunks - 1) // (bins * unit_chunks), 0))
    def _(u):
        for g in range(groups_per_block):
            for kept_bin in range(bins):
                merge_unit(score_chunk, g, tail + (u * bins + kept_bin) * unit_chunks, kept_bin)

    # Bounds on the bisection's k-th largest kept key: every lane keeps at least ``rank`` keys at or above its
    # ``rank``-th largest kept key and fewer than ``rank`` above it, so ``128 rank >= topk > 128 (rank - 1)`` puts
    # the threshold between the lanes' smallest and largest ``rank``-th (``low``, ``high``).
    rank = -(-topk // LANES)

    def ranked_values(g):
        """Rows ``g``'s ``rank``-th largest kept value per lane: the largest
        of ``min(a-th of list 0, (rank - a)-th of list 1)`` (both lists
        descending)."""
        def at(kept_bin, t):
            return kept_ref[group_rows(g), pl.ds((kept_bin * KEPT + t) * LANES, LANES)]

        terms = []
        for a in range(max(0, rank - KEPT), min(rank, KEPT) + 1):
            parts = ([at(0, a - 1)] if a else []) + ([at(1, rank - a - 1)] if rank - a else [])
            terms.append(functools.reduce(jnp.minimum, parts))
        return functools.reduce(jnp.maximum, terms)

    # Lane-wide (a row's bound in every lane), as each pass compares them.
    if rank > bins * KEPT:  # fewer kept keys than topk: the bisection keeps no bit
        low = high = jnp.full((block, LANES), INT32_MIN, jnp.int32)
    else:
        values = [ranked_values(g) for g in range(groups_per_block)]
        low, high = (_float_keys(jnp.concatenate([jnp.broadcast_to(reduce(v, axis=1, keepdims=True), (ROWS, LANES))
                                                  for v in values])) for reduce in (jnp.min, jnp.max))
    width = high - low  # unsigned
    # The 2-bit digits of the block's widest range (one more where its FP32 rounds up to a power of two) to SMEM,
    # under the key conversion.
    widest = jnp.max(jax.lax.shift_right_logical(width, 1).astype(jnp.float32), axis=0, keepdims=True)
    width_bits = jnp.clip(jax.lax.shift_right_logical(pltpu.bitcast(widest, jnp.int32), 23) - 125, 1, 32)
    flag_vmem[pl.ds(0, ROWS), :] = jnp.broadcast_to(jax.lax.shift_right_logical(width_bits + 1, 1), (ROWS, LANES))
    digits_copy = pltpu.make_async_copy(flag_vmem.at[pl.ds(0, ROWS)], flag_smem.at[pl.ds(0, ROWS)], flag_sem.at[0])
    digits_copy.start()

    # The kept values' int32 order keys in VMEM, which each bisection step reads.
    for i in range(bins * KEPT):
        for g in range(groups_per_block):
            kept_keys[group_rows(g), pl.ds(i * LANES, LANES)] = _float_keys(
                kept_ref[group_rows(g), pl.ds(i * LANES, LANES)])

    def kept():
        return [kept_keys[:, pl.ds(i * LANES, LANES)] for i in range(bins * KEPT)]

    lasts = [kept_keys[:, pl.ds(((i + 1) * KEPT - 1) * LANES, LANES)] for i in range(bins)]

    def count_kept(nested, sets):
        """Per row, the kept keys in each of ``sets`` nested sets
        (``nested(value)``: masks, each within the one before it) in one
        pass, a lane's counts summed in one byte each (a lane keeps 64 keys)."""
        def fields(value):
            field = jnp.zeros(value.shape, jnp.int32)
            for n, mask in enumerate(nested(value)):
                field = jnp.where(mask, sum(1 << (8 * m) for m in range(n + 1)), field)
            return field

        acc = _tree([fields(value) for value in kept()])
        return [jnp.sum(jax.lax.shift_right_logical(acc, 8 * n) & 0xFF, axis=1, keepdims=True) for n in range(sets)]

    reach, limit = width ^ INT32_MIN, width + 1  # the largest offset (signed order), the clamped one

    def bisect_kept(i, bound):
        """Bits ``2 i, 2 i + 1`` (from the top) of the threshold's offset
        above ``low``: three candidates counted in one pass. A candidate past
        ``width`` counts at ``high + 1``, which fewer than ``topk`` keys reach
        (and keeps the counted sets nested)."""
        candidates = [bound | (jnp.int32(d) << (30 - 2 * i)) for d in (1, 2, 3)]
        bars = [low + jnp.where((c ^ INT32_MIN) <= reach, c, limit) for c in candidates]
        counts = count_kept(lambda value: [value >= bar for bar in bars], 3)
        for candidate, n in zip(candidates, counts):
            bound = jnp.where(n >= topk, candidate, bound)
        return bound

    def bisect_steps(s, bound):
        for i in range(BISECT_UNROLL):
            bound = bisect_kept(s * BISECT_UNROLL + i, bound)
        return bound

    # The passes above the widest range's top digit keep no bit: skipped, in whole loop steps. tau: lane-wide.
    digits_copy.wait()
    digits = flag_smem[0, 0]
    steps = 16 // BISECT_UNROLL
    tau = low + jax.lax.fori_loop(steps - (digits + BISECT_UNROLL - 1) // BISECT_UNROLL, steps, bisect_steps,
                                  jnp.zeros((block, 1), jnp.int32))
    at_least, above = count_kept(lambda value: [(value >= tau) & (value > INT32_MIN), value > tau], 2)
    quota = topk - above
    ties = at_least - above
    largest_last = functools.reduce(jnp.maximum, lasts)  # each lane's largest last kept key
    dropped = jnp.max(functools.reduce(jnp.maximum, [((value >= tau) & (value > INT32_MIN)).astype(jnp.int32)
                                                     for value in lasts]), axis=1, keepdims=True)
    if block > ROWS:
        ranked = row_groups_fall_back(dropped, (tau, quota, ties), jnp.max(largest_last, axis=1, keepdims=True))
    else:
        overflow = (to_scalar(-dropped) < 0) & ("fallback" not in skip)

        # Through VMEM, so the fallback stays a branch (a cond over vectors
        # whose branches fold becomes a select Mosaic cannot lower).
        def keep(values):
            for i, value in enumerate(values):
                thresholds[i] = jnp.broadcast_to(value, (block, LANES))

        keep((tau, quota, ties))

        @pl.when(overflow)
        def _():
            keep(exact_threshold())

    tau, quota, ties = (thresholds[i][:, :1] for i in range(3))
    if block == ROWS:
        # Whether some row's ties overflow its quota (then ties are ranked by
        # column), as a scalar: through SMEM.
        ranked = to_scalar(-(ties > quota).astype(jnp.int32)) < 0

    phase.__exit__(None, None, None)
    phase = _phase("select_pack", scopes)

    def out_copies(step):
        """Step ``step``'s rows' words, as ``[(repeat, copy(i))]``: its
        sequence's arena range from the stage, every other arena word from
        the zero tile, then the window's words from the stage."""
        rows_out = pl.ds(pl.multiple_of(step * block, block), block)
        _, _, _, step_base, step_cached = sequence(step)
        u0 = jnp.where(step_cached > 0, step_base // GROUP, 0)  # 128-word units
        u1 = jnp.where(step_cached > 0, (step_base + step_cached + GROUP - 1) // GROUP, 0)

        def runs(first, n, most, src):
            """``n`` units to the rows' units from ``first``, each copy's
            from ``src(units before it, its units)``."""
            copies = []
            for repeat, units, done in _unit_runs(n, most):
                def one(i, units=units, done=done):
                    at = done + i * units
                    words = pl.ds(pl.multiple_of((first + at) * LANES, LANES), units * LANES)
                    return pltpu.make_async_copy(src(at, units), out_hbm.at[rows_out, words], out_sems.at[0])
                copies.append((repeat, one))
            return copies

        def staged(at, units):
            return stage.at[:, pl.ds(pl.multiple_of(at * LANES, LANES), units * LANES)]

        def zero(at, units):
            return zeros.at[:, pl.ds(0, units * LANES)]

        zero_units = zeros.shape[1] // LANES
        held, window_words = span // 32, stage.shape[1] - span // 32
        window = pltpu.make_async_copy(stage.at[:, pl.ds(held, window_words)],
                                       out_hbm.at[rows_out, pl.ds(capacity // 32, window_words)], out_sems.at[0])
        return (runs(u0, u1 - u0, STAGE_COPY_WORDS // LANES, staged) + runs(0, u0, zero_units, zero)
                + runs(u1, capacity // GROUP - u1, zero_units, zero) + [(1, lambda i: window)])

    def each_copy(copies, action):
        for repeat, one in copies:
            @pl.loop(0, repeat)
            def _(i, one=one):
                action(one(i))

    # The previous step's words leave the stage while this step scores.
    @pl.when(b > 0)
    def _():
        each_copy(out_copies(b - 1), lambda copy: copy.wait())

    @pl.when(b == 0)
    def _():
        zeros[...] = jnp.zeros(zeros.shape, jnp.int32)

    # Bits, ties to the lower column, packed per group.
    group_lane = jax.lax.broadcasted_iota(jnp.int32, (block, GROUP), 1)
    def pack_words(items):
        """Store each ``(g, bits)`` group's words: the groups' bits stacked
        over sublanes in one product with :func:`pack_matrix` (K = ``GROUP``),
        each group's low and high 16-bit halves in its two 128-lane halves."""
        stacked = jnp.concatenate([jnp.where(bits, 1.0, 0.0) for _, bits in items])
        packed = jax.lax.dot_general(stacked.astype(jnp.bfloat16), pack_ref[...], (((1,), (0,)), ((), ())),
                                     preferred_element_type=jnp.float32).astype(jnp.int32)
        for n, (g, _) in enumerate(items):
            low, high = packed[n * block:(n + 1) * block, :LANES], packed[n * block:(n + 1) * block, LANES:]
            word = g * LANES + jnp.where(g * GROUP < arena, 0, window_word)
            stage[:, pl.ds(pl.multiple_of(word, LANES), LANES)] = low | (high << 16)

    # Each group's first stage word, less g * LANES: its sequence's arena range (from 0) or the window's.
    window_word = jax.lax.shift_right_logical(span - arena, 5)
    pack_groups = jnp.where("pack" in skip, 0, columns // GROUP)
    # Every valid score at or above tau (scores are finite; at least -FLT_MAX where tau is INT32_MIN).
    tau_value = _key_floats(tau)
    floor = _key_floats(jnp.maximum(tau, NEG_INF_KEY + 1))

    def plain_bits(g):
        return scores[:, pl.ds(pl.multiple_of(g * GROUP, GROUP), GROUP)] >= floor

    step_groups = max(1, PACK_ROWS // block)

    # Where a row's ties at tau overflow its quota, its ties past the first ``quota`` (in column order) fall to
    # -inf, so the plain pack below packs the ranked selection; a row whose ties fit keeps every tie, as the plain
    # pack packs them. Only the 8-row groups holding such a row rank, over the column groups holding its ties.
    slot = (jax.lax.broadcasted_iota(jnp.int32, (ROWS, LANES), 0) * LANES
            + jax.lax.broadcasted_iota(jnp.int32, (ROWS, LANES), 1))  # a column group's flag
    if scores.shape[1] // GROUP > ROWS * LANES:
        raise ValueError("the ranked pack flags at most ROWS * LANES column groups")
    tie_lane = group_lane[:ROWS]

    def rank_rows(j):
        """Rows ``j``'s (an 8-row group's) unchosen ties to -inf."""
        rows, at = group_rows(j), slice(j * ROWS, (j + 1) * ROWS)
        overflow, tau_rows, quota_rows = ties[at] > quota[at], tau_value[at], quota[at]

        def tied(g):
            tile = scores[rows, pl.ds(pl.multiple_of(g * GROUP, GROUP), GROUP)]
            return tile, (tile == tau_rows) & (tile > -jnp.inf) & overflow

        def flag(i, flags):  # FLAG_GROUPS groups' reductions, independent (past the end, the last group again)
            for t in range(FLAG_GROUPS):
                g = jnp.minimum(i * FLAG_GROUPS + t, pack_groups - 1)
                tile = scores[rows, pl.ds(pl.multiple_of(g * GROUP, GROUP), GROUP)]
                # 0 exactly where an overflowing row ties (tau is finite there), else above 0 or +inf (scores
                # are never NaN).
                nearest = jnp.min(jnp.abs(tile - jnp.where(overflow, tau_rows, jnp.inf)), keepdims=True)
                flags = jnp.where(slot == g, (nearest == 0).astype(jnp.int32), flags)
            return flags

        # Which column groups hold an overflowing row's ties, as scalars: through SMEM.
        flag_vmem[pl.ds(0, ROWS), :] = jax.lax.fori_loop(0, (pack_groups + FLAG_GROUPS - 1) // FLAG_GROUPS, flag,
                                                         jnp.zeros((ROWS, LANES), jnp.int32))
        flag_copy = pltpu.make_async_copy(flag_vmem.at[pl.ds(0, ROWS)], flag_smem.at[pl.ds(0, ROWS)], flag_sem.at[0])
        flag_copy.start()
        flag_copy.wait()
        flag_vmem[pl.ds(0, ROWS), :] = jnp.zeros((ROWS, LANES), jnp.int32)  # each row's ties so far

        @pl.loop(0, pack_groups)
        def _(g):
            @pl.when(flag_smem[g // LANES, g % LANES] > 0)
            def _():
                tile, tie = tied(g)
                tie = tie.astype(jnp.int32)
                prefix = tie
                shift = 1
                while shift < GROUP:
                    prefix = prefix + jnp.where(tie_lane >= shift, pltpu.roll(prefix, shift, 1), 0)
                    shift *= 2
                taken = flag_vmem[pl.ds(0, ROWS), :][:, :1]
                scores[rows, pl.ds(pl.multiple_of(g * GROUP, GROUP), GROUP)] = jnp.where(
                    (tie > 0) & (taken + prefix - tie >= quota_rows), -jnp.inf, tile)
                flag_vmem[pl.ds(0, ROWS), :] = jnp.broadcast_to(taken + prefix[:, GROUP - 1:GROUP], (ROWS, LANES))

    @pl.when(ranked)
    def _():
        if block == ROWS:
            rank_rows(0)
            return
        # Each row's overflow, as scalars (read before rank_rows reuses the flags): through SMEM.
        flag_vmem[...] = jnp.broadcast_to(-(ties > quota).astype(jnp.int32), (block, LANES))
        flag_copy = pltpu.make_async_copy(flag_vmem, flag_smem, flag_sem.at[0])
        flag_copy.start()
        flag_copy.wait()
        ranking = [functools.reduce(jnp.minimum, [flag_smem[j * ROWS + r, 0] for r in range(ROWS)]) < 0
                   for j in range(groups_per_block)]
        for j in range(groups_per_block):
            pl.when(ranking[j])(functools.partial(rank_rows, j))

    def pack_step(first):
        pack_words([(first + j, plain_bits(first + j)) for j in range(step_groups)])

    @pl.loop(0, pack_groups // step_groups)
    def _(i):
        pack_step(i * step_groups)

    # The groups past the last whole step: one more step ending at the last group (its first groups' words
    # written again, the same), or one group at a time where there are fewer groups than a step.
    @pl.when((pack_groups > step_groups) & (pack_groups % step_groups > 0))
    def _():
        pack_step(pack_groups - step_groups)

    @pl.loop(jnp.where(pack_groups < step_groups, 0, pack_groups), pack_groups)
    def _(g):
        pack_words([(g, plain_bits(g))])

    phase.__exit__(None, None, None)
    phase = _phase("select_out", scopes)

    # Out: the block's rows' words, waited by the next step before it writes the stage, or here by the last.
    each_copy(out_copies(b), lambda copy: copy.start())

    @pl.when(b == pl.num_programs(0) - 1)
    def _():
        each_copy(out_copies(b), lambda copy: copy.wait())

    phase.__exit__(None, None, None)


VMEM_BUDGET = 62 * 1024**2  # of the kernel's 64 MiB, the rest for Mosaic's own scratch


def vmem_bytes(block: int, columns: int, tokens: int, page_tokens: int, stage_words: int) -> int:
    """The kernel's VMEM at ``block`` rows a step: the scores, the lane
    maxima, the word stage, the window's keys, the two one-chunk logit
    stages, the two recent buffers, the kept values and keys, the page
    ring and the pack matrix, plus Mosaic's own copies of a step's large values (pack tiles,
    stacked bits, iotas), fitted to TPU7x compiles: about 88 KiB a row
    beyond 1.125 MiB (Mosaic's totals: 66.29 MiB at 16 rows x 851968
    columns, 67.36 at 32 x 430080, 65.59 at 64 x 180224, all with an 8K
    window; the buckets also compile with a 16K window or 256-token pages)."""
    own = max(0, block * 88 * 1024 - 1152 * 1024)
    return (block * columns * 4 + block * (columns // GROUP * LANES) * 4 + block * stage_words * 4
            + tokens * INDEX_DIM * 2 + 2 * block * INDEX_HEADS * LANES * 4
            + 2 * block * pipeline_pages(block, page_tokens) * page_tokens * 4 + 4 * block * GROUP * 4
            + pipeline_ring(block, page_tokens) * (page_tokens + dsa_cache.SCALE_ROWS) * INDEX_DIM
            + GROUP * 2 * LANES * 2 + own)


def stage_columns(score_capacity: int, tokens: int) -> int:
    """A step's word stage and zero tile, in words: the words of the arena
    columns its scores hold for a ``score_capacity``-token cached prefix
    and the window's, plus ``ZERO_WORDS``."""
    return word_columns(score_capacity + 2 * GROUP, tokens) + ZERO_WORDS


def word_columns(capacity: int, tokens: int) -> int:
    """The words :func:`select_words` gives a row: the arena's, then the
    window's rounded up to whole ``GROUP`` columns."""
    return capacity // 32 + -(-tokens // GROUP) * LANES


def columns_from_words(words, segments, *, count: int, capacity: int, topk: int):
    """``(columns int32 [R, topk], counts int32 [R])``: each row's selected
    ``[arena | window]`` columns (arena column ``c``, window column
    ``capacity + t``), ascending and zero past the row's count, from its
    :func:`select_words` words (``[R, word_columns]``, this core's own rows,
    no exchange); the arena words above the window's cached total, which the
    kernel leaves unwritten, read as zero. ``segments``: the ``[5 * count]``
    descriptor."""
    rows, width = words.shape
    total = segments[4 * count - 1] + segments[5 * count - 1]
    word = jnp.arange(width)
    used = (word < (total + GROUP - 1) // GROUP * (GROUP // 32)) | (word >= capacity // 32)
    words = jnp.where(used[None], jax.lax.bitcast_convert_type(words, jnp.uint32), jnp.uint32(0))
    ends = jnp.cumsum(jax.lax.population_count(words).astype(jnp.int32), axis=1)
    slots = jnp.arange(topk, dtype=jnp.int32)
    at = jax.vmap(lambda row_ends: jnp.searchsorted(row_ends, slots, side="right"))(ends)
    at = jnp.minimum(at, width - 1).astype(jnp.int32)
    before = jnp.take_along_axis(jnp.pad(ends, ((0, 0), (1, 0)))[:, :-1], at, axis=1)
    rank = slots[None] - before  # the slot's set bit within its word
    bits = jnp.take_along_axis(words, at, axis=1)
    offset = jnp.zeros_like(at)
    for span in (16, 8, 4, 2, 1):
        low = jax.lax.population_count(bits & jnp.uint32((1 << span) - 1)).astype(jnp.int32)
        upper = rank >= low
        rank = jnp.where(upper, rank - low, rank)
        offset = jnp.where(upper, offset + span, offset)
        bits = jnp.where(upper, bits >> span, bits)
    counts = ends[:, -1]
    column = at * 32 + offset  # the window's words start at capacity / 32
    return jnp.where(slots[None] < counts[:, None], column, 0).astype(jnp.int32), counts


def candidate_columns(segments, length, positions, *, count: int, capacity: int, topk: int):
    """:func:`columns_from_words`' output for rows of at most ``topk``
    candidates (a window ``select_words`` skips as dense): every candidate,
    the sequence's cached arena run ``[base, base + cached)`` then its window
    columns ``capacity + [offset, row]``; none for padding rows."""
    rows = positions[:, None]
    offset = base = cached = jnp.zeros_like(rows)
    inside = jnp.zeros(rows.shape, bool)
    for s in range(count):
        start, size = segments[s], segments[count + s]
        here = (rows >= start) & (rows < start + size) & (rows < length[0])
        offset = jnp.where(here, start, offset)
        base = jnp.where(here, segments[3 * count + s], base)
        cached = jnp.where(here, segments[4 * count + s], cached)
        inside = inside | here
    counts = jnp.where(inside, cached + rows - offset + 1, 0)
    slots = jnp.arange(topk, dtype=jnp.int32)[None]
    column = jnp.where(slots < cached, base + slots, capacity + offset + slots - cached)
    return jnp.where(slots < counts, column, 0).astype(jnp.int32), counts[:, 0].astype(jnp.int32)


def select_words(queries, weights, window_keys, index_pages, order, segments, length, positions, *, count: int,
                 capacity: int, topk: int, run: int, skip: tuple[str, ...] = (), scheduling_group_id: int | None = None,
                 words_int32: bool = False):
    """Each of this core's window rows' top ``topk`` candidates as
    ``dsa_prefill.pack_bits`` words over ``[arena | window]`` (``[R,
    capacity / 32 + W]`` uint32, ``words_int32``: the kernel's int32, ``W`` the
    window's words rounded up to 128, the words above the window's cached
    total zero), inside ``shard_map``. ``skip`` (timing only, wrong words): phases left out,
    of ``score``, ``bisect`` and ``pack``, or ``fallback`` (the per-lane
    threshold taken even where a lane may have dropped a key).

    ``queries`` ``[R, 32, 128]`` (FP8 values) and ``weights`` ``[R, 32]``
    FP32 as ``dsa_prefill.index_query`` returns them; ``window_keys`` ``[T,
    128]`` the window's dequantized keys; ``index_pages`` ``[slots, P + 32,
    128]`` uint8 the gathered index pages and ``order`` their arena order
    (``prefill_megakernel.prefix_page_order``: arena page ``i`` is slot
    ``order[1 + i]``); ``segments`` the ``[5 * count]`` descriptor; ``length``
    ``[1]``; ``positions`` ``[R]`` the rows' window positions, consecutive
    and of one sequence in each block of ``run`` (a multiple of ``ROWS``): a
    step takes rows of one such block, their sequence from its first row. ``scheduling_group_id``: the kernel call's
    ``_scheduling_group_id`` (the call only: its operands' ops, equal between
    calls, would leave the group with gaps once XLA merges them).

    The kernel's VMEM holds a ``[rows a step, columns]`` scores scratch over
    a step's own sequence's arena range, so the rows a step trade against
    the context it scores: :func:`row_steps` lists, from :data:`MOST_ROWS`
    down, each step size with the most context it fits, and the call takes
    the first that holds the window's longest cached prefix (a switch on the
    descriptor). The words' layout stays ``capacity``'s."""
    rows, heads, dim = queries.shape
    tokens = window_keys.shape[0]
    page_tokens = index_pages.shape[1] - dsa_cache.SCALE_ROWS
    if (heads, dim) != (INDEX_HEADS, INDEX_DIM) or rows % ROWS:
        raise ValueError(f"select_words takes [R, {INDEX_HEADS}, {INDEX_DIM}] queries, R a multiple of {ROWS}")
    if capacity % GROUP or tokens % TILE or page_tokens % LANES or GROUP % page_tokens:
        raise ValueError("select_words needs a GROUP-multiple capacity, TILE-multiple windows and whole pages")
    if run % ROWS:
        raise ValueError(f"select_words takes positions in runs of a multiple of {ROWS}")
    operands = (queries, weights, window_keys, index_pages, order, segments, length, positions)
    most = MOST_ROWS
    while run % most:
        most //= 2
    variants = row_steps(rows, capacity, tokens, page_tokens, most)
    calls = [functools.partial(_select_call, count=count, capacity=capacity, topk=topk, skip=tuple(skip),
                               scheduling_group_id=scheduling_group_id, block=block, score_capacity=score_capacity)
             for block, score_capacity in variants]
    if len(calls) == 1:
        words = calls[0](*operands)
    else:
        longest = jnp.max(segments[4 * count:5 * count])  # the longest cached prefix a step's sequence holds
        index = sum((longest > score_capacity).astype(jnp.int32) for _, score_capacity in variants[:-1])
        words = jax.lax.switch(index, calls, *operands)
    return words if words_int32 else jax.lax.bitcast_convert_type(words, jnp.uint32)


def row_steps(rows: int, capacity: int, tokens: int, page_tokens: int, most: int) -> list[tuple[int, int]]:
    """``[(rows a step, score capacity)]``: from ``most`` rows a step down to
    ``ROWS``, each size that divides ``rows`` with the longest cached prefix
    (a ``GROUP`` multiple, at most ``capacity``) whose scores fit the
    kernel's VMEM, kept where it holds more than the larger step before it;
    the last holds ``capacity`` (``ROWS`` rows a step if no larger one
    does)."""
    window_columns = -(-tokens // GROUP) * GROUP
    variants: list[tuple[int, int]] = []
    block = most
    while block > ROWS:
        if rows % block == 0:
            fit = capacity
            while fit > 0 and vmem_bytes(block, fit + 2 * GROUP + window_columns, tokens, page_tokens,
                                         stage_columns(fit, tokens)) > VMEM_BUDGET:
                fit -= GROUP
            if fit > (variants[-1][1] if variants else 0):
                variants.append((block, fit))
            if fit == capacity:
                return variants
        block //= 2
    return variants + [(ROWS, capacity)]


def _select_call(queries, weights, window_keys, index_pages, order, segments, length, positions, *, count, capacity,
                 topk, skip, scheduling_group_id, block, score_capacity):
    """:func:`select_words`' kernel call at ``block`` rows a step, its scores
    scratch holding the arena range of a sequence of up to ``score_capacity``
    cached tokens: ``[R, word_columns]`` int32."""
    rows, heads, dim = queries.shape
    tokens = window_keys.shape[0]
    page_tokens = index_pages.shape[1] - dsa_cache.SCALE_ROWS
    # Read by nothing, as head_matrix, window_scale and the kernel's maxima, staged and scales scratch: the program
    # as it is.
    jnp.broadcast_to(weights.astype(jnp.float32).reshape(rows * heads, 1), (rows * heads, LANES))
    columns = score_capacity + 2 * GROUP + -(-tokens // GROUP) * GROUP
    stage_words = columns // 32
    head_matrix = (jnp.eye(block, dtype=jnp.float32)[None, :, :, None]
                   * weights.astype(jnp.float32).reshape(rows // block, block, 1, heads)).reshape(rows, block * heads)
    window_operand = window_keys.astype(jnp.bfloat16)
    window_scale = jnp.zeros((tokens // LANES, LANES), jnp.int32)
    # By 8-row group, then head, within each step's rows: head h of group g at rows (32 g + h) * 8 .., the
    # weights alike.
    query_operand = queries.astype(jnp.bfloat16)
    query_operand = query_operand.reshape(rows // ROWS, ROWS, heads, dim).swapaxes(1, 2).reshape(rows, heads, dim)
    w = weights.astype(jnp.float32).reshape(rows // ROWS, ROWS, heads).swapaxes(1, 2)
    lanes = jnp.broadcast_to(w.reshape(rows * heads, 1), (rows * heads, LANES))
    ring = pipeline_ring(block, page_tokens)
    recent_shape = (block, pipeline_pages(block, page_tokens) * page_tokens)
    matrix = pack_matrix()
    kernel = functools.partial(_kernel, count=count, tokens=tokens, capacity=capacity, page_tokens=page_tokens,
                               topk=topk, block=block, skip=tuple(skip), scopes=_config().phase_scopes)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((rows, word_columns(capacity, tokens)), jnp.int32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            grid=(rows // block,),
            in_specs=[
                pl.BlockSpec((block, heads, dim), lambda b, *_: (b, 0, 0)),
                pl.BlockSpec((block * heads, LANES), lambda b, *_: (b, 0)),
                pl.BlockSpec((block, block * heads), lambda b, *_: (b, 0)),
                pl.BlockSpec((tokens, dim), lambda b, *_: (0, 0)),
                pl.BlockSpec((tokens // LANES, LANES), lambda b, *_: (0, 0)),
                pl.BlockSpec(matrix.shape, lambda b, *_: (0, 0)),
                hbm,
            ],
            out_specs=hbm,
            scratch_shapes=(
                pltpu.VMEM((block, columns), jnp.float32),
                pltpu.VMEM((block, columns // GROUP * LANES), jnp.int32),
                pltpu.VMEM((ring, page_tokens + dsa_cache.SCALE_ROWS, dim), jnp.uint8),
                pltpu.SemaphoreType.DMA((ring + ring // (2 * pipeline_pages(block, page_tokens)),)),
                pltpu.VMEM((block, stage_words), jnp.int32),
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.VMEM((block, LANES), jnp.int32),
                pltpu.SMEM((block, LANES), jnp.int32),
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.VMEM((1, block * heads, LANES), jnp.float32),
                pltpu.VMEM((1, block * heads, LANES), jnp.float32),
                pltpu.VMEM((1, 1, LANES), jnp.float32),
                pltpu.VMEM((1, 1, LANES), jnp.float32),
                pltpu.VMEM((3, block, LANES), jnp.int32),
                pltpu.VMEM((block, ZERO_WORDS), jnp.int32),
                pltpu.VMEM(recent_shape, jnp.float32),
                pltpu.VMEM(recent_shape, jnp.float32),
                pltpu.VMEM((block, 2 * KEPT * LANES), jnp.float32),
                pltpu.VMEM((block, 2 * KEPT * LANES), jnp.int32),
            ),
        ),
        # Steps run in order: a step fills the next one's page ring and waits the previous one's word copy-out.
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",), vmem_limit_bytes=64 * 1024**2,
                                             disable_bounds_checks=True),
        name="kimi_dsa_prefill_select",
    )
    operands = (
        order.astype(jnp.int32),
        segments.astype(jnp.int32),
        length.astype(jnp.int32).reshape(1),
        positions.astype(jnp.int32),
        query_operand,
        lanes,
        head_matrix,
        window_operand,
        window_scale,
        jnp.asarray(matrix, jnp.bfloat16),
        index_pages,
    )
    with (contextlib.nullcontext() if scheduling_group_id is None
          else xla_metadata.set_xla_metadata(_scheduling_group_id=scheduling_group_id)):
        return call(*operands)


GATHER_COLLECTIVE = 51
CHUNKS = (32, 16, 8, 4, 2, 1)  # the arena words' copies, in 128-word units: the largest repeated, then one each
TRANSPOSE_ROWS = 256  # window rows of a transposed tile (two 128 x 128 blocks): sequences start on 256-row pages
TRANSPOSE_RING = 8  # tiles in flight


def _gather_kernel(segment_ref, words_hbm, gathered_hbm, out_hbm, send_sem, recv_sem, local_sem, done, tiles_in,
                   tiles_out, tile_sems, *, count, capacity, tokens, ranks, stripe):
    rank = jax.lax.axis_index("k3_sp")
    stripes = words_hbm.shape[0] // stripe
    total = segment_ref[4 * count - 1] + segment_ref[5 * count - 1]
    units = (total + GROUP - 1) // GROUP  # the arena's 128-word units in use
    window_at, window_words = capacity // 32, word_columns(capacity, tokens) - capacity // 32

    def own_units(row):
        """``(first, end)``: the arena units of window row ``row``'s
        sequence (its ``select_words`` range; none for padding)."""
        first = end = jnp.int32(0)
        for s in range(count):
            offset, size = segment_ref[s], segment_ref[count + s]
            base, cached = segment_ref[3 * count + s], segment_ref[4 * count + s]
            inside = (offset <= row) & (row < offset + size) & (cached > 0)
            first = jnp.where(inside, base // GROUP, first)
            end = jnp.where(inside, (base + cached + GROUP - 1) // GROUP, end)
        return first, end

    def window_row(sender, t):
        return t * ranks * stripe + sender * stripe

    def copies(sender, t):
        """Stripe ``t`` of core ``sender``'s rows: ``(repeat, copy(i) -> (src, dst))``
        of its sequence's arena units (the largest chunk repeated, then
        one of each smaller) and its window words, into the gathered rows."""
        local_rows = pl.ds(pl.multiple_of(t * stripe, stripe), stripe)
        window_rows = pl.ds(pl.multiple_of(window_row(sender, t), stripe), stripe)
        first, end = own_units(window_row(sender, t))
        n = end - first
        out, at = [], first
        for size in CHUNKS:
            repeat = n // size if size == CHUNKS[0] else ((n % CHUNKS[0]) & size) // size

            def one(i, at=at, size=size):
                span = pl.ds(pl.multiple_of((at + i * size) * LANES, LANES), size * LANES)
                return words_hbm.at[local_rows, span], gathered_hbm.at[window_rows, span]

            out.append((repeat, one))
            at = at + repeat * size
        span = pl.ds(window_at, window_words)
        out.append((1, lambda i: (words_hbm.at[local_rows, span], gathered_hbm.at[window_rows, span])))
        return out

    def remote(src, dst, peer):
        return pltpu.make_async_remote_copy(src, dst, send_sem, recv_sem, device_id=(peer,),
                                           device_id_type=pl.DeviceIdType.MESH)

    def each_copy(sender, action):
        @pl.loop(0, stripes)
        def _(t):
            for repeat, one in copies(sender, t):
                @pl.loop(0, repeat)
                def _(i, one=one):
                    action(*one(i))

    barrier = pltpu.get_barrier_semaphore()
    for d in range(1, ranks):
        pl.semaphore_signal(barrier, 1, device_id=((rank + d) % ranks,), device_id_type=pl.DeviceIdType.MESH)
    pl.semaphore_wait(barrier, ranks - 1)

    each_copy(rank, lambda src, dst: pltpu.make_async_copy(src, dst, local_sem).start())
    for d in range(1, ranks):
        each_copy(rank, lambda src, dst, peer=(rank + d) % ranks: remote(src, dst, peer).start())
    each_copy(rank, lambda src, dst: pltpu.make_async_copy(src, dst, local_sem).wait())
    for d in range(1, ranks):
        each_copy(rank, lambda src, dst, peer=(rank + d) % ranks: remote(src, dst, peer).wait_send())
        # Core (rank - d)'s copies into this core, as many bytes as it sends.
        each_copy((rank - d + ranks) % ranks, lambda src, dst: remote(src, dst, rank).wait_recv())

    # The used words, transposed to [words, T] in [128 words, TRANSPOSE_ROWS rows] tiles; a
    # tile of arena units outside its rows' sequence is zero.
    row_tiles = tokens // TRANSPOSE_ROWS
    n_tiles = (units + window_words // LANES) * row_tiles

    def tile(n):
        u, r = n // row_tiles, n % row_tiles
        first, end = own_units(r * TRANSPOSE_ROWS)
        inside = (u >= units) | ((first <= u) & (u < end))
        return jnp.where(u < units, u, window_at // LANES + u - units), r, inside

    def load(n, slot):
        u, r, _ = tile(n)
        return pltpu.make_async_copy(
            gathered_hbm.at[pl.ds(pl.multiple_of(r * TRANSPOSE_ROWS, TRANSPOSE_ROWS), TRANSPOSE_ROWS),
                            pl.ds(pl.multiple_of(u * LANES, LANES), LANES)],
            tiles_in.at[slot], tile_sems.at[0, slot])

    def store(n, slot):
        u, r, _ = tile(n)
        return pltpu.make_async_copy(
            tiles_out.at[slot],
            out_hbm.at[pl.ds(pl.multiple_of(u * LANES, LANES), LANES),
                       pl.ds(pl.multiple_of(r * TRANSPOSE_ROWS, TRANSPOSE_ROWS), TRANSPOSE_ROWS)],
            tile_sems.at[1, slot])

    @pl.loop(0, jnp.minimum(n_tiles, TRANSPOSE_RING - 1))
    def _(n):
        pl.when(tile(n)[2])(load(n, n).start)

    @pl.loop(0, n_tiles)
    def _(n):
        slot = n % TRANSPOSE_RING
        inside = tile(n)[2]
        pl.when(inside)(load(n, slot).wait)
        ahead = n + TRANSPOSE_RING - 1

        @pl.when((ahead < n_tiles) & tile(ahead)[2])
        def _():
            load(ahead, ahead % TRANSPOSE_RING).start()

        @pl.when(n >= TRANSPOSE_RING)
        def _():
            store(n - TRANSPOSE_RING, slot).wait()

        @pl.when(inside)
        def _():
            for j in range(TRANSPOSE_ROWS // LANES):
                tiles_out[slot, :, pl.ds(j * LANES, LANES)] = tiles_in[slot, pl.ds(j * LANES, LANES), :].T

        @pl.when(jnp.logical_not(inside))
        def _():
            tiles_out[slot] = jnp.zeros((LANES, TRANSPOSE_ROWS), jnp.int32)

        store(n, slot).start()

    @pl.loop(jnp.maximum(n_tiles - TRANSPOSE_RING, 0), n_tiles)
    def _(n):
        store(n, n % TRANSPOSE_RING).wait()

    for d in range(1, ranks):
        pl.semaphore_signal(done, 1, device_id=((rank + d) % ranks,), device_id_type=pl.DeviceIdType.MESH)
    pl.semaphore_wait(done, ranks - 1)


def gather_words(words, segments, *, count: int, capacity: int, tokens: int, ranks: int, stripe: int):
    """Every core's :func:`select_words` rows, transposed to ``[W, T]``
    uint32 (``W`` = :func:`word_columns`; window row order: core ``r``'s
    local rows ``[s stripe, (s + 1) stripe)`` are window rows ``s ranks
    stripe + r stripe ..``) as ``mla_flash_prefill_packed`` reads its
    ``select``, inside ``shard_map`` over ``k3_sp``: a row's words of its own
    sequence's arena units and its window words move (direct copies to every
    core, then 128 x 128 tile transposes), the window's other arena units
    below its cached total are zero, and the words above stay unwritten."""
    rows, width = words.shape
    if (width != word_columns(capacity, tokens) or rows * ranks != tokens or rows % stripe or stripe % 8
            or tokens % TRANSPOSE_ROWS):
        raise ValueError("gather_words takes select_words' rows of every core's stripes")
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    _, transposed = pl.pallas_call(
        functools.partial(_gather_kernel, count=count, capacity=capacity, tokens=tokens, ranks=ranks,
                          stripe=stripe),
        out_shape=(jax.ShapeDtypeStruct((tokens, width), jnp.int32),
                   jax.ShapeDtypeStruct((width, tokens), jnp.int32)),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[hbm],
            out_specs=(hbm, hbm),
            scratch_shapes=(
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.REGULAR,
                pltpu.VMEM((TRANSPOSE_RING, TRANSPOSE_ROWS, LANES), jnp.int32),
                pltpu.VMEM((TRANSPOSE_RING, LANES, TRANSPOSE_ROWS), jnp.int32),
                pltpu.SemaphoreType.DMA((2, TRANSPOSE_RING)),
            ),
        ),
        compiler_params=pltpu.CompilerParams(collective_id=GATHER_COLLECTIVE, disable_bounds_checks=True),
        name="kimi_dsa_prefill_gather_words",
    )(segments.astype(jnp.int32), jax.lax.bitcast_convert_type(words, jnp.int32))
    return jax.lax.bitcast_convert_type(transposed, jnp.uint32)
