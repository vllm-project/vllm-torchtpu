# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paged FP8 MQA logits for TPU v7."""

import math
from dataclasses import replace
from functools import partial, reduce
from typing import cast

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import envs

from .cache import PAGE_RECORDS, PAGE_ROWS, PackedFP8Layout
from .common import (
    QueryTile,
    _dma_rows,
    _head_order,
    _next_query_tile,
    _reduce_heads,
    _reduce_on_mxu,
    _weighted_selector,
)
from .tuned import (
    PACKED_FP8_MQA_CONFIG,
    PACKED_FP8_MXU_HEAD_SUM_EVERY,
    paged_mqa_key_tile,
    paged_mqa_query_tile,
)

# Resident K tiles load only the pages the query group's longest row reaches,
# topping up for later groups, instead of whole tiles whose dead pages all read
# the one null page.
_LIVE_FILL = envs.TPU_DEEPSEEK_V41_INDEXER_LIVE_KEY_PAGES
# Resident tiles score partial tiles in this many steps per tile (halves for
# streamed tiles, whose K prefetch interleaves with the half tile's stages).
# Every step is a separate unrolled emit, so code grows with the step count:
# 8 steps compile to ~45k bundles, 16 to ~2x that and run several times slower.
_RESIDENT_STEPS = 8


def _page_address(pages, layout, first_bank_rows):
    """The bank-local row << 2 and the bank bit of page IDs."""
    global_rows = layout.page_offset + pages * layout.page_stride
    bank = (global_rows >= first_bank_rows).astype(jnp.int32)
    return ((global_rows - bank * first_bank_rows) << 2) | bank


def _encode_page_table(page_ids, layout, first_bank_rows):
    """Records hold the page address and a valid bit (1 << 1)."""
    valid = (page_ids >= 0) & (page_ids < layout.pages)
    # Spread masked reads: repeating page zero serializes a partially filled tile.
    safe = jnp.where(valid, page_ids, jnp.arange(page_ids.shape[-1]) % layout.pages)
    address = _page_address(safe, layout, first_bank_rows)
    return address | (valid.astype(jnp.int32) << 1)


def _block_maxima(values, block):
    """Maxima of each `block` consecutive lanes of [rows, lanes] `values`."""
    # After the rolls, the lane ending each block holds the block's maximum.
    for bit in range(block.bit_length() - 1):
        values = jnp.maximum(values, pltpu.roll(values, 1 << bit, axis=1))
    ends = jnp.arange(values.shape[1] // block) * block + block - 1
    ends = jnp.broadcast_to(ends, (values.shape[0], ends.size))
    return jnp.take_along_axis(values, ends, axis=1)


def _pick(future, ends, values):
    """values[g] belongs to the tile group ending at ends[g]; the last is open."""
    picked = values[-1]
    for end, value in zip(ends[::-1], values[-2::-1]):
        picked = jnp.where(future < end, value, picked)
    return picked


def publication_keys_fit(max_model_len: int, page_size: int, block: int) -> bool:
    """Whether `block_outputs` with keys fits: whole key tiles, whose block
    maxima fill whole lane rows."""
    lanes = pltpu.get_tpu_info().num_lanes
    key_tile = paged_mqa_key_tile(
        max_model_len, page_size, PACKED_FP8_MQA_CONFIG.key_tile
    )
    return max_model_len % key_tile == 0 and key_tile % (block * lanes) == 0


class _DenseKernel:
    """Refs and static tiling of one call."""

    def __init__(
        self,
        smem,
        inputs,
        refs,
        config,
        info,
        layout,
        reuse_keys,
        fill,
        block,
        block_outputs,
    ):
        *outputs, scratch = refs
        self.out = outputs[0]
        # Optional per-row maxima of each `block` keys, written beside scores,
        # and/or their publication keys (see `publication_keys`).
        self.block = block
        with_maxima = block and block_outputs != "keys"
        with_keys = block and block_outputs != "maxima"
        self.maxima_out = outputs[1] if with_maxima else None
        self.publication_out = outputs[-1] if with_keys else None
        self.offsets, self.lengths, query_start = smem
        self.config, self.layout, self.reuse_keys = config, layout, reuse_keys
        self.fill_unscored = fill
        self.mxu_size, self.sublanes = info.mxu_column_size, info.num_sublanes
        self.q, weights, self.pool, self.table = inputs
        buffers, semaphores = scratch
        self.queries, keys, self.scores, self.counts, self.pages, self.padding = (
            buffers[:6]
        )
        self.read_sem, self.write_sem, self.q_sem, self.page_sem, self.pad_sem = (
            semaphores[:5]
        )
        if block:
            self.maxima, self.maxima_sem = buffers[6], semaphores[5]
        if with_keys:
            self.publication, self.publication_sem = buffers[7], semaphores[6]
        self.weights = pltpu.annotate(weights, no_store=True)
        self.keys = pltpu.annotate(keys, no_store=True)
        self.tokens, self.heads, self.dim = self.q.shape
        self.begin = query_start[()]
        self.end = self.begin + self.out.shape[0]
        self.q_tile, self.key_tile = config.query_tile, config.key_tile
        self.page_count = self.table.shape[-1]
        self.tile_pages = self.key_tile // layout.page_size
        self.tiles = self.out.shape[1] // self.key_tile
        self.fragments = self.key_tile // self.mxu_size
        # Partial tiles whose rows all end in the first half score only that
        # half; four-fragment steps keep the -inf fills lane-aligned.
        self.half = pl.cdiv(pl.cdiv(self.fragments, 2), 4) * 4
        # Pages past a half tile's live part issue from a dynamic loop:
        # unrolling them all costs code size and scalar issue slots.
        half_pages = pl.cdiv(self.half * self.mxu_size, layout.page_size)
        self.half_pages = half_pages if self.half < self.fragments else self.tile_pages
        self.rest_pages = self.tile_pages - self.half_pages
        self.rest_chunk = next(c for c in (8, 6, 4, 2, 1) if self.rest_pages % c == 0)
        # Each step scores its fragments as the half or whole tile covering
        # them (see `emit_tile`), so scores do not depend on the step taken.
        step = pl.cdiv(pl.cdiv(self.fragments, _RESIDENT_STEPS), 4) * 4
        steps = {i * step for i in range(1, _RESIDENT_STEPS)} | {self.half}
        self.resident_steps = self.steps(steps)
        self.streamed_steps = self.steps({self.half})
        owners = jnp.repeat(jnp.arange(self.q_tile), self.heads)[:, None]
        owners = _head_order(owners, self.q_tile, self.sublanes)[:, 0]
        selector = jnp.arange(self.q_tile)[:, None] == owners[None, :]
        self.selector = selector.astype(jnp.bfloat16)

    def steps(self, partial_steps):
        """Fragment counts a tile may score: whole, or a partial step."""
        partial = {c for c in partial_steps if c < self.fragments}
        return (*sorted(partial), self.fragments)

    def page_record(self, i, slot):
        # Keep SMEM flat: 2D indexing adds scalar address work in masked tiles.
        return self.pages[slot * self.page_count + i]

    def copy_queries(self, query, slot, wait=False, zero=False):
        dst = self.queries.at[pl.ds(slot * self.q_tile, self.q_tile)]
        if zero:
            dst[...] = jnp.zeros(dst.shape, dst.dtype)
        sem = self.q_sem.at[slot]
        _dma_rows(self.q, dst, sem, query.count, wait, src_start=query.start)

    def release_outputs(self, pair):
        # counts: rows pending per score slot [0, 4), [4, 6) unused, -inf
        # padding row copies [6, 8) per query slot and live pages [8, 12)
        # per page-table slot.
        for slot in (2 * pair, 2 * pair + 1)[: self.tiles]:
            src = self.scores.at[slot]
            _dma_rows(src, src, self.write_sem.at[slot], self.counts[slot], wait=True)
            if self.maxima_out is not None:
                src, sem = self.maxima.at[slot], self.maxima_sem.at[slot]
                _dma_rows(src, src, sem, self.counts[slot], wait=True)
            if self.publication_out is not None:
                self.copy_publication(slot, self.counts[slot], wait=True)
        src = self.padding.at[pl.ds(0, 1)]
        dst = self.out.at[pl.ds(0, 1), pl.ds(0, self.key_tile)]
        row = pltpu.make_async_copy(src, dst, self.pad_sem.at[pair])
        lax.fori_loop(0, self.counts[6 + pair], lambda i, _: row.wait(), None)

    def copy_publication(self, slot, count, wait=False, tile=0, first_row=0):
        """Copy (or await) a slot's keys of local rows below `count`: row i's G
        lane rows from i * G are output row first_row + i's G at `tile`."""
        src = self.publication.at[slot]
        groups = self.key_tile // self.block // src.shape[-1]
        # pyrefly: ignore[missing-attribute]
        row_groups = self.publication_out.shape[0] // self.out.shape[0]
        for local in range(self.q_tile):

            @pl.when(local < count)
            def copy(local=local):
                source = src.at[pl.ds(local * groups, groups)]
                start = (first_row + local) * row_groups + tile * groups
                # pyrefly: ignore[missing-attribute]
                dst = self.publication_out.at[pl.ds(start, groups)]
                target = source if wait else dst
                sem = self.publication_sem.at[slot, local]
                dma = pltpu.make_async_copy(source, target, sem)
                (dma.wait if wait else dma.start)()

    def mask_dead_pages(self, page_slot):
        """Point pages past the owner's longest row at distinct pages.

        Tables hold the null page there, and repeated reads of one page
        serialize. Their records are invalid, as for masked IDs.
        """
        layout, pages, first = self.layout, self.tile_pages, page_slot * self.page_count
        live, unroll = self.counts[8 + page_slot], math.gcd(8, pages)

        def spread(chunk, _):
            for j in range(unroll):
                i = chunk * unroll + j
                page = i if pages <= layout.pages else i % layout.pages
                address = _page_address(page, layout, self.pool[0].shape[0])
                record = self.pages[first + i]
                self.pages[first + i] = jnp.where(i < live, record, address)

        start = jnp.clip(live, 0, pages) // unroll
        lax.fori_loop(start, pages // unroll, spread, None)

    def load_page(self, i, page_slot, slot):
        record = self.page_record(i, page_slot)
        address = lax.shift_right_logical(record, jnp.int32(2))
        loads = [partial(self._start_load, b, address, i, slot) for b in (0, 1)]
        if len(self.pool) == 1:
            loads[0]()
        else:
            lax.cond((record & 1) == 0, *loads)

    def _start_load(self, bank, address, i, slot):
        rows = self.layout.page_rows
        pltpu.make_async_copy(
            self.pool[bank].at[pl.ds(address, rows)],
            self.keys.at[slot, pl.ds(i * rows, rows)],
            self.read_sem.at[slot],
        ).start()

    def load_pages(self, first, last, page_slot, slot):
        for page in range(first, last):
            self.load_page(page, page_slot, slot)

    def load_rest(self, page_slot, slot):
        if self.rest_pages:
            chunks = self.rest_pages // self.rest_chunk
            body = partial(self._load_chunk, page_slot, slot)
            lax.fori_loop(0, chunks, body, None)

    def _load_chunk(self, page_slot, slot, chunk, _):
        first = self.half_pages + chunk * self.rest_chunk
        for j in range(self.rest_chunk):
            self.load_page(first + j, page_slot, slot)

    def wait_keys(self, slot):
        src = self.keys.at[slot]
        pltpu.make_async_copy(src, src, self.read_sem.at[slot]).wait()

    def next_query(self, query):
        return _next_query_tile(query, self.offsets, self.q_tile, self.end)

    def row_ids(self, query):
        last = self.tokens - 1
        return [jnp.minimum(query.start + i, last) for i in range(self.q_tile)]

    def row_lengths(self, query):
        rows = enumerate(self.row_ids(query))
        return [jnp.where(i < query.count, self.lengths[r], 0) for i, r in rows]

    def longest(self, query):
        return reduce(jnp.maximum, self.row_lengths(query), jnp.int32(0))

    def live_tiles(self, query):
        limit = jnp.minimum(self.longest(query), self.out.shape[1])
        return pl.cdiv(limit, self.key_tile)

    def query_block(self, state):
        return _QueryBlock(self, state).run()

    def run(self):
        zero = jnp.int32(0)
        initial = [self.next_query(QueryTile(self.begin, zero, zero))]
        for _ in range(2):
            initial.append(self.next_query(initial[-1]))
        for slot in range(self.counts.shape[0]):
            self.counts[slot] = zero
        if self.fill_unscored:
            self.padding[...] = jnp.full(self.padding.shape, -jnp.inf, jnp.float32)
        tiles = tuple(self.live_tiles(q) for q in initial)
        # Query tiles without live key tiles (padding rows) skip their queries.
        pl.when(tiles[0] > 0)(partial(self.copy_queries, initial[0], 0, zero=True))
        # Reuse tracks the resident request and how many of its tiles are loaded.
        ready = (jnp.int32(-1), zero) if self.reuse_keys else zero
        state = (*initial, tiles, zero, zero, ready)
        lax.while_loop(lambda s: s[0].start < self.end, self.query_block, state)
        self.release_outputs(0)
        self.release_outputs(1)


class _QueryBlock:
    """One query tile's key tiles, with K prefetch for the following tiles."""

    def __init__(self, kernel, state):
        self.k = kernel
        self.query, self.following, self.lookahead, tile_counts, *rest = state
        self.step, self.tile_base, self.ready = rest
        self.tile_count, self.next_tiles, self.ahead_tiles = tile_counts
        self.total_tiles = self.tile_count + self.next_tiles + self.ahead_tiles
        self.q_slot = self.step & 1
        self.farthest = kernel.next_query(self.lookahead)
        self.far_tiles = kernel.live_tiles(self.farthest)
        # Page tables run three tiles ahead of the current tile, so with one
        # tile per group they reach into the group after the lookahead.
        self.table_tiles = self.total_tiles + self.far_tiles
        self.first_row = self.query.start - kernel.begin
        self.groups = (self.query, self.following, self.lookahead, self.farthest)
        self.ends = (
            self.tile_count,
            self.tile_count + self.next_tiles,
            self.total_tiles,
        )
        # Streamed tiles mask the pages past their group's longest row.
        streamed = self.groups[: 1 if kernel.reuse_keys else None]
        self.longest = [kernel.longest(g) for g in streamed]

    def key_slot(self, tile):
        if self.k.reuse_keys:
            return tile
        return lax.rem(self.tile_base + tile, self.k.config.key_buffers)

    def page_slot(self, tile):
        return (self.tile_base + tile) & 3

    def output_slot(self, tile):
        return 2 * self.q_slot + (tile & 1)

    def publish(self, tile, wait=False):
        k, slot = self.k, self.output_slot(tile)
        src, sem = k.scores.at[slot], k.write_sem.at[slot]
        dst = k.out.at[:, pl.ds(tile * k.key_tile, k.key_tile)]
        _dma_rows(src, dst, sem, self.query.count, wait, dst_start=self.first_row)
        if k.maxima_out is not None:
            blocks = k.key_tile // k.block
            src, sem = k.maxima.at[slot], k.maxima_sem.at[slot]
            dst = k.maxima_out.at[:, pl.ds(tile * blocks, blocks)]
            _dma_rows(src, dst, sem, self.query.count, wait, dst_start=self.first_row)
        if k.publication_out is not None:
            if not wait:
                self.publication_keys(tile, slot)
            count = self.query.count
            k.copy_publication(slot, count, wait, tile, self.first_row)

    def publication_keys(self, tile, slot):
        """A tile's block maxima as the S32 keys SparseCore publication reads.

        As publication.visible_block_scores, blocks past a row's length are -inf
        and its newest visible block is +inf. Lane row g of local row i is
        i * G + g, so each row's keys are contiguous: the HBM output's
        [rows * blocks / 128, 128] tiles are then the row-major bytes.
        """
        k = self.k
        lanes = k.publication.shape[-1]
        blocks = k.key_tile // k.block
        groups = blocks // lanes
        lengths = jnp.clip(self.lengths_vector, 0, k.out.shape[1])
        live = ((lengths + k.block - 1) // k.block)[:, None]
        for g in range(groups):
            ids = tile * blocks + g * lanes + jnp.arange(lanes)[None, :]
            maxima = k.maxima[slot, :, pl.ds(g * lanes, lanes)]
            visible = jnp.where(ids < live, maxima, -jnp.inf)
            keys = jnp.where(ids == live - 1, jnp.inf, visible)
            # Sublane-strided store: the whole vreg, no in-register relayout.
            rows = pl.ds(g, k.q_tile, groups)
            k.publication[slot, rows] = lax.bitcast_convert_type(keys, jnp.int32)

    def owner(self, future):
        """Request row and local tile of a future tile."""
        row = self.pick(future, [g.page_row for g in self.groups])
        return row, future - self.pick(future, (0, *self.ends))

    def pick(self, future, values):
        """values[g] of the group g that owns a future tile."""
        return _pick(future, self.ends, values)

    def load_table(self, future, wait=False):
        k = self.k
        row, tile = self.owner(future)
        slot = self.page_slot(future)
        dst = k.pages.at[pl.ds(slot * k.page_count, k.page_count)]
        dma = pltpu.make_async_copy(k.table.at[row, tile], dst, k.page_sem.at[slot])
        (dma.wait if wait else dma.start)()
        # Resident tiles serve every group of the request: they load whole.
        if k.reuse_keys:
            return
        if wait:
            k.mask_dead_pages(slot)
        else:
            live = self.pick(future, self.longest) - tile * k.key_tile
            k.counts[8 + slot] = pl.cdiv(live, k.layout.page_size)

    def fill_keys(self, tile):
        # Complete K tiles stay resident across query groups of one request.
        slot = self.key_slot(tile)
        self.k.load_pages(0, self.k.tile_pages, self.page_slot(tile), slot)
        self.k.wait_keys(slot)

    def fill_live_keys(self, tile):
        """Load the tile's pages from the resident count up to this group's need.

        Pages past the need stay stale: every column they hold lies past each
        row's length, so stores mask it to -inf.
        """
        k, slot, page_slot = self.k, self.key_slot(tile), self.page_slot(tile)
        first = tile * k.tile_pages
        have = jnp.clip(self.resident - first, 0, k.tile_pages)
        need = jnp.clip(self.needed_pages - first, 0, k.tile_pages)
        lax.fori_loop(have, need, lambda i, _: k.load_page(i, page_slot, slot), None)
        # One wait per page copy: the semaphore counts bytes.
        page = k.keys.at[slot, pl.ds(0, k.layout.page_rows)]
        wait = pltpu.make_async_copy(page, page, k.read_sem.at[slot]).wait
        lax.fori_loop(have, need, lambda i, _: wait(), None)

    def prefill(self, i):
        page_slot, key_slot = self.page_slot(i), self.key_slot(i)
        self.load_table(i, wait=True)
        self.k.load_pages(0, self.k.half_pages, page_slot, key_slot)
        self.k.load_rest(page_slot, key_slot)

    def key_rows(self, tile, part, field, count):
        """`count` fields from `field` of 128-record part `part` of the tile.

        A page of P parts holds field f of part h at row f * P + h, so a
        part's fields are a sublane-strided load and need no relayout.
        """
        k = self.k
        parts = k.layout.page_size // PAGE_RECORDS
        page, part = divmod(part, parts)
        start = page * k.layout.page_rows + field * parts + part
        rows = pl.ds(start, count, None if parts == 1 else parts)
        return k.keys[self.key_slot(tile), rows]

    def qk(self, tile, fragment):
        k = self.k
        per_fragment = k.mxu_size // PAGE_RECORDS
        pages = range(fragment * per_fragment, (fragment + 1) * per_fragment)
        rows = [self.key_rows(tile, p, 0, PAGE_ROWS - 1) for p in pages]
        rhs = jnp.concatenate([pltpu.bitcast(r, k.q.dtype) for r in rows], axis=1)
        logits = lax.dot(self.lhs, rhs, preferred_element_type=jnp.float32)
        return jnp.maximum(logits.astype(jnp.bfloat16), jnp.bfloat16(0))

    def store(self, tile, fragment, values, remaining):
        k = self.k
        for offset in range(0, k.mxu_size, PAGE_RECORDS):
            local_page = (fragment * k.mxu_size + offset) // PAGE_RECORDS
            page = local_page // (k.layout.page_size // PAGE_RECORDS)
            valid = (k.page_record(page, self.page_slot(tile)) & 2) != 0
            scale = self.key_rows(tile, local_page, PAGE_ROWS - 1, 1)
            scale = lax.bitcast_convert_type(scale, jnp.float32)
            scaled = values[:, offset : offset + PAGE_RECORDS] * scale
            column = local_page * PAGE_RECORDS
            bound = jnp.where(valid, column, jnp.iinfo(jnp.int32).max)
            scaled = jnp.where(remaining > bound, scaled, -jnp.inf)
            k.scores[self.output_slot(tile), :, pl.ds(column, PAGE_RECORDS)] = scaled
            if k.block:
                window = pl.ds(column // k.block, PAGE_RECORDS // k.block)
                maxima = _block_maxima(scaled, k.block)
                k.maxima[self.output_slot(tile), :, window] = maxima

    def emit_tile(self, tile, prefetch, count):
        """Score the first `count` fragments of `tile`; the rest are -inf."""
        k = self.k
        # Head sums follow the half or whole tile's MXU/VPU split: a step
        # between them scores its fragments exactly as the covering one.
        covering = k.half if count <= k.half else k.fragments
        metadata, following = self.page_slot(tile + 2), self.key_slot(tile + 2)
        if prefetch:
            self.load_table(tile + 2, wait=True)
        base = tile * k.key_tile + jnp.arange(PAGE_RECORDS)
        remaining = jnp.maximum(self.lengths_vector, 0)[:, None] - base[None, :]
        pending, depth = {}, k.config.issue_depth
        every = PACKED_FP8_MXU_HEAD_SUM_EVERY.get(k.q_tile, 4)
        # Half tiles interleave only the first half of the next tile's
        # pages and drop the issue-only stages; the rest follow in a loop.
        split = count < k.fragments
        inline_pages = k.half_pages if split else k.tile_pages
        stages = count + depth if split else max(count + depth, k.fragments)
        page_size = k.layout.page_size
        for stage in range(stages):
            first = min(pl.cdiv(stage * k.mxu_size, page_size), inline_pages)
            last = min(pl.cdiv((stage + 1) * k.mxu_size, page_size), inline_pages)
            middle = (first + last + 1) // 2
            if prefetch:
                k.load_pages(first, middle, metadata, following)
            if stage < count:
                pending[stage] = self.qk(tile, stage)
            if depth <= stage < count + depth:
                fragment = stage - depth
                # Keyed to the tuned depth, so another issue depth keeps each
                # fragment's head-sum arithmetic.
                tuned = fragment + PACKED_FP8_MQA_CONFIG.issue_depth
                mxu = _reduce_on_mxu(fragment, tuned, covering, every=every, drain=4)
                products = pending.pop(fragment)
                values = _reduce_heads(
                    products, *self.reduction, sublanes=k.sublanes, use_mxu=mxu
                )
                self.store(tile, fragment, values, remaining)
            if prefetch:
                k.load_pages(middle, last, metadata, following)
        if split:
            start, width = count * k.mxu_size, k.key_tile - count * k.mxu_size
            fill = jnp.full((k.q_tile, width), -jnp.inf, jnp.float32)
            k.scores[self.output_slot(tile), :, pl.ds(start, width)] = fill
            if k.block:
                blocks = width // k.block
                window = pl.ds(start // k.block, blocks)
                k.maxima[self.output_slot(tile), :, window] = fill[:, :blocks]
            if prefetch:
                k.load_rest(metadata, following)

    def score_tile(self, tile, prefetch):
        # Every tile takes the masked path: the extra selects are free next
        # to the MXU/VPOP bound, and one emit family halves code.
        k = self.k
        steps = k.resident_steps if k.reuse_keys else k.streamed_steps
        if len(steps) == 1:
            self.emit_tile(tile, prefetch, steps[0])
            return
        remaining = self.maximum_length - tile * k.key_tile
        emit = partial(self.emit_tile, tile, prefetch)
        if len(steps) == 2:
            short = remaining <= steps[0] * k.mxu_size
            lax.cond(short, partial(emit, steps[0]), partial(emit, steps[1]))
            return
        step = sum((remaining > c * k.mxu_size).astype(jnp.int32) for c in steps[:-1])
        lax.switch(step, [partial(emit, c) for c in steps])

    def step_tile(self, tile, _):
        # Four slots retain the current mask while prefetching metadata
        # one tile ahead of the two-tile K prefetch.
        pl.when(tile + 3 < self.table_tiles)(partial(self.load_table, tile + 3))
        if not self.k.reuse_keys:
            self.k.wait_keys(self.key_slot(tile))
        pl.when(tile >= 2)(partial(self.publish, tile - 2, wait=True))
        # One branch per tile: a per-page predicate costs scalar issue
        # slots in every fragment stage.
        if self.k.reuse_keys:
            # Resident tiles still need their page table: stores read its
            # valid bits. Tile 0's was awaited before the queries were loaded.
            pl.when(tile > 0)(partial(self.load_table, tile, wait=True))
            if _LIVE_FILL:
                self.fill_live_keys(tile)
            else:
                pl.when(tile >= self.resident)(partial(self.fill_keys, tile))
            self.score_tile(tile, False)
        else:
            score = partial(self.score_tile, tile)
            prefetch = tile + 2 < self.total_tiles
            lax.cond(prefetch, partial(score, True), partial(score, False))
        self.publish(tile)

    def pad_tile(self, tile, _):
        # Unscored tiles copy from a constant -inf buffer, so their writes
        # need not wait for the scored tiles' writes to drain.
        k = self.k
        dst = k.out.at[:, pl.ds(tile * k.key_tile, k.key_tile)]
        sem = k.pad_sem.at[self.q_slot]
        _dma_rows(k.padding, dst, sem, self.query.count, dst_start=self.first_row)

    def score_tiles(self):
        k, q_slot = self.k, self.q_slot
        k.copy_queries(self.query, q_slot, wait=True)
        rows = k.row_ids(self.query)
        weight = jnp.concatenate([k.weights[r][:, None] for r in rows])
        selector = _weighted_selector(k.selector, k.weights, rows, sublanes=k.sublanes)
        self.reduction = (_head_order(weight, k.q_tile, k.sublanes), selector)
        queries = k.queries[pl.ds(q_slot * k.q_tile, k.q_tile)]
        queries = queries.reshape(k.q_tile * k.heads, k.dim)
        self.lhs = _head_order(queries, k.q_tile, k.sublanes)
        if k.tiles == 1:
            self.step_tile(jnp.int32(0), None)
        else:
            lax.fori_loop(0, self.tile_count, self.step_tile, None)

    def run(self):
        k, query, q_slot = self.k, self.query, self.q_slot
        following = partial(k.copy_queries, self.following, 1 - q_slot, zero=True)
        pl.when(self.next_tiles > 0)(following)
        self.lengths_vector = jnp.stack(k.row_lengths(query))
        self.maximum_length = self.longest[0]
        # The previous query already prefetched up to three tiles from these
        # three groups. Fill the newly visible part of the farthest group.
        for i in range(3):
            newly = (self.step == 0) | (i >= self.total_tiles)
            pl.when(newly & (i < self.table_tiles))(partial(self.load_table, i))
        k.release_outputs(q_slot)
        scored = self.tile_count > 0
        if k.reuse_keys:
            pl.when(scored)(partial(self.load_table, 0, wait=True))
            owner, loaded = self.ready
            # With _LIVE_FILL, `loaded` counts the request's resident pages.
            self.resident = jnp.where(owner == query.page_row, loaded, 0)
            limit = jnp.minimum(self.maximum_length, k.out.shape[1])
            self.needed_pages = pl.cdiv(limit, k.layout.page_size)
        else:
            for i in range(2):
                needed = (i >= self.ready) & (i < self.total_tiles)
                pl.when(needed)(partial(self.prefill, i))
        pl.when(scored)(self.score_tiles)

        # The last two tiles' writes stay in flight until this slot pair
        # is reused; tile t publishes from score slot t & 1.
        for local in range(min(k.tiles, 2)):
            live = jnp.where(self.tile_count > local, query.count, 0)
            k.counts[2 * q_slot + local] = live
        if k.fill_unscored:
            lax.fori_loop(self.tile_count, k.tiles, self.pad_tile, None)
            k.counts[6 + q_slot] = (k.tiles - self.tile_count) * query.count

        ready = jnp.minimum(2, self.next_tiles + self.ahead_tiles)
        if k.reuse_keys:
            need = self.needed_pages if _LIVE_FILL else self.tile_count
            loaded = jnp.maximum(self.resident, need)
            ready = tuple(
                jnp.where(scored, new, old)
                for new, old in zip((query.page_row, loaded), self.ready)
            )
        tiles = (self.next_tiles, self.ahead_tiles, self.far_tiles)
        step, base = self.step + 1, self.tile_base + self.tile_count
        return self.following, self.lookahead, self.farthest, tiles, step, base, ready


def _kernel(static, offsets, lengths, query_start, inputs, *refs):
    """Score query tiles against paged K; refs are the outputs, then scratch."""
    _DenseKernel((offsets, lengths, query_start), inputs, refs, *static).run()


@jax.jit(
    static_argnames=(
        "cache_layout",
        "max_model_len",
        "query_size",
        "query_count",
        "reuse_keys",
        "fill_unscored",
        "block_maxima",
        "block_outputs",
    )
)
def fp8_paged_mqa_logits(
    q: jax.Array,
    kv_cache: jax.Array | tuple[jax.Array, jax.Array],
    weights: jax.Array,
    context_lens: jax.Array,
    block_table: jax.Array,
    *,
    query_start_loc: jax.Array,
    max_model_len: int,
    q_scale: jax.Array,
    query_size: int,
    cache_layout: PackedFP8Layout | None = None,
    query_start: jax.Array | int = 0,
    query_count: int | None = None,
    reuse_keys: bool = False,
    fill_unscored: bool = True,
    block_maxima: int = 0,
    block_outputs: str = "maxima",
) -> jax.Array | tuple[jax.Array, ...]:
    """Return FP32 scores for the query window; invalid scored positions are -inf.

    Args:
        q: FP8 E4M3FN [T,32,128], in request order.
        kv_cache: One or two int32 [rows,128] banks in fp8.cache format.
        weights: FP32 [T,32]; weighted BF16 products must be finite.
        context_lens: Int32 [T] visible index-key counts, zero for padding.
        block_table: Int32 [G,P] page IDs covering the requested output width.
        query_start_loc: Int32 [G+1], monotonic from 0 to T; repeats mean empty.
        max_model_len: Nonnegative output width in index keys.
        q_scale: FP32 [T,32] query scales; K scales reside inside each page.
        query_size: Static query-tile bound, normally speculative tokens+1.
        cache_layout: Shared cache placement; None means tightly packed pages.
        query_start: First query to read from the full input arrays and offsets.
        query_count: Output rows; defaults to the full query batch.
        reuse_keys: Keep each request's complete K tiles resident across its
            query groups, loading each tile once. Outputs wider than the K
            buffers retain prefetching.
        fill_unscored: Write -inf to the key tiles past a query tile's longest
            row. False leaves them unwritten, so the output costs only the live
            context; scored tiles stay -inf past each row's length. Use it only
            when every reader masks each row at its length.
        block_maxima: Also return FP32 [query rows, cdiv(max_model_len, b)]
            maxima of each row's `b`-key blocks of the scores, for a
            power-of-two `b` dividing 128; 0 returns the scores alone. Scored
            tiles hold them as the scores do; requires fill_unscored=False.
        block_outputs: With `block_maxima`, "maxima" returns the maxima,
            "keys" returns instead S32 [query rows, max_model_len / b]
            publication keys, and "both" returns the maxima, then the keys.
            Keys are publication.visible_block_scores of the maxima, bitcast
            to S32, in the row-major bytes SparseCore top-k reads, so neither
            a mask pass nor a relayout copy precedes it. Blocks of unscored
            tiles stay unwritten (past every length). Needs
            `publication_keys_fit`.
    """
    tokens, heads, dim = q.shape
    tokens = tokens if query_count is None else query_count
    banks = kv_cache if isinstance(kv_cache, tuple) else (kv_cache,)
    bank_rows = tuple(bank.shape[0] for bank in banks)
    layout = cache_layout or PackedFP8Layout(sum(bank_rows) // PAGE_ROWS)
    layout.validate(bank_rows)
    if layout.page_size % PAGE_RECORDS:
        raise ValueError(
            f"Dense FP8 scoring requires pages of whole {PAGE_RECORDS}-record parts"
        )
    tile, config = paged_mqa_query_tile(query_size, heads), PACKED_FP8_MQA_CONFIG
    key_tile = paged_mqa_key_tile(max_model_len, layout.page_size, config.key_tile)
    depth = envs.TPU_DEEPSEEK_V41_INDEXER_ISSUE_DEPTH
    config = replace(
        config,
        query_tile=tile,
        key_tile=key_tile,
        issue_depth=depth or config.issue_depth,
    )
    width = pl.cdiv(max_model_len, key_tile) * key_tile
    block = block_maxima
    if block and (
        fill_unscored or block & (block - 1) or PAGE_RECORDS % block or block < 2
    ):
        raise ValueError(
            "Block maxima need unfilled tiles and a power-of-two block size "
            f"dividing {PAGE_RECORDS}"
        )
    keys = block and block_outputs != "maxima"
    if block and (
        block_outputs not in ("maxima", "keys", "both")
        or keys
        and not publication_keys_fit(max_model_len, layout.page_size, block)
    ):
        raise ValueError(f"Unsupported block outputs {block_outputs!r}")
    if tokens == 0 or width == 0:
        scores = jnp.empty((tokens, max_model_len), jnp.float32)
        if block:
            blocks = (tokens, pl.cdiv(max_model_len, block))
            maxima = (jnp.empty(blocks, jnp.float32),) * (block_outputs != "keys")
            return scores, *maxima, *(jnp.empty(blocks, jnp.int32),) * bool(keys)
        return scores
    info = cast(pltpu.TpuInfo, pltpu.get_tpu_info())
    lanes = info.num_lanes
    page_count = width // layout.page_size
    tile_pages = config.key_tile // layout.page_size
    page_ids = block_table[:, :page_count]
    pad = ((0, 0), (0, page_count - page_ids.shape[1]))
    page_ids = jnp.pad(page_ids, pad, constant_values=-1)
    table = _encode_page_table(page_ids, layout, banks[0].shape[0])
    page_count = pl.cdiv(tile_pages, info.num_lanes) * info.num_lanes
    table = table.reshape(page_ids.shape[0], -1, tile_pages)
    table = jnp.pad(table, ((0, 0), (0, 0), (0, page_count - tile_pages)))
    dma, key_rows = pltpu.SemaphoreType.DMA, tile_pages * layout.page_rows
    groups = config.key_tile // block // lanes if keys else 0
    scratch = (
        (
            pltpu.VMEM((2 * tile, heads, dim), q.dtype),
            pltpu.VMEM((config.key_buffers, key_rows, dim), jnp.int32),
            pltpu.VMEM((4, tile, config.key_tile), jnp.float32),
            pltpu.SMEM((12,), jnp.int32),
            pltpu.SMEM((4 * page_count,), jnp.int32),
            pltpu.VMEM((tile, config.key_tile), jnp.float32),
        )
        + (
            (pltpu.VMEM((4, tile, config.key_tile // block), jnp.float32),)
            if block
            else ()
        )
        # Publication keys: local row i of a slot holds its G lane rows from i * G.
        + ((pltpu.VMEM((4, tile * groups, lanes), jnp.int32),) if keys else ()),
        tuple(
            dma(s)
            for s in ((config.key_buffers,), (4, tile), (2,), (4,), (2,))
            + ((4, tile),) * bool(block)
            + ((4, tile),) * bool(keys)
        ),
    )
    hbm, vmem = (pl.BlockSpec(memory_space=s) for s in (pltpu.HBM, pltpu.VMEM))
    inputs = (q, weights * q_scale, banks, table)
    reuse_keys = reuse_keys and width <= config.key_buffers * config.key_tile
    static = (config, info, layout, reuse_keys, fill_unscored, block, block_outputs)
    kernel = partial(_kernel, static)
    out_shape = jax.ShapeDtypeStruct((tokens, width), jnp.float32)
    if block:
        maxima_shape = jax.ShapeDtypeStruct((tokens, width // block), jnp.float32)
        # Lane rows of 128 keys: (8, 128) tiles of them are linear bytes.
        keys_shape = jax.ShapeDtypeStruct(
            (tokens * width // block // lanes, lanes), jnp.int32
        )
        out_shape = (
            out_shape,
            *(maxima_shape,) * (block_outputs != "keys"),
            *(keys_shape,) * bool(keys),
        )
    result = pl.pallas_call(
        kernel,
        out_shape=out_shape,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(1,),
            in_specs=((hbm, vmem, tuple(hbm for _ in banks), hbm),),
            out_specs=(hbm,) * len(out_shape) if block else hbm,
            scratch_shapes=(scratch,),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=info.vmem_capacity_bytes,
            disable_bounds_checks=True,
        ),
        name="fp8_paged_mqa_logits_dense",
    )(query_start_loc, context_lens, jnp.asarray(query_start, jnp.int32), inputs)
    if block:
        scores, *blocks = result
        if keys:
            # Width is max_model_len here: the reshape stays a bitcast.
            blocks[-1] = blocks[-1].reshape(tokens, width // block)
        if block_outputs != "keys":
            blocks[0] = blocks[0][:, : pl.cdiv(max_model_len, block)]
        return scores[:, :max_model_len], *blocks
    return result[:, :max_model_len]
