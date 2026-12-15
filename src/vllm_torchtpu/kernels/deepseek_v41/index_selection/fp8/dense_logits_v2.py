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
"""Paged FP8 MQA logits with packed multi-fragment scoring on TPU."""

from dataclasses import replace
from functools import partial, reduce
from itertools import accumulate
from typing import cast

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from . import common, tuned
from .cache import PAGE_RECORDS, PAGE_ROWS, PackedFP8Layout
from .common import _dma_rows, _paired_scores, _reduce_heads
from .tuned import PACKED_FP8_MQA_CONFIG


def _store_maxima(k, slot, page, step):
    """Reduce score pages in pairs, encoding the source page in the low lane bits."""
    block = k.block
    lanes = jnp.broadcast_to(jnp.arange(PAGE_RECORDS), (k.q_tile, PAGE_RECORDS))

    def merge(page, size):
        if size == 1:
            return k.scores[slot, :, pl.ds(page * PAGE_RECORDS, PAGE_RECORDS)]
        half = size // 2
        a, b = merge(page, half), merge(page + half, half)
        even = lanes & half == 0
        other = jnp.where(even, b, a)
        other = jnp.take_along_axis(other, lanes ^ half, axis=1)
        return jnp.maximum(jnp.where(even, a, b), other)

    values = merge(page, step)
    for bit in range(step.bit_length() - 1, block.bit_length() - 1):
        values = jnp.maximum(values, pltpu.roll(values, 1 << bit, axis=1))
    count = PAGE_RECORDS // block
    ends = lanes % count * block + block - step + lanes // count % step
    window = pl.ds(page // block * PAGE_RECORDS, PAGE_RECORDS)
    maxima = jnp.take_along_axis(values, ends, axis=1)
    mask = lanes // (step * count) == page % block // step
    pltpu.store(k.maxima.at[slot, :, window], maxima, mask=mask)


# Score the outer K fragments first and combine leftover rows of the inner pair.
_OUTER, _INNER = (0, 3), (1, 2)
_GROUP = len(_OUTER) + len(_INNER)


class _DenseKernel(common.DenseKernel):
    """Refs and static tiling of one call."""

    def __init__(self, smem, inputs, refs, config, info, layout, modes, row_shift):
        self.reuse_keys, block, self.plan, self.trim, self.ue8m0_scale = modes[:5]
        self.mxu_heads = modes[5]
        super().__init__(smem, inputs, refs, config, info, layout, block)
        self.lag = PACKED_FP8_MQA_CONFIG.issue_depth
        self.pad_tail = not (block or self.trim)
        self.valid_pages, self.row_shift = smem[3], row_shift
        self.transfers = [(self.scores, self.out, self.write_sem)]
        if block:
            self.transfers.append((self.maxima, self.maxima_out, self.maxima_sem))
        self.half = min(self.fragments, _GROUP * pl.cdiv(self.fragments, 2 * _GROUP))
        self.issue_step = tuned.PACKED_FP8_DENSE_SHORT_KEY_TILE // self.mxu_size
        # A quarter-tile issue window avoids scoring a full tile on short rows.
        if modes[6]:
            self.issue_step //= 4
        self.split_tail = bool(self.plan and self.trim and not self.reuse_keys) and (
            min(self.issue_step, self.fragments) % _GROUP == 0
        )
        self.wide_tail = (
            self.split_tail
            and self.q_tile == 6
            and block == 8
            and layout.page_size == _GROUP * self.mxu_size
            and self.fragments % self.issue_step == 0
            and self.issue_step % (4 * _GROUP) == 0
        )
        self.selector = self.head_selector(self.head_rows.T)

    def copy_queries(self, query, slot, wait=False):
        dst = self.queries.at[pl.ds(slot * self.q_tile, self.q_tile)]
        clear = not wait and query.count < self.q_tile
        pl.when(clear)(lambda: dst.set(jnp.zeros(dst.shape, dst.dtype)))
        src = self.q.at[pl.ds(query.start, query.count)]
        dst = self.queries.at[pl.ds(slot * self.q_tile, query.count)]
        dma = pltpu.make_async_copy(src, dst, self.q_sem.at[slot])
        pl.when(query.count > 0)(dma.wait if wait else dma.start)

    def output_width(self, buf, fragments):
        keys = fragments * self.mxu_size
        lane_block = self.block * self.lanes
        return keys if buf is self.scores else pl.cdiv(keys, lane_block) * self.lanes

    def wait_slot(self, slot, rows):
        """Wait once for every row that signalled the shared output slot."""
        count = self.counts[4 + slot] if self.trim else self.fragments
        for buf, _, writes in self.transfers:
            ref = buf.at[slot, pl.ds(0, rows), pl.ds(0, self.output_width(buf, count))]
            pl.when(rows > 0)(pltpu.make_async_copy(ref, ref, writes.at[slot]).wait)

    def wait_padding(self, pair):
        if self.pad_tail:
            src = self.padding.at[pl.ds(0, 1)]
            row = pltpu.make_async_copy(src, src, self.pad_sem.at[pair])
            lax.fori_loop(0, self.counts[6 + pair], lambda i, _: row.wait(), None)

    def load_pages(self, first, count, page_slot, slot, limit=None):
        rows = self.layout.page_rows
        for delta in range(count):
            i = first + delta
            record = self.page_record(i, page_slot)
            mask = 0x7FFFFFFF & -(1 << self.row_shift)
            address = lax.shift_right_logical(record & mask, jnp.int32(self.row_shift))
            high = (record < 0).astype(jnp.int32)
            size = rows if limit is None else jnp.where(i < limit, rows, 1)
            banks = [bank.at[pl.ds(address, size)] for bank in self.pool]
            dst = self.keys.at[slot, pl.ds(i * rows, size)]
            src = banks[0] if len(banks) == 1 else pl.select_ref(high, *banks)
            pltpu.make_async_copy(src, dst, self.read_sem.at[slot]).start()

    def wait_keys(self, slot, pages, extra_rows=0):
        src = self.keys.at[slot, pl.ds(0, pages * self.layout.page_rows + extra_rows)]
        pltpu.make_async_copy(src, src, self.read_sem.at[slot]).wait()

    def rows(self, query):
        for i in range(self.q_tile):
            row = jnp.minimum(query.start + i, self.tokens - 1)
            yield row, jnp.where(i < query.count, self.lengths[row], 0)

    def limit(self, query):
        length = reduce(jnp.maximum, (n for _, n in self.rows(query)), jnp.int32(0))
        return jnp.minimum(length, self.out.shape[1])

    def run(self):
        zero = jnp.int32(0)
        query = self.next_query(common.QueryTile(self.begin, zero, zero))
        following = self.next_query(query)
        groups = (query, following, self.next_query(following))
        for slot in range(self.counts.shape[0]):
            self.counts[slot] = zero
        if self.pad_tail:
            self.padding[...] = jnp.full(self.padding.shape, -jnp.inf, jnp.float32)
        self.copy_queries(query, 0)
        state = (*groups, tuple(map(self.limit, groups)), zero, zero, zero)
        lax.while_loop(
            lambda s: s[0].start < self.end, lambda s: _QueryBlock(self, s).run(), state
        )
        pl.loop(0, 4)(lambda slot: self.wait_slot(slot, self.counts[slot]))
        if self.pad_tail:
            pl.loop(0, 2)(self.wait_padding)


class _QueryBlock(common.DenseQueryBlock):
    """Score each tile while prefetching keys, then publish its output."""

    def __init__(self, kernel, state):
        *groups, limits = state[:-3]
        self.groups = (*groups, kernel.next_query(groups[-1]))
        self.limits = (*limits, kernel.limit(self.groups[-1]))
        self.ends = tuple(accumulate(pl.cdiv(n, kernel.key_tile) for n in self.limits))
        self.tile_count, _, self.total_tiles, self.table_tiles = self.ends
        super().__init__(kernel, state)

    def key_slot(self, tile):
        k = self.k
        return 0 if k.reuse_keys else (self.tile_base + tile) % k.keys.shape[0]

    def publish(self, tile, _=None, *, padding=False, fragments=None):
        k, slot = self.k, self.output_slot(tile)
        if fragments is not None:
            k.counts[4 + slot] = fragments
        copy = partial(_dma_rows, dst_start=self.groups[0].start - k.begin)
        transfers = ((k.padding, k.out, k.pad_sem),) if padding else k.transfers
        for buf, out, writes in transfers:
            src = buf if padding else buf.at[slot]
            sem = writes.at[self.q_slot if padding else slot]
            dst = out.at[:, pl.ds(tile * src.shape[-1], src.shape[-1])]
            size = k.output_width(buf, fragments) if fragments is not None else None
            copy(src, dst, sem, self.groups[0].count, size=size)

    def owner(self, future):
        """Request row, local tile, and number of live pages for a future transfer."""
        rows = (q.page_row for q in self.groups)
        choices = tuple(zip(rows, (0, *self.ends), self.limits))
        owner = choices[-1]
        for end, choice in zip(self.ends[-2::-1], choices[-2::-1]):
            owner = jax.tree.map(partial(jnp.where, future < end), choice, owner)
        row, start, limit = owner
        tile = future - start
        return row, tile, pl.cdiv(self.live_keys(tile, limit), self.k.layout.page_size)

    def live_keys(self, tile, limit):
        return jnp.clip(limit - tile * self.k.key_tile, 0, self.k.key_tile)

    def prefill(self, tile, pages, first=0, *, wait=True):
        if wait:
            self.load_table(tile, wait=True)
        page_slot, slot = self.page_slot(tile), self.key_slot(tile)
        load = partial(self.k.load_pages, page_slot=page_slot, slot=slot)
        lanes = self.k.sublanes
        chunks = jnp.maximum(0, pages - first) // lanes
        lax.fori_loop(0, chunks, lambda i, _: load(first + i * lanes, lanes), None)
        lax.fori_loop(first + chunks * lanes, pages, lambda i, _: load(i, 1), None)
        if self.k.reuse_keys:
            pl.when(pages > first)(partial(self.k.wait_keys, slot, pages - first))

    def key_rows(self, tile, part, field, count):
        """In a page of P parts, row field * P + part starts a strided field load."""
        k = self.k
        page, part = divmod(self.part + part, k.parts)
        start = self.key_row + (page * k.layout.page_rows + field * k.parts + part)
        return k.keys[self.key_slot(tile), pl.ds(start, count, k.parts)]

    def valid_part(self, tile, part):
        page = self.page + (self.part + part) // self.k.parts
        return (self.k.page_record(page, self.page_slot(tile)) & 2) != 0

    def qk(self, tile, stage, masked):
        k = self.k

        def part(i):
            key = self.key_rows(tile, i, 0, PAGE_ROWS - 1)
            if masked:
                pos = i * PAGE_RECORDS + jnp.arange(PAGE_RECORDS)
                valid = self.valid_part(tile, i) & (pos < self.live - self.column)
                key = jnp.where(valid, key, 0)
            return pltpu.bitcast(key, k.q.dtype)

        def rhs(fragment):
            n = k.mxu_size // PAGE_RECORDS
            return jnp.concatenate([part(fragment * n + i) for i in range(n)], axis=1)

        if k.plan:
            group, which = divmod(stage, len(k.plan))
            lhs = self.lhs[which]
            keys = jnp.concatenate([rhs(_GROUP * group + i) for i in k.plan[which][0]])
        else:
            lhs, keys = self.lhs, rhs(stage)
        logits = lax.dot(cast(jax.Array, lhs), keys, preferred_element_type=jnp.float32)
        return jnp.maximum(logits.astype(jnp.bfloat16), jnp.bfloat16(0))

    def store(self, tile, remaining, masked, fragment, values, row=0, complete=False):
        k, slot = self.k, self.output_slot(tile)
        window = pl.ds(row, values.shape[0])
        if k.plan:
            values = values * self.weight_scale[window]
        parts = jnp.split(values, k.mxu_size // PAGE_RECORDS, axis=1)
        first = fragment * len(parts)
        for local_page, part in enumerate(parts, first):
            valid = (k.plan and not masked) or self.valid_part(tile, local_page)
            raw_scale = self.key_rows(tile, local_page, PAGE_ROWS - 1, 1)
            scale = (
                pltpu.bitcast((raw_scale & 0xFF) << 23, jnp.float32)
                if k.ue8m0_scale
                else raw_scale.view(jnp.float32)
            )
            column = local_page * PAGE_RECORDS
            if masked or not k.trim or k.block:
                limit = jnp.where(valid, column, jnp.iinfo(jnp.int32).max)
                valid = remaining[window] > limit
            score = jnp.where(valid, part * scale, -jnp.inf)
            k.scores[slot, window, pl.ds(self.column + column, PAGE_RECORDS)] = score
        if k.block and (complete or not k.plan):
            pages = len(parts) * (_GROUP if k.plan else 1)
            step = min(k.block, pages, 4)
            first = self.column // PAGE_RECORDS + first // pages * pages
            for i in range(0, pages, step):
                _store_maxima(k, slot, first + i, step)

    def sum_heads(self, logits, i):
        if self.k.mxu_heads:
            return _reduce_heads(
                logits, *self.reduction, sublanes=self.k.sublanes, use_mxu=True
            )
        mxu = common._reduce_on_mxu(i, i + self.k.lag, self.bound, every=4, drain=4)
        red = partial(_reduce_heads, logits, *self.reduction, sublanes=self.k.sublanes)
        return lax.cond(mxu, partial(red, use_mxu=True), partial(red, use_mxu=False))

    def emit(self, tile, remaining, count, start=0, *, prefetch=False, masked=False):
        k, pending = self.k, {}
        tasks = len(k.plan) * count // _GROUP if k.plan else count
        depth = k.config.issue_depth
        # Keep unrolled fragment offsets relative to one runtime window origin.
        self.column = start * k.mxu_size
        self.page, part = divmod(self.column // PAGE_RECORDS, k.parts)
        self.part = part if k.layout.page_size > k.mxu_size else 0
        self.key_row = self.page * k.layout.page_rows
        store = partial(self.store, tile, remaining - self.column, masked)

        def page(i):
            return pl.cdiv((i * count // tasks) * k.mxu_size, k.layout.page_size)

        for stage in range(tasks + depth):
            if prefetch and stage < tasks:
                first = page(stage)
                dma = self.future_table, self.key_slot(tile + 2), self.dma_pages
                k.load_pages(first, page(stage + 1) - first, *dma)
            if stage < tasks:
                pending[stage] = self.qk(tile, stage, masked)
            done = stage - depth
            if done < 0:
                continue
            logits = pending.pop(done)
            if k.plan:
                group, dot = divmod(done, len(k.plan))
                (a, b), left, right = k.plan[dot]
                scores = _paired_scores(logits, self.weights[dot], k.heads, k.sublanes)
                base = _GROUP * group
                store(base + a, scores[:left])
                store(base + b, scores[left:], right.start, dot + 1 == len(k.plan))
            else:
                store(done, self.sum_heads(logits, start + done))

    def step_tile(self, tile, _):
        k, future, output = self.k, tile + 2, self.output_slot(tile)
        self.live = self.live_keys(tile, self.limits[0])
        count = pl.cdiv(self.live, k.mxu_size)
        pages = pl.cdiv(self.live, k.layout.page_size)
        pl.when(tile + 3 < self.table_tiles)(partial(self.load_table, tile + 3))
        if not k.reuse_keys:
            k.wait_keys(self.key_slot(tile), pages)
        k.wait_slot(output, k.counts[output])
        self.bound = jnp.where(count <= k.half, k.half, k.fragments)
        issued = jnp.minimum(pl.cdiv(count, k.issue_step) * k.issue_step, k.fragments)
        end = tile * k.key_tile + self.live
        step = min(k.issue_step, k.fragments)
        narrow = step // 2 if step % (2 * _GROUP) == 0 else step
        aligned = self.live % k.layout.page_size == 0
        clean = not k.plan or aligned & (end <= self.prefix) & (count > narrow)
        if k.plan and k.layout.page_size < _GROUP * k.mxu_size:
            # Only the final packed dot can mix an unread page into a visible score.
            group_pages = _GROUP * k.mxu_size // k.layout.page_size
            missing = -pages % group_pages

            @pl.when(clean & (missing > 0))
            def fill_group():
                slot, rows = self.key_slot(tile), k.layout.page_rows
                src = k.keys.at[slot, pl.ds(0, missing * rows)]
                dst = k.keys.at[slot, pl.ds(pages * rows, missing * rows)]
                pltpu.async_copy(src, dst, k.read_sem.at[slot]).wait()

        @pl.when(not k.trim and issued < k.fragments)
        def clear():
            for ref, _, _ in k.transfers:
                ref[output] = jnp.full(ref.shape[1:], -jnp.inf, ref.dtype)

        emit = partial(self.emit, tile, self.remaining - tile * k.key_tile)

        def drain(masked):
            width = narrow if masked else step

            @pl.loop(0, pl.cdiv(count if k.trim else issued, width))
            def chunk(i):
                start = i * width
                if k.fragments % width:
                    start = jnp.minimum(start, k.fragments - width)
                emit(width, start, masked=masked)

        if k.reuse_keys:
            fetch = None
            drain(False)
        else:
            active, pages = future < self.total_tiles, self.owner(future)[2]
            self.dma_pages = jnp.where(active, pages, 0)
            self.future_table = self.page_slot(jnp.where(active, future, tile))
            pl.when(active)(partial(self.load_table, future, wait=True))
            fetch = partial(self.prefill, future, pages, wait=False)
            if k.split_tail:
                split = tile == self.split_tile
                issued = jnp.where(split, self.prefix_fragments, issued)
                clean = clean | split
            pl.when(active & jnp.logical_not(clean))(fetch)

            sizes = (*range(step, k.fragments, step), k.fragments)

            def ready_window(n):
                emit(n, prefetch=True)
                if k.wide_tail and n < k.fragments:
                    # Score only the partial tail with masked FP8 loads. The
                    # existing clean prefix still prefetches the next tile.
                    width = step // 4

                    # Only skip the key mask for complete windows before
                    # the first invalid page. Store still applies causal limits.
                    first = tile * k.key_tile + n * k.mxu_size
                    safe = jnp.maximum(jnp.minimum(end, self.prefix) - first, 0)
                    full = safe // (width * k.mxu_size)

                    @pl.loop(0, full)
                    def clean_window(i):
                        emit(width, n + i * width)

                    @pl.loop(full, pl.cdiv(jnp.maximum(count - n, 0), width))
                    def masked_window(i):
                        emit(width, n + i * width, masked=True)

                elif k.split_tail and n < k.fragments:
                    pl.when(count > n)(lambda: emit(_GROUP, n, masked=True))

            branches = tuple(partial(ready_window, n) for n in sizes)
            ready = partial(lax.switch, pl.cdiv(issued, step) - 1, branches)
            lax.cond(clean, ready, partial(drain, True))
        self.publish(tile, fragments=count if k.trim else None)
        if fetch is not None:
            needed = pl.cdiv(issued * k.mxu_size, k.layout.page_size)
            spare = needed - self.dma_pages
            wait = partial(k.wait_keys, self.key_slot(future), 0, spare)
            # Consume single-row padding or enqueue the rest of a longer future tile.
            adjust = partial(lax.cond, spare > 0, wait, partial(fetch, needed))
            pl.when(clean & (spare != 0))(adjust)
        k.counts[output] = self.groups[0].count

    def run(self):
        k, query, q_slot = self.k, self.groups[0], self.q_slot
        k.copy_queries(self.groups[1], 1 - q_slot)
        rows, lengths = zip(*k.rows(query))
        live = jnp.maximum(jnp.stack(lengths), 0)
        self.remaining = live[:, None] - jnp.arange(PAGE_RECORDS)
        # Prefetch only tiles beyond the previous group's lookahead.
        first = jnp.where(self.step == 0, 0, self.total_tiles)
        pl.loop(first, jnp.minimum(3, self.table_tiles))(self.load_table)
        k.wait_padding(q_slot)
        scored = self.tile_count > 0
        if k.reuse_keys:
            pages = pl.cdiv(self.limits[0], k.layout.page_size)
            pl.when(scored)(partial(self.prefill, 0, pages, self.ready))
            loaded = jnp.maximum(self.ready, pages)
            ready = jnp.where(self.groups[1].page_row == query.page_row, loaded, 0)
        else:
            ready = jnp.minimum(2, self.total_tiles - self.tile_count)

            @pl.loop(self.ready, jnp.minimum(2, self.total_tiles))
            def prefetch(i):
                self.prefill(i, self.owner(i)[2])

        k.copy_queries(query, q_slot, wait=True)
        weights = [k.weights[r] for r in rows]
        q = k.queries[pl.ds(q_slot * k.q_tile, k.q_tile)].reshape(-1, k.dim)
        if k.plan:
            self.prefix = k.valid_pages[query.page_row] * k.layout.page_size
            if k.split_tail:
                # Only the final K tile can end in a partial page. Compute its
                # clean issue windows once for all tiles of this query group.
                limit = self.limits[0]
                tail_keys = limit % k.key_tile
                issue_keys = min(k.issue_step, k.fragments) * k.mxu_size
                suffix = tail_keys % issue_keys
                self.prefix_fragments = (tail_keys - suffix) // k.mxu_size
                split = (
                    (tail_keys % k.layout.page_size != 0)
                    & (self.prefix_fragments > 0)
                    & (suffix > 0)
                    & (k.wide_tail or (suffix <= _GROUP * k.mxu_size))
                    & (limit - suffix <= self.prefix)
                )
                self.split_tile = jnp.where(split, self.tile_count - 1, -1)
            peaks = [jnp.max(jnp.abs(w)) for w in weights]
            peaks = [jnp.where(p > 0, p, 1.0) for p in peaks]
            self.weight_scale = jnp.stack(peaks)[:, None]
            weight = jnp.concatenate([w[:, None] / p for w, p in zip(weights, peaks)])
            pack = partial(common._paired_operands, plan=k.plan, heads=k.heads)
            self.lhs, self.weights = pack(q, features=True), pack(weight)
        else:
            order = partial(common._head_order, queries=k.q_tile, sublanes=k.sublanes)
            self.lhs = order(q)
            weight = order(jnp.concatenate([w[:, None] for w in weights]))
            selector = common._weighted_selector(
                k.selector, k.weights, rows, sublanes=k.sublanes
            )
            self.reduction = weight, selector
        if k.tiles == 1:
            pl.when(scored)(partial(self.step_tile, jnp.int32(0), None))
        else:
            lax.fori_loop(0, self.tile_count, self.step_tile, None)

        if k.pad_tail:
            pad = partial(self.publish, padding=True)
            lax.fori_loop(self.tile_count, k.tiles, pad, None)
            k.counts[6 + q_slot] = (k.tiles - self.tile_count) * query.count

        base = self.tile_base + self.tile_count
        return *self.groups[1:], self.limits[1:], self.step + 1, base, ready


@jax.jit(static_argnames=common.DENSE_STATIC_ARGS + ("visible_only", "mxu_heads"))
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
    block_maxima: int = 0,
    visible_only: bool = False,
    ue8m0_scale: bool = False,
    issue_depth: int = 0,
    mxu_heads: bool = False,
) -> jax.Array | tuple[jax.Array, ...]:
    """Score request-ordered FP8 E4M3 queries [T,32,128] against paged FP8 keys.

    One or two int32 KV banks store keys and scales. Weights and query scales are
    FP32 [T,32]. Weighted BF16 products must be finite. query_start_loc delimits
    requests in block_table. query_start/query_count select the output rows.
    reuse_keys retains a single K tile. With visible_only, read only the first
    context_lens scores per row. block_maxima=b adds FP32 [rows, ceil(max_model_len/b)]
    maxima for power-of-two b dividing 128. Read only blocks containing visible keys.
    mxu_heads reduces every unpacked fragment's heads on the MXU instead of
    three in four on the VPU; the packed (6-row) plan ignores it.
    """
    total, heads, dim = q.shape
    block = block_maxima
    tokens = total if query_count is None else query_count
    banks, layout = common._dense_cache(kv_cache, cache_layout)
    output = common.DenseOutput(tokens, max_model_len, block)
    if (empty := output.empty_result()) is not None:
        return empty
    info = cast(pltpu.TpuInfo, pltpu.get_tpu_info())
    tile = tuned.paged_mqa_query_tile(query_size, heads)
    config = PACKED_FP8_MQA_CONFIG
    # Bound the unrolled DMA branches for streaming MXU scoring. Block
    # selection and resident keys use the original wider buffers.
    streaming_mxu = mxu_heads and visible_only and not (block or reuse_keys)
    cap = config.key_tile
    if streaming_mxu:
        cap = min(cap, tuned.PACKED_FP8_DENSE_SHORT_KEY_TILE)
    key_tile = tuned.paged_mqa_key_tile(max_model_len, layout.page_size, cap)
    group_width = _GROUP * info.mxu_column_size
    if key_tile % group_width:
        raise ValueError(
            f"dense_logits_v2 requires key_tile ({key_tile}) divisible by "
            f"{group_width} (page_size={layout.page_size})"
        )
    # Allow the largest banks to use 29-bit row addresses.
    bank_rows = common._bank_rows(banks, layout)
    row_shift = 4 if max(bank_rows) <= 1 << 27 else 2
    table, valid_pages = common._dense_page_table(
        block_table,
        layout,
        bank_rows[0],
        max_model_len,
        key_tile,
        info.num_lanes,
        row_shift,
    )
    start = jnp.int32(query_start)
    smem = (query_start_loc, context_lens, start, valid_pages)
    mxu, slots = info.mxu_column_size, info.num_sublanes
    packed_shape = info.generation == 7 and heads * slots == mxu == 2 * dim
    aligned = key_tile % (_GROUP * mxu) == 0 and not reuse_keys
    inner = max(0, 2 * tile - slots)
    plan = []
    if packed_shape and aligned and tile % 2 == 0 and 2 * inner <= slots:
        plan = [(p, tile, slice(inner, tile)) for p in zip(_OUTER, _INNER)]
        if inner:
            plan.append((_INNER, inner, slice(0, inner)))
    deep = packed_shape and tile == config.query_tile and not (plan or block)
    depth = issue_depth or (12 if deep else 8)
    tiling = replace(config, key_tile=key_tile, query_tile=tile, issue_depth=depth)
    resident = reuse_keys and table.shape[1] == 1
    static = (
        tiling,
        info,
        layout,
        (resident, block, plan, visible_only, ue8m0_scale, mxu_heads, streaming_mxu),
        row_shift,
    )
    inputs = q, weights * q_scale, banks, table
    return common._call_dense(
        _DenseKernel,
        static,
        smem,
        inputs,
        output,
        write_shape=(4,),
        name="fp8_paged_mqa_logits_dense_v2",
    )
