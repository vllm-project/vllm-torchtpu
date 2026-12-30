# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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

from vllm_torchtpu import envs

from . import common, tuned
from .cache import PAGE_RECORDS, PAGE_ROWS, PackedFP8Layout
from .common import _dma_rows, _paired_scores
from .tuned import PACKED_FP8_MQA_CONFIG

_DENSE_V2_STATIC_ARGS = (
    "cache_layout",
    "max_model_len",
    "query_size",
    "query_count",
    "block_maxima",
    "visible_only",
)


def _gather_lanes(values, indices):
    """Gather along axis 1 of a 2D [rows, lanes] vector, including rows == 1."""
    return lax.gather(
        values,
        indices[..., None],
        dimension_numbers=lax.GatherDimensionNumbers(
            offset_dims=(),
            collapsed_slice_dims=(1,),
            start_index_map=(1,),
            operand_batching_dims=(0,),
            start_indices_batching_dims=(0,),
        ),
        slice_sizes=(1, 1),
        mode=lax.GatherScatterMode.PROMISE_IN_BOUNDS,
    )


def _merge_pair(a, b, lanes, half):
    even = (lanes & half) == 0
    other = jnp.where(even, b, a)
    other = _gather_lanes(other, lanes ^ half)
    return jnp.maximum(jnp.where(even, a, b), other)


def _store_maxima(k, slot, page, step):
    """Reduce score pages in pairs, encoding the source page in the low lane bits."""
    block = k.block
    lanes = jnp.broadcast_to(jnp.arange(PAGE_RECORDS), (k.q_tile, PAGE_RECORDS))

    def merge(page, size):
        if size == 1:
            return k.scores[slot, :, pl.ds(page * PAGE_RECORDS, PAGE_RECORDS)]
        half = size // 2
        return _merge_pair(merge(page, half), merge(page + half, half), lanes, half)

    values = merge(page, step)
    for bit in range(step.bit_length() - 1, block.bit_length() - 1):
        values = jnp.maximum(values, pltpu.roll(values, 1 << bit, axis=1))
    count = PAGE_RECORDS // block
    ends = lanes % count * block + block - step + lanes // count % step
    window = pl.ds(page // block * PAGE_RECORDS, PAGE_RECORDS)
    maxima = _gather_lanes(values, ends)
    mask = lanes // (step * count) == page % block // step
    pltpu.store(k.maxima.at[slot, :, window], maxima, mask=mask)


def _reduce_maxima_block8(parts, lanes):
    """Reduce 8 score pages (1024 keys) in registers to 128 linear block-8 maxima."""
    r01 = _merge_pair(parts[0], parts[1], lanes, 1)
    r23 = _merge_pair(parts[2], parts[3], lanes, 1)
    r03 = _merge_pair(r01, r23, lanes, 2)
    r45 = _merge_pair(parts[4], parts[5], lanes, 1)
    r67 = _merge_pair(parts[6], parts[7], lanes, 1)
    r47 = _merge_pair(r45, r67, lanes, 2)

    # Fuse the stride-4 butterfly merge with the linear [page, block] transpose.
    even4 = (lanes & 4) == 0
    x = jnp.where(even4, r03, r47)
    y = jnp.where(even4, r47, r03)
    count = PAGE_RECORDS // 8
    idx_x = (lanes % count) * 8 + (lanes // count)
    idx_y = idx_x ^ 4
    return jnp.maximum(_gather_lanes(x, idx_x), _gather_lanes(y, idx_y))


def _store_maxima_block8(k, slot, page):
    """Reduce 8 score pages (1024 keys) to 128 linear block-8 maxima in 8 XLU ops."""
    lanes = jnp.broadcast_to(jnp.arange(PAGE_RECORDS), (k.q_tile, PAGE_RECORDS))
    parts = tuple(
        k.scores[slot, :, pl.ds((page + i) * PAGE_RECORDS, PAGE_RECORDS)]
        for i in range(8)
    )
    window = pl.ds(page // 8 * PAGE_RECORDS, PAGE_RECORDS)
    k.maxima[slot, :, window] = _reduce_maxima_block8(parts, lanes)


# Score the outer K fragments first and combine leftover rows of the inner pair.
_OUTER, _INNER = (0, 3), (1, 2)
_GROUP = len(_OUTER) + len(_INNER)
# Groups batched per shared-LHS wave when a 3-dot plan has distinct outer/inner LHS.
_PLAN_BATCH_GROUPS = 4
# Fine fragment windows (1K, 4K, 8K keys) for short tiles and coarse tails.
_FINE_WINDOW_SIZES = (_GROUP, 16, 32)
# Max remainder appended after a coarse window before snapping to the next coarse.
_COARSE_TAIL_CAP = 16
# Pages scanned per scalar bitmask check when a tile contains an invalid (-1) hole.
_INVALID_SCAN_CHUNK = 8
# Step t loads the page table of tile t + 4, so tile t + 3's is ready when step t
# issues its pages (waiting for it in the same step cost 0.37 ms at 135K keys).
_TABLE_AHEAD = 4


def _detect_resident(offsets, lengths, begin, end, q_tile):
    """Return True when any request has active queries beyond its first group."""

    def _has_multi_group(r, found):
        lo = jnp.clip(offsets[r], begin, end)
        hi = jnp.clip(offsets[r + 1], begin, end)
        start = jnp.where(
            (hi - lo > q_tile) & jnp.logical_not(found),
            lo + q_tile,
            hi,
        )
        return lax.fori_loop(start, hi, lambda i, ok: ok | (lengths[i] > 0), found)

    return lax.fori_loop(0, offsets.shape[0] - 1, _has_multi_group, jnp.bool_(False))


class _DenseKernel(common.DenseKernel):
    """Refs and static tiling of one TPU v7 packed FP8 scoring call."""

    def __init__(self, smem, inputs, refs, config, info, layout, modes, row_shift):
        block, self.plan, self.trim = modes
        self.resident: bool | jax.Array = False
        self.pad_tail = not (block or self.trim)
        super().__init__(
            smem,
            inputs,
            refs,
            config,
            info,
            layout,
            block,
            pad_tail=self.pad_tail,
            sanitize=bool(self.plan),
        )
        self.valid_pages, self.row_shift = smem[3], row_shift
        self.tile_pages = self.key_tile // layout.page_size
        # Several tiles can stay loaded only where sanitize_keys() leaves them be.
        self.can_reside = self.tiles == 1 or not self.plan
        self.frag_parts = self.mxu_size // PAGE_RECORDS
        self.group_parts = _GROUP * self.frag_parts
        self.transfers = [(self.scores, self.out, self.write_sem)]
        if block:
            self.transfers.append((self.maxima, self.maxima_out, self.maxima_sem))
        self.issue_step = tuned.PACKED_FP8_DENSE_SHORT_KEY_TILE // self.mxu_size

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
            width = self.output_width(buf, count)
            ref = buf.at[slot, pl.ds(0, rows), pl.ds(0, width)]
            pl.when(rows > 0)(pltpu.make_async_copy(ref, ref, writes.at[slot]).wait)

    def wait_padding(self, pair):
        if self.pad_tail:
            assert self.padding is not None and self.pad_sem is not None
            src = self.padding.at[pl.ds(0, 1)]
            row = pltpu.make_async_copy(src, src, self.pad_sem.at[pair])
            lax.fori_loop(0, self.counts[6 + pair], lambda i, _: row.wait(), None)
            self.counts[6 + pair] = jnp.int32(0)

    def load_page(self, index, row, slot, size):
        record = self.pages[index]
        mask = 0x7FFFFFFF & -(1 << self.row_shift)
        address = lax.shift_right_logical(record & mask, jnp.int32(self.row_shift))
        high = (record < 0).astype(jnp.int32)
        banks = [bank.at[pl.ds(address, size)] for bank in self.pool]
        dst = self.keys.at[slot, pl.ds(row, size)]
        src = banks[0] if len(banks) == 1 else pl.select_ref(high, *banks)
        pltpu.make_async_copy(src, dst, self.read_sem.at[slot]).start()

    def load_pages(self, first, count, page_slot, slot):
        rows, base = self.layout.page_rows, page_slot * self.page_count
        for delta in range(count):
            i = first + delta
            self.load_page(base + i, i * rows, slot, rows)

    def wait_keys(self, slot, pages, extra_rows=0):
        src = self.keys.at[slot, pl.ds(0, pages * self.layout.page_rows + extra_rows)]
        pltpu.make_async_copy(src, src, self.read_sem.at[slot]).wait()

    def rows(self, query):
        for i in range(self.q_tile):
            row = jnp.minimum(query.start + i, self.tokens - 1)
            yield row, jnp.where(i < query.count, self.lengths[row], 0)

    def limit(self, query):
        length = reduce(jnp.maximum, (n for _, n in self.rows(query)), jnp.int32(0))
        return jnp.minimum(length, self.score_cols)

    def keys_fit(self):
        """Whether every row's keys fit the K buffers at once."""
        if self.tiles <= self.keys.shape[0]:
            return True
        longest, chunk = jnp.int32(0), 8
        rows = self.out.shape[0]

        def widest(first, count, longest):
            lengths = (self.lengths[first + i] for i in range(count))
            return reduce(jnp.maximum, lengths, longest)

        longest = lax.fori_loop(
            0,
            rows // chunk,
            lambda i, longest: widest(self.begin + i * chunk, chunk, longest),
            longest,
        )
        longest = widest(self.begin + rows // chunk * chunk, rows % chunk, longest)
        return longest <= self.keys.shape[0] * self.key_tile

    def run(self):
        zero = jnp.int32(0)
        query = self.next_query(common.QueryTile(self.begin, zero, zero))
        following = self.next_query(query)
        groups = (query, following, self.next_query(following))
        for slot in range(self.counts.shape[0]):
            self.counts[slot] = zero
        if self.pad_tail:
            assert self.padding is not None
            self.padding[...] = jnp.full(
                self.padding.shape, -jnp.inf, self.padding.dtype
            )
        if self.sanitize_buf is not None:
            self.sanitize_buf[0] = jnp.zeros(
                self.sanitize_buf.shape[1:], self.sanitize_buf.dtype
            )
        if self.can_reside:
            self.resident = self.keys_fit() & _detect_resident(
                self.query_bounds[0], self.lengths, self.begin, self.end, self.q_tile
            )
        self.copy_queries(query, 0)
        state = (*groups, tuple(map(self.limit, groups)), zero, zero, zero, zero)
        lax.while_loop(
            lambda s: s[0].start < self.end, lambda s: _QueryBlock(self, s).run(), state
        )
        pl.loop(0, 4)(lambda slot: self.wait_slot(slot, self.counts[slot]))
        if self.pad_tail:
            pl.loop(0, 2)(self.wait_padding)


class _QueryBlock(common.DenseQueryBlock):
    """Score each tile with unmasked coarse+fine windows and VMEM fixups."""

    def __init__(self, kernel, state):
        *groups, limits, self.sent = state[:-3]
        self.groups = (*groups, kernel.next_query(groups[-1]))
        self.limits = (*limits, kernel.limit(self.groups[-1]))
        self.ends = tuple(accumulate(pl.cdiv(n, kernel.key_tile) for n in self.limits))
        self.tile_count, _, self.total_tiles, self.table_tiles = self.ends
        super().__init__(kernel, state)

    def key_slot(self, tile):
        k = self.k
        slot = (self.tile_base + tile) % k.keys.shape[0]
        return jnp.where(k.resident, tile, slot) if k.can_reside else slot

    def prefetch_slot(self, tile):
        return (self.tile_base + tile + 2) % self.k.keys.shape[0]

    def publish(self, tile, _=None, *, padding=False, fragments=None):
        k, slot = self.k, self.output_slot(tile)
        if fragments is not None:
            k.counts[4 + slot] = fragments
        copy = partial(
            _dma_rows,
            dst_start=self.groups[0].start - k.begin,
            block_rows=k.sublanes,
        )
        if padding:
            assert k.padding is not None and k.pad_sem is not None
            transfers = ((k.padding, k.out, k.pad_sem),)
        else:
            transfers = k.transfers
        for buf, out, writes in transfers:
            sem = writes.at[self.q_slot if padding else slot]
            size = k.output_width(buf, fragments) if fragments is not None else None
            src = buf if padding else buf.at[slot]
            dst = out.at[:, pl.ds(tile * src.shape[-1], src.shape[-1])]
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

    def fresh_pages(self, tile):
        """[first, end) pages of a resident tile that this group loads."""
        pages = pl.cdiv(self.limits[0], self.k.layout.page_size)
        first = tile * self.k.tile_pages
        first, end = (
            jnp.clip(n - first, 0, self.k.tile_pages) for n in (self.ready, pages)
        )
        return first, jnp.maximum(first, end)

    def key_rows(self, tile, part, field, count):
        """In a page of P parts, row field * P + part starts a strided field load."""
        k = self.k
        page, part = divmod(self.part + part, k.parts)
        start = self.key_row + (page * k.layout.page_rows + field * k.parts + part)
        return k.keys[self.key_slot(tile), pl.ds(start, count, k.parts)]

    def _recompute_maxima_group(self, slot, first_part):
        k = self.k
        if k.block == 8 and k.group_parts == 8:
            _store_maxima_block8(k, slot, first_part)
        else:
            step = min(k.block, k.group_parts, 4)
            for i in range(0, k.group_parts, step):
                _store_maxima(k, slot, first_part + i, step)

    def _for_each_invalid_page(self, tile, first_invalid, pages, action):
        """Invoke `action(p)` for invalid (-1) pages in [first_invalid, pages)."""
        k, p_slot = self.k, self.page_slot(tile)
        chunk = _INVALID_SCAN_CHUNK
        span = jnp.maximum(0, pages - first_invalid)
        n_chunks = span // chunk
        tail_start = first_invalid + n_chunks * chunk

        @pl.loop(0, n_chunks)
        def scan_chunk(c):
            base = first_invalid + c * chunk
            recs = [k.page_record(base + i, p_slot) for i in range(chunk)]
            all_valid = (reduce(lax.bitwise_and, recs) & 2) != 0

            @pl.when(jnp.logical_not(all_valid))
            def handle_chunk():
                for i in range(chunk):
                    p = base + i
                    pl.when((recs[i] & 2) == 0)(partial(action, p))

        @pl.loop(tail_start, pages)
        def scan_tail(p):
            pl.when((k.page_record(p, p_slot) & 2) == 0)(partial(action, p))

    def sanitize_keys(self, tile, pages, first_invalid):
        """Zero invalid, partial-tail, and last-group unread keys via DMA.

        Packed 3-dot plans pair two fragments along the contracting dimension, so
        an FP8 NaN in an invalid or past-live key would poison its visible partner.
        Using VMEM-to-VMEM DMAs keeps `k.keys` store-free (`no_store=True`).
        """
        k = self.k
        if not k.plan:
            return
        assert k.sanitize_buf is not None and k.sanitize_sem is not None
        slot = self.key_slot(tile)
        page_rows = k.layout.page_rows
        key_rows = (PAGE_ROWS - 1) * k.parts
        zero_ref = k.sanitize_buf.at[0]
        sem = k.sanitize_sem.at[0]

        def zero_page_at(p):
            dst = k.keys.at[slot, pl.ds(p * page_rows, key_rows)]
            dma = pltpu.make_async_copy(zero_ref, dst, sem)
            dma.start()
            dma.wait()

        pl.when(first_invalid < pages)(
            partial(
                self._for_each_invalid_page, tile, first_invalid, pages, zero_page_at
            )
        )

        tail = self.live % k.layout.page_size

        @pl.when(tail > 0)
        def zero_partial_page():
            p_last = self.live // k.layout.page_size
            part_id = (jnp.arange(key_rows) % k.parts)[:, None]
            valid = part_id * PAGE_RECORDS + jnp.arange(PAGE_RECORDS)[None, :] < tail
            dst = k.keys.at[slot, pl.ds(p_last * page_rows, key_rows)]
            scratch = k.sanitize_buf.at[1]
            scratch.set(jnp.where(valid, dst[...], 0))
            dma = pltpu.make_async_copy(scratch, dst, sem)
            dma.start()
            dma.wait()

        group_keys = _GROUP * k.mxu_size
        group_end_pages = pl.cdiv(self.live, group_keys) * (
            group_keys // k.layout.page_size
        )

        @pl.loop(pages, group_end_pages)
        def zero_group_tail(p):
            zero_page_at(p)

    def mask_outputs(self, tile, pages, count, scored_frags, first_invalid):
        """Apply -inf masks for invalid pages and per-row tails in VMEM post-pass."""
        k, output = self.k, self.output_slot(tile)
        neg_inf = jnp.full((k.q_tile, PAGE_RECORDS), -jnp.inf, jnp.float32)

        def mask_invalid_page(p):
            base = p * k.parts
            for h in range(k.parts):
                col = (base + h) * PAGE_RECORDS
                k.scores[output, :, pl.ds(col, PAGE_RECORDS)] = neg_inf
            if k.block:
                first_grp = (base // k.group_parts) * k.group_parts
                for off in range(0, max(k.parts, k.group_parts), k.group_parts):
                    self._recompute_maxima_group(output, first_grp + off)

        pl.when(first_invalid < pages)(
            partial(
                self._for_each_invalid_page,
                tile,
                first_invalid,
                pages,
                mask_invalid_page,
            )
        )

        tile_remaining = self.remaining - tile * k.key_tile
        min_live_tile = jnp.clip(self.min_live - tile * k.key_tile, 0, k.key_tile)
        start_grp = min_live_tile // (k.group_parts * PAGE_RECORDS)
        if k.trim and not k.block:
            end_parts = count * k.frag_parts
        elif k.trim and k.block:
            end_parts = pl.cdiv(count, _GROUP) * k.group_parts
        else:
            end_parts = scored_frags * k.frag_parts
        end_grp = pl.cdiv(end_parts, k.group_parts)
        lanes = (
            jnp.broadcast_to(jnp.arange(PAGE_RECORDS), (k.q_tile, PAGE_RECORDS))
            if k.block == 8 and k.group_parts == 8
            else None
        )

        @pl.loop(start_grp, end_grp)
        def mask_tail_group(g):
            base = g * k.group_parts
            masked = []
            for i in range(k.group_parts):
                col = (base + i) * PAGE_RECORDS
                ref = k.scores.at[output, :, pl.ds(col, PAGE_RECORDS)]
                val = jnp.where(tile_remaining > col, ref[...], -jnp.inf)
                ref.set(val)
                masked.append(val)
            if k.block:
                if lanes is not None:
                    window = pl.ds(g * PAGE_RECORDS, PAGE_RECORDS)
                    k.maxima[output, :, window] = _reduce_maxima_block8(masked, lanes)
                else:
                    self._recompute_maxima_group(output, base)

    def qk(self, tile, group, which):
        k = self.k

        def part(i):
            return pltpu.bitcast(self.key_rows(tile, i, 0, PAGE_ROWS - 1), k.q.dtype)

        def rhs(fragment):
            return jnp.concatenate(
                [part(fragment * k.frag_parts + i) for i in range(k.frag_parts)], axis=1
            )

        if k.plan:
            lhs = self.lhs[which]
            keys = jnp.concatenate([rhs(_GROUP * group + i) for i in k.plan[which][0]])
        else:
            lhs, keys = self.lhs, rhs(group)
        logits = lax.dot(cast(jax.Array, lhs), keys, preferred_element_type=jnp.float32)
        return jnp.maximum(logits.astype(jnp.bfloat16), jnp.bfloat16(0))

    def store(self, tile, fragment, values, row=0, complete=False):
        k, slot = self.k, self.output_slot(tile)
        window = pl.ds(row, values.shape[0])
        values = values * self.weight_scale[window]
        parts = jnp.split(values, k.frag_parts, axis=1)
        first = fragment * k.frag_parts
        for local_page, part in enumerate(parts, first):
            scale = self.key_rows(tile, local_page, PAGE_ROWS - 1, 1).view(jnp.float32)
            column = local_page * PAGE_RECORDS
            k.scores[slot, window, pl.ds(self.column + column, PAGE_RECORDS)] = (
                part * scale
            )
        if k.block and complete:
            first_part = (
                self.column // PAGE_RECORDS + first // k.group_parts * k.group_parts
            )
            self._recompute_maxima_group(slot, first_part)

    def issue(self, first, count):
        """Issue pages [first, first + count) of a coarse window's budget.

        The budget goes to the rest of tile + 2, then tile + 3, then one-row
        fillers into tile + 3's free buffer, which the step waits for.
        """
        rows = self.k.layout.page_rows
        for j in range(first, first + count):
            own = j < self.remain
            self.k.load_page(
                jnp.where(own, self.own_index, self.next_index) + j,
                jnp.where(own, self.own_row, self.next_row) + j * rows,
                jnp.where(own, self.future_slot, self.next_slot),
                jnp.where(j < self.whole, rows, 1),
            )

    def emit(self, tile, count, start=0, *, prefetch=False):
        k, pending = self.k, {}
        depth = k.config.issue_depth
        self.column = start * k.mxu_size
        self.page, part = divmod(self.column // PAGE_RECORDS, k.parts)
        self.part = part if k.layout.page_size > k.mxu_size else 0
        self.key_row = self.page * k.layout.page_rows
        store = partial(self.store, tile)

        if k.plan:
            num_groups = count // _GROUP
            schedule = []
            if len(k.plan) == 3 and num_groups >= 2:
                # Batch shared-LHS outer dots (0, 1) before inner dots (2) to cut
                # VREG spills of lhs/weights across groups.
                for g0 in range(0, num_groups, _PLAN_BATCH_GROUPS):
                    g1 = min(g0 + _PLAN_BATCH_GROUPS, num_groups)
                    for g in range(g0, g1):
                        schedule.append((g, 0, False))
                        schedule.append((g, 1, False))
                    for g in range(g0, g1):
                        schedule.append((g, 2, True))
            else:
                last = len(k.plan) - 1
                for g in range(num_groups):
                    for which in range(len(k.plan)):
                        schedule.append((g, which, which == last))
            tasks = len(schedule)
        else:
            schedule = None
            tasks = count

        def page(i):
            return pl.cdiv((i * count // tasks) * k.mxu_size, k.layout.page_size)

        for stage in range(tasks + depth):
            if prefetch and stage < tasks:
                first = page(stage)
                self.issue(first, page(stage + 1) - first)
            if stage < tasks:
                if schedule is not None:
                    g, which, _ = schedule[stage]
                    pending[stage] = self.qk(tile, g, which)
                else:
                    pending[stage] = self.qk(tile, stage, 0)
            done = stage - depth
            if done < 0:
                continue
            logits = pending.pop(done)
            if schedule is not None:
                group, dot, is_complete = schedule[done]
                (a, b), left, right = k.plan[dot]
                scores = _paired_scores(logits, self.weights[dot], k.heads, k.sublanes)
                base = _GROUP * group
                store(base + a, scores[:left])
                store(base + b, scores[left:], right.start, is_complete)
            else:
                scores = _paired_scores(logits, self.weights, k.heads, k.sublanes)
                store(done, scores, complete=(done % _GROUP == _GROUP - 1))

    def step_tile(self, tile, sent):
        k, future, output = self.k, tile + 2, self.output_slot(tile)
        self.live = self.live_keys(tile, self.limits[0])
        count = pl.cdiv(self.live, k.mxu_size)
        pages = pl.cdiv(self.live, k.layout.page_size)
        slot, more_tables = self.key_slot(tile), tile + _TABLE_AHEAD < self.table_tiles
        if k.can_reside:
            more_tables &= jnp.logical_not(k.resident)
        pl.when(more_tables)(partial(self.load_table, tile + _TABLE_AHEAD))
        if k.can_reside:
            first, end = self.fresh_pages(tile)
            landing = jnp.where(k.resident, end - first, pages)
            pl.when(landing > 0)(partial(k.wait_keys, slot, landing))
        else:
            k.wait_keys(slot, pages)
        k.wait_slot(output, k.counts[output])

        first_invalid = jnp.maximum(
            0, k.valid_pages[self.groups[0].page_row] - tile * k.tile_pages
        )
        self.sanitize_keys(tile, pages, first_invalid)

        step = min(k.issue_step, k.fragments)
        fine_sizes = tuple(s for s in _FINE_WINDOW_SIZES if s < min(step, k.fragments))
        max_fine = fine_sizes[-1] if fine_sizes else 0
        tail_cap = min(_COARSE_TAIL_CAP, max_fine)
        coarse_sizes = tuple(range(step, k.fragments, step))
        if not coarse_sizes or k.fragments - coarse_sizes[-1] > tail_cap:
            coarse_sizes = (*coarse_sizes, k.fragments)
        emit = partial(self.emit, tile)

        # Pick 0/1 coarse window (snapping up when remainder exceeds tail_cap)
        # plus 0/1 fine window so arbitrary lengths finish in <= 2 unmasked emits.
        prev_edges = (0, *coarse_sizes[:-1])
        thresholds = (max_fine, *(prev + tail_cap for prev in prev_edges[1:]))
        coarse_cnt = sum(
            ((count > t).astype(jnp.int32) for t in thresholds), jnp.int32(0)
        )
        has_coarse = coarse_cnt > 0
        coarse_idx = jnp.maximum(coarse_cnt - 1, 0)
        coarse_frags = jnp.int32(0)
        for i, s in enumerate(coarse_sizes):
            coarse_frags = jnp.where(coarse_cnt == i + 1, s, coarse_frags)

        rem = jnp.maximum(0, count - coarse_frags)
        if fine_sizes:
            fine_idx = sum(
                ((rem > s).astype(jnp.int32) for s in fine_sizes[:-1]), jnp.int32(0)
            )
            fine_frags = jnp.int32(fine_sizes[-1])
            for i in range(len(fine_sizes) - 2, -1, -1):
                fine_frags = jnp.where(fine_idx == i, fine_sizes[i], fine_frags)
            fine_frags = jnp.where(rem > 0, fine_frags, 0)
        else:
            fine_idx, fine_frags = jnp.int32(0), jnp.int32(0)

        scored_frags = jnp.minimum(coarse_frags + fine_frags, k.fragments)

        @pl.when(not k.trim and scored_frags < k.fragments)
        def clear_split():
            chunk = _GROUP * k.mxu_size
            fill_scores = jnp.full((k.q_tile, chunk), -jnp.inf, k.scores.dtype)

            @pl.loop(scored_frags // _GROUP, k.fragments // _GROUP)
            def clear_scores(g):
                k.scores[output, :, pl.ds(g * chunk, chunk)] = fill_scores

            if k.block:
                k.maxima[output] = jnp.full(
                    k.maxima.shape[1:], -jnp.inf, k.maxima.dtype
                )

        active = (
            jnp.logical_not(k.resident) & (future < self.total_tiles)
            if k.can_reside
            else future < self.total_tiles
        )
        # A coarse window issues as many pages as it scores: what is left of
        # tile + 2 (`sent` went out a step earlier), then tile + 3. A one-row
        # filler costs the DMA engine more than a whole page: a short last tile
        # left 481 of them per query group (13 us at 135K keys).
        needed = pl.cdiv(coarse_frags * k.mxu_size, k.layout.page_size)
        future_pages = self.owner(future)[2]
        self.sent = sent
        self.remain = jnp.where(active, future_pages - sent, 0)
        ahead = active & (future + 1 < self.total_tiles) & (needed > self.remain)
        self.whole = self.remain + jnp.where(ahead, self.owner(future + 1)[2], 0)
        self.future_table = self.page_slot(jnp.where(active, future, tile))
        self.future_slot = self.prefetch_slot(tile)
        self.next_table = self.page_slot(jnp.where(ahead, future + 1, tile))
        self.next_slot = self.key_slot(future + 1)
        self.own_index = self.future_table * k.page_count + sent
        self.next_index = self.next_table * k.page_count - self.remain
        self.own_row = sent * k.layout.page_rows
        self.next_row = -self.remain * k.layout.page_rows
        pl.when(active & (sent == 0))(partial(self.load_table, future, wait=True))
        pl.when(ahead)(partial(self.load_table, future + 1, wait=True))
        fetch = partial(self.prefill, future, future_pages, wait=False)
        pl.when(active & jnp.logical_not(has_coarse))(partial(fetch, sent))

        coarse_branches = tuple(partial(emit, s, prefetch=True) for s in coarse_sizes)
        if k.can_reside:
            coarse_noprefetch = tuple(
                partial(emit, s, prefetch=False) for s in coarse_sizes
            )
            pl.when(has_coarse)(
                lambda: lax.cond(
                    k.resident,
                    lambda: lax.switch(coarse_idx, coarse_noprefetch),
                    lambda: lax.switch(coarse_idx, coarse_branches),
                )
            )
        else:
            pl.when(has_coarse)(lambda: lax.switch(coarse_idx, coarse_branches))

        spare = needed - self.whole
        pl.when(active & has_coarse & (needed < self.remain))(
            partial(fetch, sent + needed)
        )
        wait_spare = (
            jnp.logical_not(k.resident) & has_coarse & (spare > 0)
            if k.can_reside
            else has_coarse & (spare > 0)
        )

        if fine_sizes:
            fine_branches = tuple(
                partial(emit, s, jnp.minimum(coarse_frags, k.fragments - s))
                for s in fine_sizes
            )
            pl.when(rem > 0)(lambda: lax.switch(fine_idx, fine_branches))

        self.mask_outputs(tile, pages, count, scored_frags, first_invalid)
        self.publish(tile, fragments=count if k.trim else None)
        pl.when(wait_spare)(partial(k.wait_keys, self.next_slot, 0, spare))
        k.counts[output] = self.groups[0].count
        next_sent = jnp.minimum(needed, self.whole) - self.remain
        return jnp.where(ahead, next_sent, 0)

    def run(self):
        k, query, q_slot = self.k, self.groups[0], self.q_slot
        k.copy_queries(self.groups[1], 1 - q_slot)
        rows, lengths = zip(*k.rows(query))
        live = jnp.maximum(jnp.stack(lengths), 0)
        self.remaining = live[:, None] - jnp.arange(PAGE_RECORDS)
        active_lens = [
            jnp.where(i < query.count, n, jnp.iinfo(jnp.int32).max)
            for i, n in enumerate(lengths)
        ]
        self.min_live = reduce(jnp.minimum, active_lens)
        k.wait_padding(q_slot)
        scored = self.tile_count > 0

        if k.can_reside:

            def _prepare_resident():
                pages = pl.cdiv(self.limits[0], k.layout.page_size)
                need_load = scored & (pages > self.ready)

                @pl.when(need_load)
                def load_resident():
                    tables = pl.cdiv(self.ready, k.tile_pages), self.tile_count
                    pl.loop(*tables)(self.load_table)
                    pl.loop(*tables)(partial(self.load_table, wait=True))

                    @pl.loop(self.ready // k.tile_pages, self.tile_count)
                    def load_tile(tile):
                        first, end = self.fresh_pages(tile)
                        self.prefill(tile, end, first, wait=False)

                # Direct q=8 never mutates k.keys in sanitize_keys(), so loaded
                # pages remain reusable across causal and non-monotonic groups.
                kept = (
                    self.limits[0] // k.layout.page_size
                    if k.plan
                    else jnp.maximum(self.ready, pages)
                )
                next_ready = jnp.where(scored, kept, self.ready)
                return jnp.where(
                    self.groups[1].page_row == query.page_row, next_ready, 0
                )

            def _prepare_stream():
                first = jnp.where(self.step == 0, 0, self.total_tiles)
                pl.loop(first, jnp.minimum(_TABLE_AHEAD, self.table_tiles))(
                    self.load_table
                )

                @pl.loop(self.ready, jnp.minimum(2, self.total_tiles))
                def prefetch(i):
                    self.prefill(i, self.owner(i)[2])

                return jnp.minimum(2, self.total_tiles - self.tile_count)

            ready = lax.cond(k.resident, _prepare_resident, _prepare_stream)
        else:
            # Prefetch only tiles beyond the previous group's lookahead.
            first = jnp.where(self.step == 0, 0, self.total_tiles)
            pl.loop(first, jnp.minimum(_TABLE_AHEAD, self.table_tiles))(self.load_table)
            ready = jnp.minimum(2, self.total_tiles - self.tile_count)

            @pl.loop(self.ready, jnp.minimum(2, self.total_tiles))
            def prefetch(i):
                self.prefill(i, self.owner(i)[2])

        k.copy_queries(query, q_slot, wait=True)
        weights = [k.weights[r] for r in rows]
        q = k.queries[pl.ds(q_slot * k.q_tile, k.q_tile)].reshape(-1, k.dim)
        peaks = [jnp.max(jnp.abs(w)) for w in weights]
        peaks = [jnp.where(p > 0, p, 1.0) for p in peaks]
        self.weight_scale = jnp.stack(peaks)[:, None]
        weight = jnp.concatenate([w[:, None] / p for w, p in zip(weights, peaks)])
        if k.plan:
            pack = partial(common._paired_operands, plan=k.plan, heads=k.heads)
            self.lhs = pack(q, features=True)
            self.weights = pack(weight, sublanes=k.sublanes, width=k.mxu_size)
        else:
            self.lhs = common._paired_order(q, k.heads, features=True)
            self.weights = common._paired_order(
                weight, k.heads, sublanes=k.sublanes, width=k.mxu_size
            )

        if k.tiles == 1:
            step = partial(self.step_tile, jnp.int32(0))
            sent = lax.cond(scored, step, lambda sent: sent, self.sent)
        else:
            sent = lax.fori_loop(0, self.tile_count, self.step_tile, self.sent)

        if k.pad_tail:
            pad = partial(self.publish, padding=True)
            lax.fori_loop(self.tile_count, k.tiles, pad, None)
            k.counts[6 + q_slot] = (k.tiles - self.tile_count) * query.count

        base = (
            jnp.where(k.resident, self.tile_base, self.tile_base + self.tile_count)
            if k.can_reside
            else self.tile_base + self.tile_count
        )
        return *self.groups[1:], self.limits[1:], sent, self.step + 1, base, ready


@jax.jit(static_argnames=_DENSE_V2_STATIC_ARGS)
def fp8_paged_mqa_logits(
    q: jax.Array,
    kv_cache: jax.Array | tuple[jax.Array, jax.Array],
    weights: jax.Array,
    context_lens: jax.Array,
    block_table: jax.Array,
    *,
    query_start_loc: jax.Array,
    max_model_len: int,
    q_scale: jax.Array | None = None,
    query_size: int,
    cache_layout: PackedFP8Layout | None = None,
    query_start: jax.Array | int = 0,
    query_count: int | None = None,
    block_maxima: int = 0,
    visible_only: bool = False,
) -> jax.Array | tuple[jax.Array, ...]:
    """Score request-ordered FP8 E4M3 queries [T,32,128] against paged FP8 keys.

    TPU v7-only (requires 4-fragment aligned key tiles). One or two int32 KV
    banks store keys and scales. Weights and optional query scales are FP32
    [T,32]; omitting q_scale skips scaling weights. Weighted BF16 products must
    be finite. query_start_loc delimits requests in block_table.
    query_start/query_count select the output rows. Multi-group requests whose
    keys fit the K buffers (one tile, or all of them with 8-query tiles) load
    them once for all their query groups. With
    visible_only, read only the first context_lens scores per row.
    block_maxima=b adds FP32 [rows, ceil(max_model_len/b)] maxima for
    power-of-two b dividing 128; read only blocks containing visible keys.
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
    key_tile = tuned.paged_mqa_key_tile(
        max_model_len, layout.page_size, config.key_tile
    )
    mxu, slots = info.mxu_column_size, info.num_sublanes
    if tile > 1 and tile % 2 == 1 and tile < slots:
        tile += 1
    packed_shape = info.generation == 7 and heads * slots == mxu == 2 * dim
    aligned = key_tile % (_GROUP * mxu) == 0
    inner = max(0, 2 * tile - slots)
    plan = []
    if packed_shape and aligned and (tile == 1 or tile % 2 == 0) and 2 * inner <= slots:
        plan = [(p, tile, slice(inner, tile)) for p in zip(_OUTER, _INNER)]
        if inner:
            plan.append((_INNER, inner, slice(0, inner)))
    direct = packed_shape and aligned and not plan and tile == slots
    if direct:
        config = replace(config, key_buffers=tuned.PACKED_FP8_DIRECT_KEY_BUFFERS)
    if config.key_buffers < 4:
        raise ValueError("Tiles t to t + 3 each need their own K buffer")
    if not (plan or direct):
        raise NotImplementedError(
            "fp8_paged_mqa_logits requires TPU v7 with 4-fragment aligned key tiles "
            f"(got generation={info.generation}, tile={tile}, key_tile={key_tile}, "
            f"heads={heads}, dim={dim})"
        )
    # Allow the largest banks to use 29-bit row addresses.
    row_shift = 4 if max(bank.shape[0] for bank in banks) <= 1 << 27 else 2
    table, valid_pages = common._dense_page_table(
        block_table,
        layout,
        banks[0].shape[0],
        max_model_len,
        key_tile,
        info.num_lanes,
        row_shift,
    )
    start = jnp.int32(query_start)
    smem = (query_start_loc, context_lens, start, valid_pages)
    depth = envs.TPU_DEEPSEEK_V41_INDEXER_ISSUE_DEPTH or 8
    tiling = replace(config, key_tile=key_tile, query_tile=tile, issue_depth=depth)
    static = (
        tiling,
        info,
        layout,
        (block, plan, visible_only),
        row_shift,
    )
    scaled_weights = weights if q_scale is None else weights * q_scale
    inputs = q, scaled_weights, banks, table
    return common._call_dense(
        _DenseKernel,
        static,
        smem,
        inputs,
        output,
        write_shape=(4,),
        name="fp8_paged_mqa_logits_dense_v2",
        pad_tail=not (block or visible_only),
        sanitize_rows=(PAGE_ROWS - 1) * (layout.page_size // PAGE_RECORDS)
        if plan
        else 0,
    )
