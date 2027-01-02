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
"""Paged FP8 MQA logits for TPU v7."""

from dataclasses import replace
from functools import partial, reduce
from typing import cast

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from .cache import PAGE_RECORDS, PAGE_ROWS, PackedFP8Layout, as_int32, bank_dtype
from .common import (
    QueryTile,
    _dma_rows,
    _head_order,
    _next_query_tile,
    _reduce_heads,
    _reduce_heads_f32,
    _reduce_on_mxu,
    _weighted_selector,
)
from .tuned import (
    PACKED_FP8_MQA_CONFIG,
    paged_mqa_key_tile,
    paged_mqa_query_tile,
)


def supports_candidate_publication(block_size: int) -> bool:
    """Block reductions fit independently in each packed-record vector."""
    return block_size > 0 and PAGE_RECORDS % block_size == 0


def _block_maxima(pages, block):
    """Block maxima of up to `block` [rows, 128] pages, in block order.

    After a roll, page p's block j sits at lane j * block + p, so the pages
    merge with selects and one lane gather restores block order.
    """
    lanes = jnp.arange(PAGE_RECORDS)
    merged = None
    for p, page in enumerate(pages):
        for bit in range(block.bit_length() - 1):
            page = jnp.maximum(page, pltpu.roll(page, 1 << bit, axis=1))
        # Lane j * block + block - 1 holds block j's maximum.
        page = pltpu.roll(page, (p - block + 1) % PAGE_RECORDS, axis=1)
        merged = page if merged is None else jnp.where(lanes % block == p, page, merged)
    assert merged is not None, "Block maxima need at least one page"
    blocks = PAGE_RECORDS // block
    order = (lanes % blocks) * block + lanes // blocks
    return jnp.take_along_axis(merged, jnp.broadcast_to(order, merged.shape), axis=1)


def _encode_page_table(page_ids, layout, first_bank_rows, tile_pages):
    valid = (page_ids >= 0) & (page_ids < layout.pages)
    # Spread masked reads: repeating page zero serializes a partially filled tile.
    safe = jnp.where(valid, page_ids, jnp.arange(page_ids.shape[-1]) % layout.pages)
    global_rows = layout.page_offset + safe * layout.page_stride
    bank = (global_rows >= first_bank_rows).astype(jnp.int32)
    local_rows = global_rows - bank * first_bank_rows
    full = jnp.all(valid.reshape(-1, tile_pages), axis=1).astype(jnp.int32)
    full = jnp.repeat(full, tile_pages).reshape(page_ids.shape)
    return (local_rows << 3) | (full << 2) | (valid.astype(jnp.int32) << 1) | bank


def _kernel(
    offsets,
    lengths,
    query_start,
    inputs,
    out,
    scratch,
    *,
    config,
    info,
    layout,
    reuse_keys,
    block_out=None,
    candidate_block_size=None,
    fp32_head_reduce=False,
    access_hints=True,
    prefilled=False,
):
    mxu_size, sublanes = info.mxu_column_size, info.num_sublanes
    q, weights, pool, table = inputs[:4]
    buffers, semaphores = scratch
    queries, keys, scores, counts, pages = buffers[:5]
    read_sem, write_sem, q_sem, page_sem = semaphores[:4]
    if access_hints:
        # Pallas interpret mode does not model these hints.
        weights = pltpu.annotate(weights, no_store=True)
        keys = pltpu.annotate(keys, no_store=True)
    tokens, heads, dim = q.shape
    # The FP32 path feeds the MXU bf16 operands: the FP8 values convert exactly,
    # the bf16 products are exact and accumulate in FP32. Native FP8 matmuls
    # miss an FP32 reference by ~0.3% on TPU v7x.
    mxu_dtype = jnp.bfloat16 if fp32_head_reduce else q.dtype
    begin = query_start[()]
    end = begin + out.shape[0]
    q_tile, key_tile = config.query_tile, config.key_tile
    page_size, page_rows = layout.page_size, layout.page_rows
    page_count, tile_pages = table.shape[-1], key_tile // page_size
    tiles, fragments = out.shape[1] // key_tile, key_tile // mxu_size
    if candidate_block_size is not None:
        # One contiguous block row per query slot; tiles merge into it.
        block_scores, block_sem = buffers[5], semaphores[4]
        tile_blocks = key_tile // candidate_block_size

        def block_rows(pair):
            return block_scores.at[pair, :, pl.ds(0, block_out.shape[1])]

    def page_record(i, slot):
        # Keep SMEM flat: 2D indexing adds scalar address work in masked tiles.
        return pages[slot * page_count + i]

    def query_slot(query):
        return jnp.maximum(query.start - offsets[query.page_row], 0) % q_tile

    def copy_queries(query, slot, wait=False, zero=False):
        dst = queries.at[pl.ds(slot * q_tile, q_tile)]
        if zero:
            dst[...] = jnp.zeros(dst.shape, dst.dtype)
        _dma_rows(
            q,
            dst,
            q_sem.at[slot],
            query.count,
            wait,
            src_start=query.start,
            dst_start=query_slot(query),
        )

    def release_outputs(pair):
        # counts[slot]: rows of the publish still in flight from score slot `slot`.
        for slot in (2 * pair, 2 * pair + 1)[:tiles]:
            src = scores.at[slot]
            _dma_rows(src, src, write_sem.at[slot], counts[slot], wait=True)
        if candidate_block_size is not None:
            src = block_rows(pair)
            _dma_rows(src, src, block_sem.at[pair], counts[4 + pair], wait=True)

    def load_page(i, page_slot, slot):
        record = page_record(i, page_slot)
        address = lax.shift_right_logical(record, jnp.int32(3))

        def load(bank):
            pltpu.make_async_copy(
                pool[bank].at[pl.ds(address, page_rows)],
                keys.at[slot, pl.ds(i * page_rows, page_rows)],
                read_sem.at[slot],
            ).start()

        if len(pool) == 1:
            load(0)
        else:
            lax.cond((record & 1) == 0, lambda: load(0), lambda: load(1))

    next_query = partial(_next_query_tile, offsets=offsets, tile_size=q_tile, end=end)

    def row_active(query, i):
        base = query_slot(query)
        return (i >= base) & (i < base + query.count)

    def row_ids(query):
        base = query_slot(query)
        return [jnp.clip(query.start + i - base, 0, tokens - 1) for i in range(q_tile)]

    def row_lengths(query):
        rows = enumerate(row_ids(query))
        return [jnp.where(row_active(query, i), lengths[r], 0) for i, r in rows]

    def group_row_lengths(query):
        if lengths.shape[0] != tokens:
            return row_lengths(query)
        group_start = query.start - query_slot(query)
        group_end = jnp.minimum(group_start + q_tile, offsets[query.page_row + 1])
        return [
            jnp.where(
                (query.count > 0)
                & (group_start + i >= offsets[query.page_row])
                & (group_start + i < group_end),
                lengths[jnp.clip(group_start + i, 0, tokens - 1)],
                0,
            )
            for i in range(q_tile)
        ]

    def live_tiles(query):
        limit = reduce(jnp.maximum, group_row_lengths(query), jnp.int32(0))
        return pl.cdiv(jnp.minimum(limit, out.shape[1]), key_tile)

    if not fp32_head_reduce:
        # The packed BF16 head reduction's query of each head-ordered row.
        owners = _head_order(
            jnp.repeat(jnp.arange(q_tile), heads)[:, None], q_tile, sublanes
        )[:, 0]
        selector = (jnp.arange(q_tile)[:, None] == owners[None, :]).astype(jnp.bfloat16)

    def query_block(state):
        query, following, lookahead, tile_counts, step, tile_base, ready = state
        tile_count, next_tiles, ahead_tiles = tile_counts
        total_tiles = tile_count + next_tiles + ahead_tiles
        q_slot = step & 1
        farthest = next_query(lookahead)

        def key_slot(tile):
            return 0 if reuse_keys else (tile_base + tile) & (config.key_buffers - 1)

        def page_slot(tile):
            return (tile_base + tile) & 3

        def output_slot(tile):
            return 2 * q_slot + (tile & 1)

        copy_queries(following, 1 - q_slot, zero=True)
        lengths_vector = jnp.stack(row_lengths(query))
        maximum_length = reduce(jnp.maximum, group_row_lengths(query))

        def publish(tile, wait=False, slot=None):
            slot = output_slot(tile) if slot is None else slot
            src, sem = scores.at[slot], write_sem.at[slot]
            dst = out.at[:, pl.ds(tile * key_tile, key_tile)]
            _dma_rows(
                src,
                dst,
                sem,
                query.count,
                wait,
                src_start=query_slot(query),
                dst_start=query.start - begin,
            )

        def load_table(future, wait=False):
            first, after = future < tile_count, future - tile_count
            third = after >= next_tiles
            row = jnp.where(
                first,
                query.page_row,
                jnp.where(third, lookahead.page_row, following.page_row),
            )
            tile = jnp.where(first, future, after - jnp.where(third, next_tiles, 0))
            slot = page_slot(future)
            dst = pages.at[pl.ds(slot * page_count, page_count)]
            dma = pltpu.make_async_copy(table.at[row, tile], dst, page_sem.at[slot])
            (dma.wait if wait else dma.start)()

        # The previous query already prefetched up to three tiles from these
        # first two groups. Fill the newly visible part of the lookahead.
        for i in range(3):

            @pl.when(((step == 0) | (i >= tile_count + next_tiles)) & (i < total_tiles))
            def prefill_table(i=i):
                load_table(i)

        release_outputs(q_slot)
        if candidate_block_size is not None:
            block_scores[q_slot] = jnp.full(
                block_scores.shape[1:], -jnp.inf, jnp.float32
            )
        if reuse_keys:
            pl.when(tile_count > 0)(lambda: load_table(0, wait=True))

            # A complete K tile stays resident across query groups of one request.
            # In this mode ready identifies the retained tile's request owner.
            @pl.when((tile_count > 0) & (ready != query.page_row))
            def fill_keys():
                for page in range(tile_pages):
                    load_page(page, page_slot(0), 0)
                src = keys.at[0]
                pltpu.make_async_copy(src, src, read_sem.at[0]).wait()
        else:
            for i in range(2):

                @pl.when((i >= ready) & (i < total_tiles))
                def prefill(i=i):
                    load_table(i, wait=True)
                    for page in range(tile_pages):
                        load_page(page, page_slot(i), key_slot(i))

        copy_queries(query, q_slot, wait=True)
        q_weights = [
            jnp.where(row_active(query, i), weights[r], 0.0)
            for i, r in enumerate(row_ids(query))
        ]
        weight = jnp.concatenate([w[:, None] for w in q_weights])
        if not fp32_head_reduce:
            head_weights = _head_order(weight, q_tile, sublanes)
            mxu_selector = _weighted_selector(
                selector, jnp.stack(q_weights), range(q_tile), sublanes=sublanes
            )
        query_slice = pl.ds(q_slot * q_tile, q_tile)
        if fp32_head_reduce:
            # Query-major rows: the FP32 reduction sums heads per query directly.
            lhs = queries[query_slice].reshape(q_tile * heads, dim).astype(mxu_dtype)
        else:
            lhs = _head_order(
                queries[query_slice].reshape(q_tile * heads, dim), q_tile, sublanes
            )

        def relu(logits):
            if fp32_head_reduce:
                return jnp.maximum(logits, jnp.float32(0))
            return jnp.maximum(logits.astype(jnp.bfloat16), jnp.bfloat16(0))

        def emit_tile(tile, *, prefetch, count=fragments):
            # Only the first `count` fragments are scored; the rest are -inf.
            live_pages = count * mxu_size // PAGE_RECORDS

            metadata, following_slot = page_slot(tile + 2), key_slot(tile + 2)

            def prefetching(fn):
                # `prefetch` is False (static) or a traced flag.
                if prefetch is not False:
                    pl.when(prefetch)(fn)

            def load_pages(first, last):
                for page in range(first, last):
                    load_page(page, metadata, following_slot)

            prefetching(lambda: load_table(tile + 2, wait=True))

            def key_rows(start, count):
                return as_int32(keys[key_slot(tile), pl.ds(start, count)])

            base = tile * key_tile + jnp.arange(PAGE_RECORDS)
            remaining = jnp.maximum(lengths_vector, 0)[:, None] - base[None, :]

            def qk(fragment):
                parts = []
                if page_size != PAGE_RECORDS:
                    for start in range(
                        fragment * mxu_size,
                        (fragment + 1) * mxu_size,
                        min(page_size, mxu_size),
                    ):
                        page, column = divmod(start, page_size)
                        raw = key_rows(
                            page * page_rows,
                            (PAGE_ROWS - 1) * page_size // PAGE_RECORDS,
                        )
                        if page_size < PAGE_RECORDS:
                            raw = jnp.repeat(raw, PAGE_RECORDS // page_size, axis=0)
                            columns = (
                                jnp.arange(PAGE_ROWS - 1)[:, None] * page_size
                                + jnp.arange(PAGE_RECORDS)[None, :] % page_size
                            ) % PAGE_RECORDS
                            words = jnp.take_along_axis(raw, columns, axis=1)[
                                :, :page_size
                            ]
                        else:
                            words = raw.reshape(PAGE_ROWS - 1, page_size)
                        parts.append(
                            words[:, column : column + min(page_size, mxu_size)]
                        )
                    rhs = pltpu.bitcast(jnp.concatenate(parts, axis=1), q.dtype)
                    logits = lax.dot(
                        lhs, rhs.astype(mxu_dtype), preferred_element_type=jnp.float32
                    )
                    return relu(logits)
                for page in range(
                    fragment * mxu_size // PAGE_RECORDS,
                    (fragment + 1) * mxu_size // PAGE_RECORDS,
                ):
                    words = key_rows(page * PAGE_ROWS, PAGE_ROWS - 1)
                    parts.append(pltpu.bitcast(words, q.dtype))
                logits = lax.dot(
                    lhs,
                    jnp.concatenate(parts, axis=1).astype(mxu_dtype),
                    preferred_element_type=jnp.float32,
                )
                return relu(logits)

            block_pending, block_carry = [], []

            def write_blocks(start, values, final):
                # A tile's blocks start at lane `shift` of the row. Each rotated
                # write fills the rest of its vector and spills its tail into the
                # next one, carried in registers: only the tile's first and last
                # vectors touch VMEM outside a plain aligned store.
                rows, width = values.shape
                if width < PAGE_RECORDS:
                    values = jnp.concatenate(
                        [values, jnp.full((rows, PAGE_RECORDS - width), -jnp.inf)],
                        axis=1,
                    )
                shift = tile * tile_blocks % PAGE_RECORDS
                rolled = pltpu.roll(values, shift, axis=1)
                lane = lax.broadcasted_iota(jnp.int32, rolled.shape, 1)
                row = block_scores.at[q_slot]
                base = pl.multiple_of(start - shift, PAGE_RECORDS)
                low = (
                    block_carry.pop()
                    if block_carry
                    else row[:, pl.ds(base, PAGE_RECORDS)]
                )
                row[:, pl.ds(base, PAGE_RECORDS)] = jnp.where(
                    lane >= shift, rolled, low
                )
                if final:
                    row[:, pl.ds(base + PAGE_RECORDS, PAGE_RECORDS)] = jnp.where(
                        lane < shift, rolled, -jnp.inf
                    )
                else:
                    block_carry.append(rolled)

            def publish_block_scores(column, scaled):
                assert candidate_block_size is not None
                local_page = column // PAGE_RECORDS
                blocks_per_page = PAGE_RECORDS // candidate_block_size
                block_pending.append(scaled)
                # One write covers `candidate_block_size` pages of block maxima.
                pages_per_write = candidate_block_size
                if (
                    local_page % pages_per_write == pages_per_write - 1
                    or local_page == live_pages - 1
                ):
                    written = len(block_pending) * blocks_per_page
                    packed = _block_maxima(block_pending, candidate_block_size)
                    packed = packed[:, :written]
                    start = tile * tile_blocks + (local_page + 1) * blocks_per_page
                    start -= written
                    last = (lengths_vector - 1) // candidate_block_size
                    positions = start + jnp.arange(written)
                    write_blocks(
                        start,
                        jnp.where(positions[None, :] == last[:, None], jnp.inf, packed),
                        final=local_page == live_pages - 1,
                    )
                    block_pending.clear()

            def store(fragment, values):
                if page_size != PAGE_RECORDS:
                    scales, masks = [], []
                    for start in range(
                        fragment * mxu_size,
                        (fragment + 1) * mxu_size,
                        min(page_size, mxu_size),
                    ):
                        page, column = divmod(start, page_size)
                        scale = key_rows(page * page_rows, page_rows).reshape(-1)[
                            (PAGE_ROWS - 1) * page_size : PAGE_ROWS * page_size
                        ]
                        scales.append(
                            lax.bitcast_convert_type(
                                scale[column : column + min(page_size, mxu_size)],
                                jnp.float32,
                            )
                        )
                        valid = (page_record(page, page_slot(tile)) & 2) != 0
                        masks.append(
                            jnp.full((min(page_size, mxu_size),), valid, jnp.int32)
                        )
                    scaled = values * jnp.concatenate(scales)[None, :]
                    positions = (
                        tile * key_tile + fragment * mxu_size + jnp.arange(mxu_size)
                    )
                    scaled = jnp.where(
                        (jnp.concatenate(masks)[None, :] != 0)
                        & (lengths_vector[:, None] > positions[None, :]),
                        scaled,
                        -jnp.inf,
                    )
                    scores[
                        output_slot(tile), :, pl.ds(fragment * mxu_size, mxu_size)
                    ] = scaled
                    if candidate_block_size is not None:
                        for offset in range(0, mxu_size, PAGE_RECORDS):
                            publish_block_scores(
                                fragment * mxu_size + offset,
                                scaled[:, offset : offset + PAGE_RECORDS],
                            )
                    return
                for offset in range(0, mxu_size, PAGE_RECORDS):
                    local_page = (fragment * mxu_size + offset) // PAGE_RECORDS
                    valid = (page_record(local_page, page_slot(tile)) & 2) != 0
                    scale_row = (local_page + 1) * PAGE_ROWS - 1
                    scale = lax.bitcast_convert_type(
                        key_rows(scale_row, 1), jnp.float32
                    )
                    scaled = values[:, offset : offset + PAGE_RECORDS] * scale
                    column = local_page * PAGE_RECORDS
                    bound = jnp.where(valid, column, jnp.iinfo(jnp.int32).max)
                    scaled = jnp.where(remaining > bound, scaled, -jnp.inf)
                    scores[output_slot(tile), :, pl.ds(column, PAGE_RECORDS)] = scaled
                    if candidate_block_size is not None:
                        publish_block_scores(column, scaled)

            pending = {}
            depth = config.issue_depth
            # Prefetch still loads every page of the next tile.
            for stage in range(max(count + depth, fragments)):
                first = pl.cdiv(stage * mxu_size, page_size)
                last = pl.cdiv((stage + 1) * mxu_size, page_size)
                middle = (first + last + 1) // 2
                if stage < fragments:
                    prefetching(partial(load_pages, first, middle))
                if stage < count:
                    pending[stage] = qk(stage)
                if depth <= stage < count + depth:
                    fragment = stage - depth
                    if fp32_head_reduce:
                        values = _reduce_heads_f32(
                            pending.pop(fragment), weight, q_tile
                        )
                    else:
                        values = _reduce_heads(
                            pending.pop(fragment),
                            head_weights,
                            mxu_selector,
                            sublanes=sublanes,
                            use_mxu=_reduce_on_mxu(
                                fragment, stage, count, every=4, drain=0
                            ),
                        )
                    store(fragment, values)
                if stage < fragments:
                    prefetching(partial(load_pages, middle, last))
            if count < fragments:
                slot, start = output_slot(tile), count * mxu_size
                scores[slot, :, pl.ds(start, key_tile - start)] = jnp.full(
                    (q_tile, key_tile - start), -jnp.inf, jnp.float32
                )

        # Partial tiles whose rows all end in the first half score only that
        # half; four-fragment steps keep the -inf fills lane-aligned.
        half = pl.cdiv(pl.cdiv(fragments, 2), 4) * 4

        def step_tile(tile, _):
            # Four slots retain the current mask while prefetching metadata
            # one tile ahead of the two-tile K prefetch.
            pl.when(tile + 3 < total_tiles)(lambda: load_table(tile + 3))
            src = keys.at[key_slot(tile)]
            if not reuse_keys:
                pltpu.make_async_copy(src, src, read_sem.at[key_slot(tile)]).wait()
            pl.when(tile >= 2)(lambda: publish(tile - 2, wait=True))
            prefetch = False if reuse_keys else tile + 2 < total_tiles
            emit = partial(emit_tile, tile, prefetch=prefetch)
            # Every tile takes the masked path: the extra selects are free next
            # to the MXU/VPOP bound, and one emit family halves the code size.
            if half >= fragments:
                emit()
            else:
                lax.cond(
                    maximum_length - tile * key_tile <= half * mxu_size,
                    lambda: emit(count=half),
                    emit,
                )
            publish(tile)

        if tiles == 1:
            pl.when(tile_count > 0)(lambda: step_tile(jnp.int32(0), None))
        else:
            lax.fori_loop(0, tile_count, step_tile, None)

        # The last two live tiles' publishes stay in flight until this slot pair
        # is reused (release_outputs); padding below drains them first.
        in_flight = (tile_count > 0) if prefilled else (tile_count == tiles)
        if tiles == 1:
            counts[2 * q_slot] = jnp.where(in_flight, query.count, 0)
        else:
            # Consecutive tiles alternate slots, so these are the pair's two slots.
            counts[output_slot(tile_count - 2)] = jnp.where(
                in_flight & (tile_count > 1), query.count, 0
            )
            counts[output_slot(tile_count - 1)] = jnp.where(in_flight, query.count, 0)

        # A prefilled output already holds -inf past the live tiles.
        if not prefilled:

            @pl.when(tile_count < tiles)
            def fill_padding():
                @pl.when(tile_count > 0)
                def drain():
                    publish(tile_count - 1, wait=True)
                    pl.when(tile_count > 1)(lambda: publish(tile_count - 2, wait=True))

                scores[output_slot(0)] = jnp.full(
                    scores.shape[1:], -jnp.inf, jnp.float32
                )
                for wait in (False, True):

                    def body(tile, _, wait=wait):
                        publish(tile, wait=wait, slot=output_slot(0))

                    lax.fori_loop(tile_count, tiles, body, None)

        if candidate_block_size is not None:
            assert block_out is not None
            _dma_rows(
                block_rows(q_slot),
                block_out,
                block_sem.at[q_slot],
                query.count,
                src_start=query_slot(query),
                dst_start=query.start - begin,
            )
            counts[4 + q_slot] = query.count

        return (
            following,
            lookahead,
            farthest,
            (next_tiles, ahead_tiles, live_tiles(farthest)),
            step + 1,
            tile_base + tile_count,
            jnp.where(tile_count > 0, query.page_row, ready)
            if reuse_keys
            else jnp.minimum(2, next_tiles + ahead_tiles),
        )

    zero = jnp.int32(0)
    first = next_query(QueryTile(begin, zero, zero))
    second = next_query(first)
    third = next_query(second)
    initial = (first, second, third)
    for slot in range(6):
        counts[slot] = jnp.int32(0)
    copy_queries(first, 0, zero=True)
    lax.while_loop(
        lambda state: state[0].start < end,
        query_block,
        (
            *initial,
            tuple(live_tiles(q) for q in initial),
            zero,
            zero,
            jnp.int32(-1) if reuse_keys else zero,
        ),
    )
    release_outputs(0)
    release_outputs(1)


def _kernel_with_block_scores(
    offsets,
    lengths,
    query_start,
    inputs,
    out,
    block_out,
    scratch,
    *,
    config,
    info,
    layout,
    reuse_keys,
    candidate_block_size,
    fp32_head_reduce=False,
    access_hints=True,
):
    _kernel(
        offsets,
        lengths,
        query_start,
        inputs,
        out,
        scratch,
        config=config,
        info=info,
        layout=layout,
        reuse_keys=reuse_keys,
        block_out=block_out,
        candidate_block_size=candidate_block_size,
        fp32_head_reduce=fp32_head_reduce,
        access_hints=access_hints,
    )


@jax.jit(
    static_argnames=(
        "cache_layout",
        "max_model_len",
        "query_size",
        "query_count",
        "reuse_keys",
        "candidate_block_size",
        "fp32_head_reduce",
        "fill_dead_tiles",
        "interpret",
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
    candidate_block_size: int | None = None,
    fp32_head_reduce: bool = False,
    fill_dead_tiles: bool = True,
    interpret: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Return FP32 scores for the query window, with invalid positions set to -inf.

    Args:
        q: FP8 E4M3FN [T,32,128], in request order.
        kv_cache: One or two int32 or uint32 [rows,128] banks in fp8.cache format.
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
        reuse_keys: Keep a single complete K tile resident across query groups
            belonging to the same request. Multi-tile outputs retain prefetching.
        candidate_block_size: Also return visible block maxima with the newest
            visible block forced to +inf; blocks must divide the packed record width.
        fp32_head_reduce: Keep relu(q.k) and the head weights in FP32 through the
            head sum, with q.k on bf16 MXU operands (exact FP8 upcasts) instead
            of FP8 ones. False rounds both to BF16 and reduces in packed BF16.
        fill_dead_tiles: False leaves the key tiles past a query tile's
            context unwritten (their scores are undefined; columns past a row's
            context inside its live tiles are still -inf), for a consumer that
            reads no score at or past a row's ``context_lens``. Only multi-tile
            outputs without ``candidate_block_size`` have dead tiles to fill.
        interpret: Run the kernel in Pallas TPU interpret mode.
    """
    tokens, heads, dim = q.shape
    tokens = tokens if query_count is None else query_count
    banks = kv_cache if isinstance(kv_cache, tuple) else (kv_cache,)
    layout = cache_layout or PackedFP8Layout(
        sum(bank.shape[0] for bank in banks) // PAGE_ROWS
    )
    layout.validate(tuple(bank.shape[0] for bank in banks))
    if candidate_block_size is not None and not supports_candidate_publication(
        candidate_block_size
    ):
        raise ValueError(
            "Fused publication requires a positive block size "
            "dividing the packed record width"
        )
    tile = paged_mqa_query_tile(query_size, heads, fp32_head_reduce)
    config = PACKED_FP8_MQA_CONFIG
    config = replace(
        config,
        query_tile=tile,
        key_tile=paged_mqa_key_tile(max_model_len, layout.page_size, config.key_tile),
    )
    width = pl.cdiv(max_model_len, config.key_tile) * config.key_tile
    if tokens == 0 or width == 0:
        empty = jnp.empty((tokens, max_model_len), jnp.float32)
        if candidate_block_size is not None:
            return empty, jnp.empty(
                (tokens, pl.cdiv(max_model_len, candidate_block_size)), jnp.float32
            )
        return empty
    info = cast(pltpu.TpuInfo, pltpu.get_tpu_info())
    page_count = width // layout.page_size
    tile_pages = config.key_tile // layout.page_size
    page_ids = block_table[:, :page_count]
    page_ids = jnp.pad(
        page_ids, ((0, 0), (0, page_count - page_ids.shape[1])), constant_values=-1
    )
    table = _encode_page_table(page_ids, layout, banks[0].shape[0], tile_pages)
    page_count = pl.cdiv(tile_pages, info.num_lanes) * info.num_lanes
    table = jnp.pad(
        table.reshape(page_ids.shape[0], -1, tile_pages),
        ((0, 0), (0, 0), (0, page_count - tile_pages)),
    )
    scratch = (
        (
            pltpu.VMEM((2 * tile, heads, dim), q.dtype),
            pltpu.VMEM(
                (config.key_buffers, tile_pages * layout.page_rows, dim),
                bank_dtype(banks),
            ),
            pltpu.VMEM((4, tile, config.key_tile), jnp.float32),
            pltpu.SMEM((6,), jnp.int32),
            pltpu.SMEM((4 * page_count,), jnp.int32),
        ),
        tuple(
            pltpu.SemaphoreType.DMA(shape)
            for shape in ((config.key_buffers,), (4, tile), (2,), (4,))
        ),
    )
    hbm, vmem = (pl.BlockSpec(memory_space=s) for s in (pltpu.HBM, pltpu.VMEM))
    prefetched = (query_start_loc, context_lens, jnp.asarray(query_start, jnp.int32))
    inputs = (q, weights * q_scale, banks, table)
    in_specs = (hbm, vmem, tuple(hbm for _ in banks), hbm)
    # Multi-tile rows publish only their live tiles into an output that starts
    # at -inf: one dense fill instead of a row DMA per padding tile.
    prefilled = width > config.key_tile and candidate_block_size is None
    aliases = {}
    if prefilled and fill_dead_tiles:
        inputs += (jnp.full((tokens, width), -jnp.inf, jnp.float32),)
        in_specs += (hbm,)
        # The buffer is the last operand, after the scalar-prefetch ones.
        aliases = {len(prefetched) + len(jax.tree.leaves(inputs)) - 1: 0}
    kernel = partial(
        _kernel,
        config=config,
        info=info,
        layout=layout,
        reuse_keys=reuse_keys and width == config.key_tile,
        fp32_head_reduce=fp32_head_reduce,
        access_hints=not interpret,
        prefilled=prefilled,
    )
    out_shape = jax.ShapeDtypeStruct((tokens, width), jnp.float32)
    out_specs = hbm
    if candidate_block_size is not None:
        blocks = width // candidate_block_size
        # One spare vector for the last unaligned tile write.
        block_columns = (pl.cdiv(blocks, info.num_lanes) + 1) * info.num_lanes
        scratch = (
            (*scratch[0], pltpu.VMEM((2, tile, block_columns), jnp.float32)),
            (*scratch[1], pltpu.SemaphoreType.DMA((2, tile))),
        )
        kernel = partial(
            _kernel_with_block_scores,
            config=config,
            info=info,
            layout=layout,
            reuse_keys=reuse_keys and width == config.key_tile,
            candidate_block_size=candidate_block_size,
            fp32_head_reduce=fp32_head_reduce,
            access_hints=not interpret,
        )
        out_shape = (
            out_shape,
            # Lane-aligned row DMAs; the -inf tail is sliced off below.
            jax.ShapeDtypeStruct(
                (tokens, pl.cdiv(blocks, info.num_lanes) * info.num_lanes),
                jnp.float32,
            ),
        )
        out_specs = (hbm, hbm)
    result = pl.pallas_call(
        kernel,
        out_shape=out_shape,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(prefetched),
            grid=(1,),
            in_specs=(in_specs,),
            out_specs=out_specs,
            scratch_shapes=(scratch,),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=info.vmem_capacity_bytes,
            disable_bounds_checks=True,
        ),
        interpret=pltpu.InterpretParams() if interpret else False,
        input_output_aliases=aliases,
        name="fp8_paged_mqa_logits_dense",
    )(*prefetched, inputs)
    if candidate_block_size is not None:
        scores, blocks = result
        return scores[:, :max_model_len], blocks[
            :, : pl.cdiv(max_model_len, candidate_block_size)
        ]
    return result[:, :max_model_len]
