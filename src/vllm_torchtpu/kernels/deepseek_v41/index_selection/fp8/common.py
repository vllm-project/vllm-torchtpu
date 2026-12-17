# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared launch, query grouping, and head reductions for FP8 MQA kernels."""

from abc import ABC, abstractmethod
from functools import partial, reduce
from typing import NamedTuple, cast

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from .cache import PAGE_RECORDS, PAGE_ROWS, PackedFP8Layout

# Calls of the gathered FP8 MQA scorer of at most this many query rows ask for
# the scoped VMEM they use plus `_VMEM_HEADROOM`, not the whole VMEM: a call
# holding all of it makes XLA evict every small live value around it and
# fetch it back, exposed, afterwards. Larger calls keep all of it, and so does
# the dense scorer, which ran 3-4x slower under the same limit.
DECODE_VMEM_ROWS = 64
_VMEM_HEADROOM = 8 << 20


def _padded_bytes(shape, dtype) -> int:
    """VMEM bytes of an array in (sublane, 128-lane) tiles; 1-D in 1024s."""
    itemsize = jnp.dtype(dtype).itemsize
    if len(shape) == 1:
        return pl.cdiv(shape[0], 1024) * 1024 * itemsize
    sublanes = 8 * max(1, 4 // itemsize)
    lead = reduce(lambda a, b: a * b, shape[:-2], 1)
    rows = pl.cdiv(shape[-2], sublanes) * sublanes
    lanes = pl.cdiv(shape[-1], 128) * 128
    return lead * rows * lanes * itemsize


def scoped_vmem_limit(rows, scratch, vmem_inputs, capacity) -> int:
    """``vmem_limit_bytes`` of a scorer call of ``rows`` query rows: every
    VMEM scratch buffer and VMEM-resident input (shape/dtype), tile-padded,
    plus headroom, at decode sizes; ``capacity`` otherwise."""
    if rows > DECODE_VMEM_ROWS:
        return capacity
    # Scratch also holds SMEM refs and bare semaphore types (no memory space).
    arrays = [
        s
        for s in jax.tree.leaves(scratch)
        if getattr(s, "memory_space", None) == pltpu.VMEM
    ]
    used = sum(_padded_bytes(a.shape, a.dtype) for a in (*arrays, *vmem_inputs))
    return min(capacity, used + _VMEM_HEADROOM)


class QueryTile(NamedTuple):
    start: jax.Array
    count: jax.Array
    page_row: jax.Array


def _next_query_tile(query, offsets, tile_size, end):
    start = query.start + query.count
    request = lax.while_loop(
        lambda r: (r < offsets.shape[0] - 2) & (start >= offsets[r + 1]),
        lambda r: r + 1,
        query.page_row,
    )
    return QueryTile(
        start,
        jnp.minimum(tile_size, jnp.minimum(offsets[request + 1], end) - start),
        request,
    )


def _head_groups(queries, heads, sublanes):
    start = 0
    while start < queries:
        count = 1 << ((queries - start).bit_length() - 1)
        copies = sublanes // count
        yield start, count, heads // (2 * copies), copies
        start += count


def _head_order(x, queries, sublanes):
    heads, width = x.shape[0] // queries, x.shape[-1]
    x = x.reshape(queries, heads, width)
    parts = []
    for start, count, groups, copies in _head_groups(queries, heads, sublanes):
        part = x[start : start + count]
        if x.dtype == jnp.float32:
            low = part[:, : heads // 2].transpose(1, 0, 2)
            high = part[:, heads // 2 :].transpose(1, 0, 2)
            part = pltpu.pack_elementwise((low, high), packed_dtype=jnp.bfloat16)
        else:
            part = part.reshape(count, 2, groups, copies, width)
            part = part.transpose(2, 3, 0, 1, 4)
        parts.append(part.reshape(-1, width))
    ordered = jnp.concatenate(parts)
    return pltpu.bitcast(ordered, jnp.bfloat16) if x.dtype == jnp.float32 else ordered


def _head_columns(queries, heads, sublanes):
    """Head index of each head-ordered row, matching `_head_order`.

    Built from iota arithmetic so Pallas kernels capture no constants.
    """
    j = lax.broadcasted_iota(jnp.int32, (1, queries * heads), 1)
    columns = jnp.zeros_like(j)
    for start, count, groups, copies in _head_groups(queries, heads, sublanes):
        # Part rows follow (group, copy, query, half) of a [count, 2, groups,
        # copies] block; the head is half * groups * copies + group * copies + copy.
        local = j - start * heads
        half, copy = local % 2, local // (2 * count) % copies
        group = local // (2 * count * copies)
        inside = (local >= 0) & (local < count * heads)
        head = half * (groups * copies) + group * copies + copy
        columns = jnp.where(inside, head, columns)
    return columns


def _weighted_selector(selector, weights, rows, *, sublanes):
    """Fold per-query head weights into the MXU head-reduction selector."""
    queries, heads = selector.shape[0], weights.shape[-1]
    columns = _head_columns(queries, heads, sublanes)
    spread = lax.broadcasted_iota(jnp.int32, (heads, queries * heads), 0) == columns
    # Row i holds query i's weights at its head-ordered product columns. The
    # one-hot BF16 pass is exact for the BF16 weights the selector keeps.
    rows = jnp.concatenate([weights[r][None, :] for r in rows])
    expanded = lax.dot(
        rows.astype(jnp.bfloat16),
        spread.astype(jnp.bfloat16),
        preferred_element_type=jnp.float32,
    )
    return (selector.astype(jnp.float32) * expanded).astype(jnp.bfloat16)


def _paired_order(rows, heads, *, features=False, sublanes=None, width=None):
    order = rows.reshape(-1, 2, heads // 2, rows.shape[-1]).transpose(2, 1, 0, 3)
    val = order.reshape(rows.shape).astype(rows.dtype if features else jnp.bfloat16)
    if not features and sublanes is not None and width is not None:
        vec = 2 * sublanes
        val = jnp.broadcast_to(
            val.reshape(-1, vec, 1), (val.shape[0] // vec, vec, width)
        )
    return val


def _paired_operands(x, plan, heads, *, features=False, sublanes=None, width=None):
    pad = x.shape[-1] if features else 0
    low = jnp.pad(x, ((0, 0), (0, pad)))
    high = jnp.pad(x, ((0, 0), (pad, 0)))
    cache = {}
    out = []
    for _, left, right in plan:
        key = (left, right.start, right.stop)
        if key not in cache:
            start, end = right.start * heads, right.stop * heads
            rows = jnp.concatenate((low[: left * heads], high[start:end]))
            cache[key] = _paired_order(
                rows, heads, features=features, sublanes=sublanes, width=width
            )
        out.append(cache[key])
    return tuple(out)


def _paired_scores(products, weights, heads, sublanes):
    """Reduce two sublane vectors at a time, then fold each query's partial sums."""
    p = products.reshape(-1, 2 * sublanes, products.shape[-1])
    w = (
        weights
        if weights.shape == p.shape
        else jnp.broadcast_to(weights.reshape(*p.shape[:2], 1), p.shape)
    )
    total = reduce(jnp.add, p.astype(jnp.float32) * w.astype(jnp.float32))
    rows = products.shape[0] // heads
    if rows < sublanes:
        summed = total[:sublanes] + total[sublanes:]
        for bit in reversed(range((sublanes // rows).bit_length() - 1)):
            summed = summed + pltpu.roll(summed, rows << bit, axis=0)
        return summed[:rows]
    return reduce(jnp.add, jnp.split(total, total.shape[0] // rows))


def _reduce_on_mxu(fragment, stage, count, *, every, drain=0):
    """Every `every`-th fragment, and the first `drain` drain stages, use the MXU."""
    periodic = (stage < count) & (fragment % every == every - 1)
    return periodic | ((stage >= count) & (stage - count < drain))


def _reduce_heads(products, weights, selector, *, sublanes, use_mxu):
    """Weighted head sums; MXU fragments take weights from ``selector``."""
    if use_mxu:
        return lax.dot(selector, products, preferred_element_type=jnp.float32)
    unpack = partial(
        pltpu.unpack_elementwise, packed_dtype=jnp.bfloat16, unpacked_dtype=jnp.float32
    )
    products = products * weights
    queries, width = selector.shape[0], products.shape[-1]
    heads = products.shape[0] // queries
    values = None
    for start, count, groups, _ in _head_groups(queries, heads, sublanes):
        rows = products[start * heads : (start + count) * heads]
        # Sum head pairs in packed BF16, unpacking once per vector.
        total = reduce(jnp.add, list(rows.reshape(groups, 2 * sublanes, width)))
        packed = pltpu.bitcast(total, jnp.uint32)
        summed = unpack(packed, index=0) + unpack(packed, index=1)
        for bit in reversed(range((sublanes // count).bit_length() - 1)):
            summed += pltpu.roll(summed, count << bit, axis=0)
        if values is not None:
            summed = jnp.where(jnp.arange(sublanes)[:, None] < start, values, summed)
        values = summed
    return cast(jax.Array, values)[:queries]


def _dma_rows(
    src,
    dst,
    sem,
    count,
    wait=False,
    src_start=0,
    dst_start=0,
    size=None,
    block_rows=0,
):
    cols = slice(None) if size is None else pl.ds(0, size)
    if (
        block_rows
        and not sem.shape
        and src.ndim == 2
        and src_start == 0
        and src.shape[0] == block_rows
        and dst.shape[0] >= block_rows
    ):
        aligned = ((dst_start % block_rows) == 0) & (count == block_rows)

        def bulk():
            source = src.at[pl.ds(0, block_rows), cols]
            target = dst.at[
                pl.ds(pl.multiple_of(dst_start, block_rows), block_rows), cols
            ]
            dma = pltpu.make_async_copy(source, target, sem)
            (dma.wait if wait else dma.start)()

        def single():
            _dma_rows(
                src,
                dst,
                sem,
                count,
                wait=wait,
                src_start=src_start,
                dst_start=dst_start,
                size=size,
            )

        lax.cond(aligned, bulk, single)
        return
    for local in range(min(src.shape[0], dst.shape[0])):

        @pl.when(local < count)
        def copy(local=local):
            source = src.at[pl.ds(src_start + local, 1), cols]
            target = dst.at[pl.ds(dst_start + local, 1), cols]
            completion = sem.at[local] if sem.shape else sem
            dma = pltpu.make_async_copy(source, target, completion)
            (dma.wait if wait else dma.start)()


def _dense_page_table(
    table, layout, first_bank_rows, length, key_tile, lanes, row_shift
):
    """Encode bank-local page addresses and pack lane-aligned tables for SMEM."""
    tile_pages = key_tile // layout.page_size
    pages = pl.cdiv(length, key_tile) * tile_pages
    ids = table[:, :pages]
    ids = jnp.pad(ids, ((0, 0), (0, pages - ids.shape[1])), constant_values=-1)
    valid = (ids >= 0) & (ids < layout.pages)
    # Spread invalid reads so repeated accesses to page zero do not serialize.
    safe = jnp.where(valid, ids, jnp.arange(pages) % layout.pages)
    rows = layout.page_offset + safe * layout.page_stride
    bank = (rows >= first_bank_rows).astype(jnp.int32)
    rows = rows - bank * first_bank_rows
    valid_bit = valid.astype(jnp.int32) << 1
    record = (bank << 31) | (rows << row_shift) | valid_bit
    prefix = jnp.min(jnp.where(valid, pages, jnp.arange(pages)), axis=1)
    record = record.reshape(len(ids), -1, tile_pages)
    pad = pl.cdiv(tile_pages, lanes) * lanes - tile_pages
    return jnp.pad(record, ((0, 0), (0, 0), (0, pad))), prefix


def _dense_cache(kv_cache, cache_layout):
    banks = kv_cache if isinstance(kv_cache, tuple) else (kv_cache,)
    rows = tuple(bank.shape[0] for bank in banks)
    layout = cache_layout or PackedFP8Layout(sum(rows) // PAGE_ROWS)
    layout.validate(rows)
    if layout.page_size % PAGE_RECORDS:
        raise ValueError(f"Dense FP8 pages must contain whole {PAGE_RECORDS}-key parts")
    return banks, layout


class DenseKernel:
    """Buffers, DMA semaphores and query bounds shared by the dense scorers."""

    def __init__(
        self,
        smem,
        inputs,
        refs,
        config,
        info,
        layout,
        block,
        *,
        pad_tail=True,
        sanitize=False,
    ):
        self.config, self.layout, self.block = config, layout, block
        self.q, weights, self.pool, self.table = inputs
        self.out, *extra, (buffers, semaphores) = refs
        self.queries, keys, self.scores = buffers[:3]
        self.counts, self.pages = buffers[3:5]
        self.read_sem, self.write_sem, self.q_sem, self.page_sem = semaphores[:4]
        buf_idx, sem_idx = 5, 4
        if pad_tail:
            self.padding = buffers[buf_idx]
            self.pad_sem = semaphores[sem_idx]
            buf_idx += 1
            sem_idx += 1
        else:
            self.padding = None
            self.pad_sem = None
        if block:
            self.maxima, self.maxima_out, self.maxima_sem = (
                buffers[buf_idx],
                extra[0],
                semaphores[sem_idx],
            )
            buf_idx += 1
            sem_idx += 1
        if sanitize:
            self.sanitize_buf = buffers[buf_idx]
            self.sanitize_sem = semaphores[sem_idx]
        else:
            self.sanitize_buf = None
            self.sanitize_sem = None
        self.weights = pltpu.annotate(weights, no_store=True)
        self.keys = pltpu.annotate(keys, no_store=True)
        self.tokens, self.heads, self.dim = self.q.shape
        self.lengths, self.begin = smem[1], smem[2][()]
        self.q_tile, self.key_tile = config.query_tile, config.key_tile
        self.page_count = self.table.shape[-1]
        self.score_cols = self.table.shape[1] * self.key_tile
        self.end = self.begin + self.out.shape[0]
        self.query_bounds = smem[0], self.q_tile, self.end
        self.tiles = self.table.shape[1]
        self.mxu_size, self.sublanes = info.mxu_column_size, info.num_sublanes
        self.fragments = self.key_tile // self.mxu_size
        self.parts, self.lanes = layout.page_size // PAGE_RECORDS, info.num_lanes

    def next_query(self, query):
        return _next_query_tile(query, *self.query_bounds)

    def page_record(self, i, slot):
        # Flat SMEM saves scalar address work in masked tiles.
        return self.pages[slot * self.page_count + i]


# SMEM page tables: a step reads those of tiles t to t + 3 while t + 4 loads
# (5 live); 8 keeps the slot a bit mask.
PAGE_TABLE_SLOTS = 8


class DenseQueryBlock(ABC):
    """Shared page-table and output ring for a group of query rows."""

    def __init__(self, kernel, state):
        self.k = kernel
        self.step, self.tile_base, self.ready = state[-3:]
        self.q_slot = self.step & 1

    @abstractmethod
    def owner(self, future) -> tuple:
        """Return request row and local tile, followed by any prefetch metadata."""

    def page_slot(self, tile):
        return (self.tile_base + tile) & (PAGE_TABLE_SLOTS - 1)

    def output_slot(self, tile):
        return 2 * self.q_slot + (tile & 1)

    def load_table(self, future, wait=False):
        k = self.k
        row, tile = self.owner(future)[:2]
        slot = self.page_slot(future)
        dst = k.pages.at[pl.ds(slot * k.page_count, k.page_count)]
        dma = pltpu.make_async_copy(k.table.at[row, tile], dst, k.page_sem.at[slot])
        (dma.wait if wait else dma.start)()


class DenseOutput(NamedTuple):
    """Shape of a dense query window and optional indexer outputs."""

    rows: int
    length: int
    block: int

    def empty_result(self):
        tokens, length, block = self
        if block and (block < 0 or block & (block - 1) or PAGE_RECORDS % block):
            raise ValueError(
                f"block_maxima must be a power of two dividing {PAGE_RECORDS}"
            )
        if tokens and length:
            return None
        scores = jnp.empty((tokens, length), jnp.float32)
        return (
            (scores, jnp.empty((tokens, pl.cdiv(length, block)), jnp.float32))
            if block
            else scores
        )


def _call_dense(
    kernel_type,
    static,
    smem,
    inputs,
    output,
    *,
    write_shape,
    name,
    pad_tail=True,
    sanitize_rows=0,
):
    """Launch a dense scorer and trim its lane-aligned outputs."""
    config, info = static[:2]
    tokens, max_model_len, block = output
    q, _, banks, table = inputs
    tile, key_tile = config.query_tile, config.key_tile
    heads, dim = q.shape[1:]
    width = table.shape[1] * key_tile
    key_rows = key_tile // PAGE_RECORDS * PAGE_ROWS
    lanes = info.num_lanes
    maxima_tile = pl.cdiv(key_tile, block * lanes) * lanes if block else 0
    buffers = (
        pltpu.VMEM((2 * tile, heads, dim), q.dtype),
        pltpu.VMEM((config.key_buffers, key_rows, dim), jnp.int32),
        pltpu.VMEM((4, tile, key_tile), jnp.float32),
        pltpu.SMEM((8,), jnp.int32),
        pltpu.SMEM((PAGE_TABLE_SLOTS * table.shape[-1],), jnp.int32),
    )
    sems = ((config.key_buffers,), write_shape, (2,), (PAGE_TABLE_SLOTS,))
    if pad_tail:
        buffers += (pltpu.VMEM((tile, key_tile), jnp.float32),)
        sems += ((2,),)
    if block:
        buffers += (pltpu.VMEM((4, tile, maxima_tile), jnp.float32),)
        sems += (write_shape,)
    if sanitize_rows:
        buffers += (pltpu.VMEM((2, sanitize_rows, PAGE_RECORDS), jnp.int32),)
        sems += ((1,),)
    hbm, vmem = (pl.BlockSpec(memory_space=s) for s in (pltpu.HBM, pltpu.VMEM))
    score_out = jax.ShapeDtypeStruct((tokens, width), jnp.float32)
    outputs = (
        (
            score_out,
            jax.ShapeDtypeStruct((tokens, table.shape[1] * maxima_tile), jnp.float32),
        )
        if block
        else (score_out,)
    )
    out_specs = (hbm,) * len(outputs)
    scratch = (buffers, tuple(pltpu.SemaphoreType.DMA(s) for s in sems))

    def kernel(metadata, inputs, *refs):
        scorer = kernel_type(metadata, inputs, refs, *static)
        scorer.run()

    result = pl.pallas_call(
        kernel,
        out_shape=outputs if block else outputs[0],
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=((hbm, vmem, (hbm,) * len(banks), hbm),),
            out_specs=out_specs if block else hbm,
            scratch_shapes=(scratch,),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=info.vmem_capacity_bytes,
            disable_bounds_checks=True,
        ),
        name=name,
    )(smem, inputs)
    if block:
        scores, maxima = result[:2]
        maxima = maxima.reshape(tokens, -1, maxima_tile)[..., : key_tile // block]
        maxima = maxima.reshape(tokens, width // block)
        return scores[:, :max_model_len], maxima[:, : pl.cdiv(max_model_len, block)]
    if max_model_len == width:
        return result
    return result[:, :max_model_len]
