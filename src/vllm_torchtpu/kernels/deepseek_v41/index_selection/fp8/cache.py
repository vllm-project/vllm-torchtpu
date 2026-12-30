# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Feature-major FP8 pages with an in-page FP32 scale per key.

For token t and feature d, byte d%4 of word [d//4,t] contains K[t,d].
Field 32 holds scales[t] as FP32 bits. Each [33,page_size] page is rounded
to whole owner rows. Unwritten keys are masked by sequence lengths.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import rank_sort

from .prepare import prepare_sorted_fp8, supports_sorted_fp8

PAGE_RECORDS = 128
PAGE_ROWS = 33

# Stage up to 128 touched pages, stopping at the sorted invalid-record tail.
PACKED_FP8_WRITE_BATCH = 128
# Writes of this many records or more (prefill chunks: a few pages of long runs)
# take `_write_page_runs`; decode buckets (many pages of 1-3 records) keep the
# record-walking writer, which is faster there (288 records: 40.6 vs 52.7 us).
_PLANNED_WRITE_RECORDS = 1024


def quantize_index_rows(values: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return E4M3 values, FP32 scales and E8M0 scale bytes for D128 vectors."""
    # One power-of-two scale covers each post-RoPE vector, independent of layout.
    if values.shape[-1] != 128:
        raise ValueError("V4.1 FP8 index vectors must have 128 channels")
    values = values.astype(jnp.float32)
    amax = jnp.maximum(jnp.abs(values).max(axis=-1), 1e-4)
    exponent = jnp.ceil(jnp.log2(amax / 448.0)).astype(jnp.int32)
    scale_bytes = (exponent + 127).astype(jnp.uint8)
    scales = jax.lax.bitcast_convert_type(
        scale_bytes.astype(jnp.uint32) << 23, jnp.float32
    )
    quantized = (values / scales[..., None]).astype(jnp.float8_e4m3fn)
    return quantized, scales, scale_bytes


@dataclass(frozen=True, init=False)
class PackedFP8Layout:
    """Location of this layer's pages inside one or two shared word-row owners."""

    pages: int
    page_stride: int
    page_offset: int
    page_size: int

    def __init__(
        self,
        pages: int,
        page_stride: int | None = None,
        page_offset: int = 0,
        page_size: int = PAGE_RECORDS,
    ) -> None:
        rows = (PAGE_ROWS * page_size + PAGE_RECORDS - 1) // PAGE_RECORDS
        for name, value in (
            ("pages", pages),
            ("page_stride", rows if page_stride is None else page_stride),
            ("page_offset", page_offset),
            ("page_size", page_size),
        ):
            object.__setattr__(self, name, value)

    @property
    def page_rows(self) -> int:
        return (PAGE_ROWS * self.page_size + PAGE_RECORDS - 1) // PAGE_RECORDS

    def validate(self, bank_rows: tuple[int, ...]) -> None:
        if self.page_size < 1 or self.page_size & (self.page_size - 1):
            raise ValueError("Packed FP8 page capacity must be a power of two")
        if len(bank_rows) not in (1, 2) or any(
            rows < self.page_rows for rows in bank_rows
        ):
            raise ValueError("Packed FP8 cache requires one or two nonempty banks")
        if self.pages < 1 or self.page_stride < self.page_rows or self.page_offset < 0:
            raise ValueError("Packed FP8 pages require nonoverlapping page slots")
        end = self.page_offset + (self.pages - 1) * self.page_stride + self.page_rows
        if end > sum(bank_rows) or max(bank_rows) >= 1 << 29:
            raise ValueError("Packed FP8 page addresses exceed their owners")
        if len(bank_rows) == 2:
            page = min(
                self.pages - 1,
                max(0, (bank_rows[0] - self.page_offset) // self.page_stride),
            )
            start = self.page_offset + page * self.page_stride
            if start < bank_rows[0] < start + self.page_rows:
                raise ValueError("A packed FP8 page must not cross the bank boundary")


def _record_addresses(records: jax.Array, layout: PackedFP8Layout):
    valid = (records >= 0) & (records < layout.pages * layout.page_size)
    safe = jnp.clip(records, 0, layout.pages * layout.page_size - 1)
    base = layout.page_offset + (safe // layout.page_size) * layout.page_stride
    return base, safe % layout.page_size, valid


def _plan_page_runs(
    banks: tuple[jax.Array, ...],
    bases: jax.Array,
    columns: jax.Array,
    page_rows: int,
    carry: jax.Array | None = None,
) -> tuple[jax.Array, ...]:
    """Sort writes by page (then column) and number their pages and runs.

    Returns the sort order (or ``carry``'s rows in sorted order), then per
    sorted record its page base (``total rows`` for invalid records, which
    sort last), its column, and the running counts of pages and of runs
    (the records at consecutive columns of one page) up to it.
    """
    count = bases.shape[0]
    first_rows = banks[0].shape[0]
    total_rows = sum(bank.shape[0] for bank in banks)
    bases = bases.astype(jnp.int32)
    columns = columns.astype(jnp.int32)
    valid = (bases >= 0) & (bases + page_rows <= first_rows)
    if len(banks) == 2:
        valid |= (bases >= first_rows) & (bases + page_rows <= total_rows)
    bases, columns, order = jax.lax.sort(
        (
            jnp.where(valid, bases, total_rows),
            columns,
            jnp.arange(count, dtype=jnp.int32),
        ),
        num_keys=2,
    )
    order = order if carry is None else carry[order]
    valid = bases < total_rows
    page_first = valid & (bases != jnp.pad(bases[:-1], (1, 0), constant_values=-1))
    run_first = page_first | (
        valid & (columns != jnp.pad(columns[:-1], (1, 0), constant_values=-2) + 1)
    )
    pages = jnp.cumsum(page_first, dtype=jnp.int32)
    runs = jnp.cumsum(run_first, dtype=jnp.int32)
    return order, bases, columns, pages, runs


def write_fp8_records(
    banks: tuple[jax.Array, ...],
    records: jax.Array,
    keys: jax.Array,
    layout: PackedFP8Layout,
) -> tuple[jax.Array, ...]:
    """Quantize and write new keys, using fused preparation for verified decode."""
    if not supports_sorted_fp8(banks, records, keys, layout.page_size):
        return _write_fp8_records_native(banks, records, keys, layout)
    layout.validate(tuple(bank.shape[0] for bank in banks))
    bases, columns, valid = _record_addresses(records, layout)
    bases = jnp.where(valid, bases, -1)
    count = records.size
    first_rows = banks[0].shape[0]
    total_rows = sum(bank.shape[0] for bank in banks)
    valid = (bases >= 0) & (bases + layout.page_rows <= first_rows)
    valid |= (bases >= first_rows) & (bases + layout.page_rows <= total_rows)
    bases = jnp.where(valid, bases, total_rows)
    order = jnp.arange(count, dtype=jnp.int32)
    if count <= rank_sort.RANK_SORT_MAX:
        hit = rank_sort.rank_hits(rank_sort.stable_rank(bases))
        bases, order = (rank_sort.take_ranked(hit, x) for x in (bases, order))
    else:
        bases, order = jax.lax.sort_key_val(bases, order)
    _, scales, _ = quantize_index_rows(keys)
    columns, values = prepare_sorted_fp8(keys, columns, order, scales)
    batch = min(count, PACKED_FP8_WRITE_BATCH)
    bases = jnp.pad(bases, (0, -count % batch + 1), constant_values=total_rows)
    return _write_sorted_packed_pages(
        banks,
        bases,
        columns,
        values,
        count=count,
        fields=PAGE_ROWS,
        page_size=layout.page_size,
        interpret=False,
    )


def _write_fp8_records_native(
    banks: tuple[jax.Array, ...],
    records: jax.Array,
    keys: jax.Array,
    layout: PackedFP8Layout,
) -> tuple[jax.Array, ...]:
    """Quantize only new keys and update their columns; valid slots are unique."""
    layout.validate(tuple(bank.shape[0] for bank in banks))
    if keys.shape != (records.size, PAGE_RECORDS) or records.ndim != 1:
        raise ValueError("Expected one logical record slot per D128 key")
    quantized, scales, _ = quantize_index_rows(keys)
    bits = jax.lax.bitcast_convert_type(quantized, jnp.uint8).astype(jnp.uint32)
    bits = bits.reshape(-1, 32, 4)
    words = bits[:, :, 0] | (bits[:, :, 1] << 8)
    words |= (bits[:, :, 2] << 16) | (bits[:, :, 3] << 24)
    values = jnp.concatenate(
        (
            words.astype(jnp.int32),
            jax.lax.bitcast_convert_type(scales, jnp.int32)[:, None],
        ),
        axis=1,
    )
    base, columns, valid = _record_addresses(records, layout)
    if jax.default_backend() == "tpu":
        return write_packed_pages(
            banks,
            jnp.where(valid, base, -1),
            columns,
            values,
            page_size=layout.page_size,
        )
    updated = []
    offset = 0
    for bank in banks:
        words = (
            base[:, None] * PAGE_RECORDS
            + jnp.arange(PAGE_ROWS)[None, :] * layout.page_size
            + columns[:, None]
        )
        local = words // PAGE_RECORDS - offset
        active = valid[:, None] & (local >= 0) & (local < bank.shape[0])
        local = jnp.where(active, local, bank.shape[0])
        updated.append(bank.at[local, words % PAGE_RECORDS].set(values, mode="drop"))
        offset += bank.shape[0]
    return tuple(updated)


def read_fp8_records(
    banks: tuple[jax.Array, ...], records: jax.Array, layout: PackedFP8Layout
) -> jax.Array:
    """Decode selected records to BF16 for eager consumers; invalid slots are zero."""
    layout.validate(tuple(bank.shape[0] for bank in banks))
    shape = records.shape
    base, columns, valid = _record_addresses(records.reshape(-1), layout)
    addresses = (
        base[:, None] * PAGE_RECORDS
        + jnp.arange(PAGE_ROWS)[None, :] * layout.page_size
        + columns[:, None]
    )
    words = jnp.zeros(addresses.shape, jnp.int32)
    offset = 0
    for bank in banks:
        local = addresses // PAGE_RECORDS - offset
        active = valid[:, None] & (local >= 0) & (local < bank.shape[0])
        gathered = bank[jnp.clip(local, 0, bank.shape[0] - 1), addresses % PAGE_RECORDS]
        words = jnp.where(active, gathered, words)
        offset += bank.shape[0]
    bits = (words[:, :32, None].astype(jnp.uint32) >> (jnp.arange(4) * 8)) & 255
    values = jax.lax.bitcast_convert_type(
        bits.astype(jnp.uint8).reshape(-1, PAGE_RECORDS), jnp.float8_e4m3fn
    )
    scales = jax.lax.bitcast_convert_type(words[:, 32], jnp.float32)
    result = (values.astype(jnp.float32) * scales[:, None]).astype(jnp.bfloat16)
    return jnp.where(valid[:, None], result, 0).reshape(*shape, PAGE_RECORDS)


def write_packed_pages(
    banks: tuple[jax.Array, ...],
    bases: jax.Array,
    columns: jax.Array,
    values: jax.Array,
    *,
    page_size: int | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, ...]:
    """Update unique token slots in one or two banks using global row bases."""
    count, fields = values.shape
    if not count:
        return banks
    page_tokens = banks[0].shape[1]
    page_size = page_tokens if page_size is None else page_size
    page_rows = pl.cdiv(fields * page_size, page_tokens)
    padded_fields = page_rows * page_tokens // page_size
    if count >= _PLANNED_WRITE_RECORDS:
        values, *plan = _plan_page_runs(banks, bases, columns, page_rows, carry=values)
        values = jnp.pad(
            values.T, ((0, padded_fields - fields), (0, -count % page_tokens))
        )
        return _write_page_runs(
            banks,
            *plan,
            values,
            count=count,
            fields=fields,
            page_size=page_size,
            interpret=interpret,
        )
    first_rows = banks[0].shape[0]
    total_rows = sum(bank.shape[0] for bank in banks)
    batch = min(count, PACKED_FP8_WRITE_BATCH)
    valid = (bases >= 0) & (bases + page_rows <= first_rows)
    if len(banks) == 2:
        valid |= (bases >= first_rows) & (bases + page_rows <= total_rows)
    keys = jnp.where(valid, bases, total_rows)
    if count <= rank_sort.RANK_SORT_MAX:
        hit = rank_sort.rank_hits(rank_sort.stable_rank(keys))
        bases, columns, values = (
            rank_sort.take_ranked(hit, x) for x in (keys, columns, values)
        )
    else:
        # Columns ride the sort: a separate s32[count] gather costs more than
        # the extra sort operand (1024 tokens: 18.3 -> 10.6 us on tpu7x).
        bases, columns, order = jax.lax.sort(
            (keys, columns, jnp.arange(count, dtype=jnp.int32)), num_keys=1
        )
        values = values[order]
    # The final sentinel terminates the last page's merge without an end scan.
    bases = jnp.pad(bases, (0, -count % batch + 1), constant_values=total_rows)
    columns = jnp.pad(columns, (0, -count % batch))
    values = jnp.pad(values.T, ((0, padded_fields - fields), (0, -count % page_tokens)))

    return _write_sorted_packed_pages(
        banks,
        bases,
        columns,
        values,
        count=count,
        fields=fields,
        page_size=page_size,
        interpret=interpret,
    )


def _write_sorted_packed_pages(
    banks,
    bases,
    columns,
    values,
    *,
    count: int,
    fields: int,
    page_size: int,
    interpret: bool,
):
    page_tokens = banks[0].shape[1]
    page_rows = pl.cdiv(fields * page_size, page_tokens)
    padded_fields = page_rows * page_tokens // page_size
    first_rows = banks[0].shape[0]
    total_rows = sum(bank.shape[0] for bank in banks)
    batch = min(count, PACKED_FP8_WRITE_BATCH)

    # A run of consecutive columns spans one page of values lanes; its first
    # record need not be lane-aligned, hence one more source chunk.
    out_chunks = max(1, page_size // page_tokens)
    value_chunks = values.shape[1] // page_tokens

    def kernel(base_ref, column_ref, value_ref, *refs):
        outputs = refs[len(banks) : 2 * len(banks)]
        pages, firsts, sem = refs[2 * len(banks) :]
        offset = pl.program_id(0) * batch

        def first(record):
            base = base_ref[record]
            return (base < total_rows) & (
                (record == 0) | (base != base_ref[jnp.maximum(record - 1, 0)])
            )

        # Index the pages whose first record falls in this batch. Sorting puts
        # invalid records last; decode writes only compressed token
        # boundaries, so most input rows need no page work.
        def find(carry):
            slot, found = carry
            record = offset + slot
            is_first = first(record)

            @pl.when(is_first)
            def _():
                firsts[found] = record

            return slot + 1, found + is_first.astype(jnp.int32)

        _, page_count = jax.lax.while_loop(
            lambda carry: (
                (carry[0] < batch) & (base_ref[offset + carry[0]] < total_rows)
            ),
            find,
            (jnp.int32(0), jnp.int32(0)),
        )

        def copies(*, write, wait):
            @pl.loop(0, page_count)
            def _(page):
                base = base_ref[firsts[page]]

                def move(bank, offset):
                    hbm = outputs[bank].at[pl.ds(base - offset, page_rows), :]
                    vmem = pages.at[page]
                    src, dst = (vmem, hbm) if write else (hbm, vmem)
                    copy = pltpu.make_async_copy(src, dst, sem)
                    if wait:
                        copy.wait()
                    else:
                        copy.start()

                if len(banks) == 1:
                    move(0, 0)
                else:
                    jax.lax.cond(
                        base < first_rows,
                        lambda: move(0, 0),
                        lambda: move(1, first_rows),
                    )

        copies(write=False, wait=False)
        copies(write=False, wait=True)

        positions = jnp.arange(page_rows * page_tokens).reshape(page_rows, page_tokens)
        in_fields = positions < fields * page_size

        def to_page(word):
            """[padded_fields, max(page_size, page_tokens)] words -> page rows."""
            if page_size < page_tokens:
                word = word[:, :page_size]
            return word.reshape(page_rows, page_tokens)

        def merge_record(page, record):
            word = jnp.take_along_axis(
                value_ref[:, pl.ds(record // page_tokens * page_tokens, page_tokens)],
                jnp.full((padded_fields, page_tokens), record % page_tokens),
                axis=1,
                mode="fill",
            )
            if page_size > page_tokens:
                word = jnp.tile(word, (1, page_size // page_tokens))
            pages[page] = jnp.where(
                (positions % page_size == column_ref[record]) & in_fields,
                to_page(word),
                pages[page],
            )

        def merge_run(page, start, size, column):
            """Records [start, start + size) fill columns [column, column + size)."""
            lane = jax.lax.broadcasted_iota(jnp.int32, (padded_fields, page_tokens), 1)
            chunk = start // page_tokens
            words = []
            for out in range(out_chunks):
                source = start + out * page_tokens + lane - column
                source = jnp.clip(source, start, start + size - 1)
                word = jnp.zeros((padded_fields, page_tokens), jnp.int32)
                for step in range(out_chunks + 1):
                    lanes = jnp.minimum(chunk + step, value_chunks - 1) * page_tokens
                    part = jnp.take_along_axis(
                        value_ref[:, pl.ds(lanes, page_tokens)],
                        source % page_tokens,
                        axis=1,
                        mode="fill",
                    )
                    word = jnp.where(source // page_tokens == chunk + step, part, word)
                words.append(word)
            page_column = positions % page_size
            pages[page] = jnp.where(
                (page_column >= column) & (page_column < column + size) & in_fields,
                to_page(jnp.concatenate(words, axis=1)),
                pages[page],
            )

        @pl.loop(0, page_count)
        def _(page):
            start = firsts[page]
            base, column = base_ref[start], column_ref[start]

            def scan(carry):
                record, contiguous = carry
                step = (column_ref[record] - column == record - start).astype(jnp.int32)
                return record + 1, contiguous * step

            # The final sentinel base terminates the last page's scan.
            end, contiguous = jax.lax.while_loop(
                lambda carry: base_ref[carry[0]] == base,
                scan,
                (start, jnp.int32(1)),
            )

            @pl.when(contiguous == 1)
            def _():
                merge_run(page, start, end - start, column)

            @pl.when(contiguous == 0)
            def _():
                @pl.loop(start, end)
                def _(record):
                    merge_record(page, record)

        copies(write=True, wait=False)
        copies(write=True, wait=True)

    return pl.pallas_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct(bank.shape, bank.dtype) for bank in banks),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(pl.cdiv(count, batch),),
            in_specs=(
                pl.BlockSpec(memory_space=pltpu.VMEM),
                *(pl.BlockSpec(memory_space=pltpu.HBM) for _ in banks),
            ),
            out_specs=tuple(pl.BlockSpec(memory_space=pltpu.HBM) for _ in banks),
            scratch_shapes=(
                pltpu.VMEM((batch, page_rows, page_tokens), jnp.int32),
                pltpu.SMEM((batch,), jnp.int32),
                pltpu.SemaphoreType.DMA,
            ),
        ),
        input_output_aliases={3 + i: i for i in range(len(banks))},
        interpret=pltpu.InterpretParams() if interpret else False,
        name="write_packed_fp8_pages",
    )(bases, columns, values, *banks)


def _write_page_runs(
    banks,
    bases,
    columns,
    pages,
    runs,
    values,
    *,
    count: int,
    fields: int,
    page_size: int,
    interpret: bool,
):
    """Merge sorted records into their pages: each touched page is staged once
    and each run of consecutive columns lands with one lane rotation.

    `bases`, `columns`, `pages` and `runs` are `_plan_page_runs`' per-record
    tables; the k-th page or run starts at the first record whose running
    count reaches k, found by binary search.
    """
    page_tokens = banks[0].shape[1]
    page_rows = pl.cdiv(fields * page_size, page_tokens)
    padded_fields = page_rows * page_tokens // page_size
    first_rows = banks[0].shape[0]
    total_rows = sum(bank.shape[0] for bank in banks)
    batch = min(count, PACKED_FP8_WRITE_BATCH)
    value_lanes = values.shape[1]
    parts = page_size // page_tokens
    search_steps = count.bit_length()

    def kernel(base_ref, column_ref, page_ref, run_ref, value_ref, *refs):
        outputs = refs[len(banks) : 2 * len(banks)]
        staged, firsts, sem = refs[2 * len(banks) :]
        pid = pl.program_id(0)
        lanes = jnp.arange(page_tokens)

        def lower_bound(ref, value):
            """The first record whose ref entry is at least value, else count."""

            def step(_, bounds):
                low, high = bounds
                middle = (low + high) // 2
                below = ref[jnp.minimum(middle, count - 1)] < value
                open_ = low < high
                return (
                    jnp.where(open_ & below, middle + 1, low),
                    jnp.where(open_ & ~below, middle, high),
                )

            low, _ = jax.lax.fori_loop(
                0, search_steps, step, (jnp.int32(0), jnp.int32(count))
            )
            return low

        touched, total_runs = page_ref[count - 1], run_ref[count - 1]
        # Invalid records sort last, with base total_rows.
        used = lower_bound(base_ref, total_rows)
        page_count = jnp.clip(touched - pid * batch, 0, batch)

        def each_page(action):
            @pl.loop(0, page_count)
            def _(slot):
                action(slot, pid * batch + slot)

        def find(slot, page):
            firsts[slot] = lower_bound(page_ref, page + 1)

        def copies(*, write, wait):
            def body(slot, page):
                base = base_ref[firsts[slot]]

                def move(bank, offset):
                    hbm = outputs[bank].at[pl.ds(base - offset, page_rows), :]
                    vmem = staged.at[slot]
                    src, dst = (vmem, hbm) if write else (hbm, vmem)
                    copy = pltpu.make_async_copy(src, dst, sem)
                    if wait:
                        copy.wait()
                    else:
                        copy.start()

                if len(banks) == 1:
                    move(0, 0)
                else:
                    jax.lax.cond(
                        base < first_rows,
                        lambda: move(0, 0),
                        lambda: move(1, first_rows),
                    )

            each_page(body)

        def load_block(offset):
            in_bounds = (offset >= 0) & (offset < value_lanes)
            safe = jnp.where(in_bounds, offset, 0)
            data = value_ref[:, pl.ds(pl.multiple_of(safe, page_tokens), page_tokens)]
            return jnp.where(in_bounds, data, 0)

        def window(slot, start, run_len):
            column = column_ref[start]
            # Offset by page_size so source >= 0 before computing modulo/floor.
            source = start - column + page_size
            skew = source % page_tokens
            origin = source - skew - page_size
            shift = (page_tokens - skew) % page_tokens

            def lane_block(index):
                base = origin + index * page_tokens
                merged = jnp.where(
                    lanes[None, :] >= skew,
                    load_block(base),
                    load_block(base + page_tokens),
                )
                return pltpu.roll(merged, shift, 1)

            def update_part(index):
                low = index * page_tokens

                @pl.when((column < low + page_tokens) & (column + run_len > low))
                def _():
                    row_slice = pl.ds(index, fields, None if parts == 1 else parts)
                    offset = low + lanes - column
                    staged[slot, row_slice, :] = jnp.where(
                        (offset[None, :] >= 0) & (offset[None, :] < run_len),
                        lane_block(index),
                        staged[slot, row_slice, :],
                    )

            for index in range(parts):
                update_part(index)

        def merge(slot, page):
            start = firsts[slot]
            # The page's records end where the next page starts.
            end = jnp.where(page + 1 < touched, lower_bound(page_ref, page + 2), used)
            if page_size >= page_tokens:

                def run(start):
                    following = run_ref[start] + 1
                    stop = jnp.where(
                        following <= total_runs, lower_bound(run_ref, following), used
                    )
                    stop = jnp.minimum(stop, end)
                    window(slot, start, stop - start)
                    return stop

                jax.lax.while_loop(lambda start: start < end, run, start)
            else:
                positions = jnp.arange(page_rows * page_tokens).reshape(
                    page_rows, page_tokens
                )

                def update(record, carry):
                    word = jnp.take_along_axis(
                        value_ref[
                            :, pl.ds(record // page_tokens * page_tokens, page_tokens)
                        ],
                        jnp.full((padded_fields, page_tokens), record % page_tokens),
                        axis=1,
                        mode="fill",
                    )
                    word = word[:, :page_size].reshape(page_rows, page_tokens)
                    staged[slot] = jnp.where(
                        (positions % page_size == column_ref[record])
                        & (positions < fields * page_size),
                        word,
                        staged[slot],
                    )
                    return carry

                jax.lax.fori_loop(start, end, update, 0)

        each_page(find)
        copies(write=False, wait=False)
        copies(write=False, wait=True)
        each_page(merge)
        copies(write=True, wait=False)
        copies(write=True, wait=True)

    return pl.pallas_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct(bank.shape, bank.dtype) for bank in banks),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            grid=(pl.cdiv(count, batch),),
            in_specs=(
                pl.BlockSpec(memory_space=pltpu.VMEM),
                *(pl.BlockSpec(memory_space=pltpu.HBM) for _ in banks),
            ),
            out_specs=tuple(pl.BlockSpec(memory_space=pltpu.HBM) for _ in banks),
            scratch_shapes=(
                pltpu.VMEM((batch, page_rows, page_tokens), jnp.int32),
                pltpu.SMEM((batch,), jnp.int32),
                pltpu.SemaphoreType.DMA,
            ),
        ),
        input_output_aliases={5 + i: i for i in range(len(banks))},
        interpret=pltpu.InterpretParams() if interpret else False,
        name="write_packed_fp8_pages",
    )(bases, columns, pages, runs, values, *banks)
