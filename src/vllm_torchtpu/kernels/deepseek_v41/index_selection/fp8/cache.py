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

from vllm_torchtpu import envs

from .prepare import prepare_sorted_fp8, supports_sorted_fp8

PAGE_RECORDS = 128
PAGE_ROWS = 33

# Stage up to 128 touched pages, stopping at the sorted invalid-record tail.
PACKED_FP8_WRITE_BATCH = 128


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
    bases, order = jax.lax.sort_key_val(
        jnp.where(valid, bases, total_rows), jnp.arange(count, dtype=jnp.int32)
    )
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
    first_rows = banks[0].shape[0]
    total_rows = sum(bank.shape[0] for bank in banks)
    batch = min(count, PACKED_FP8_WRITE_BATCH)
    valid = (bases >= 0) & (bases + page_rows <= first_rows)
    if len(banks) == 2:
        valid |= (bases >= first_rows) & (bases + page_rows <= total_rows)
    bases, order = jax.lax.sort_key_val(
        jnp.where(valid, bases, total_rows), jnp.arange(count, dtype=jnp.int32)
    )
    columns, values = columns[order], values[order]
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

    # Whole-window merge for pages that hold whole multiples of a page row
    # (TPU_DEEPSEEK_V41_PACKED_WRITE_WINDOWS); other layouts and records
    # whose columns are not consecutive take the per-record merge.
    window_merge = (
        envs.TPU_DEEPSEEK_V41_PACKED_WRITE_WINDOWS and page_size % page_tokens == 0
    )

    def kernel(base_ref, column_ref, *refs):
        if window_merge:
            # Page-compacted: slot s of grid step g stages page g * batch + s,
            # whose first record is starts_ref[g * batch + s]; the loops visit
            # only the pages, not every record.
            starts_ref, page_count_ref, value_ref, *refs = refs
        else:
            value_ref, *refs = refs
        outputs = refs[len(banks) : 2 * len(banks)]
        pages, sem = refs[2 * len(banks) :]

        def first_record(slot):
            if window_merge:
                return starts_ref[pl.program_id(0) * batch + slot]
            return pl.program_id(0) * batch + slot

        def first(record):
            if window_merge:
                return jnp.bool_(True)
            base = base_ref[record]
            return (base < total_rows) & (
                (record == 0) | (base != base_ref[jnp.maximum(record - 1, 0)])
            )

        def each_valid(action):
            def body(slot):
                action(slot, 0)
                return slot + 1

            if window_merge:
                pages_left = page_count_ref[0] - pl.program_id(0) * batch
                jax.lax.while_loop(
                    lambda slot: (slot < batch) & (slot < pages_left),
                    body,
                    jnp.int32(0),
                )
                return
            # Sorting puts invalid records last; decode writes only compressed
            # token boundaries, so most input rows need no page work.
            jax.lax.while_loop(
                lambda slot: (slot < batch)
                & (base_ref[pl.program_id(0) * batch + slot] < total_rows),
                body,
                jnp.int32(0),
            )

        def copies(*, write, wait):
            def body(slot, carry):
                record = first_record(slot)
                base = base_ref[record]

                @pl.when(first(record))
                def _():
                    def move(bank, offset):
                        hbm = outputs[bank].at[pl.ds(base - offset, page_rows), :]
                        vmem = pages.at[slot]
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

                return carry

            each_valid(body)

        copies(write=False, wait=False)
        copies(write=False, wait=True)

        def merge(slot, carry):
            start = first_record(slot)

            @pl.when(first(start))
            def _():
                def update(record):
                    word = jnp.take_along_axis(
                        value_ref[
                            :, pl.ds(record // page_tokens * page_tokens, page_tokens)
                        ],
                        jnp.full((padded_fields, page_tokens), record % page_tokens),
                        axis=1,
                        mode="fill",
                    )
                    if page_size < page_tokens:
                        word = word[:, :page_size].reshape(page_rows, page_tokens)
                    elif page_size > page_tokens:
                        word = jnp.tile(word, (1, page_size // page_tokens)).reshape(
                            page_rows, page_tokens
                        )
                    positions = jnp.arange(page_rows * page_tokens).reshape(
                        page_rows, page_tokens
                    )
                    pages[slot] = jnp.where(
                        (positions % page_size == column_ref[record])
                        & (positions < fields * page_size),
                        word,
                        pages[slot],
                    )
                    return record + 1

                if not window_merge:
                    jax.lax.while_loop(
                        lambda record: base_ref[record] == base_ref[start],
                        update,
                        start,
                    )
                    return
                end = jax.lax.while_loop(
                    lambda record: base_ref[record] == base_ref[start],
                    lambda record: record + 1,
                    start,
                )
                # Prefill writes a page's records in ascending, consecutive
                # columns. Then each 128-record window of values moves to the
                # page by one lane rotation instead of one update per record.
                consecutive = jax.lax.fori_loop(
                    start + 1,
                    end,
                    lambda r, ok: ok & (column_ref[r] == column_ref[r - 1] + 1),
                    jnp.bool_(True),
                )

                @pl.when(consecutive)
                def _():
                    merge_windows(slot, start, end)

                @pl.when(jnp.logical_not(consecutive))
                def _():
                    jax.lax.fori_loop(start, end, lambda r, c: (update(r), c)[1], 0)

            return carry

        def merge_windows(slot, start, end):
            """Write records [start, end) with consecutive columns, window by window.

            Record r goes to column c0 + (r - start) of the page, c0 being the
            first record's column; field f of column c sits in page row
            f * halves + c // page_tokens at lane c % page_tokens, with halves =
            page_size // page_tokens. Example with page_size 256: records
            300..515 starting at column 40 fill columns 40..255 of this page.
            Value window [256, 384) holds records 256..383 and is rotated by
            (40 - 300) mod 128 = 124 lanes, so record 300 (window lane 44)
            lands on lane 40 of the first row half and record 388 (window lane
            4) on lane 0 of the second row half (column 128).
            """
            halves = page_size // page_tokens
            c0 = column_ref[start]
            shift = jax.lax.rem(
                jax.lax.rem(c0 - start, page_tokens) + page_tokens, page_tokens
            )
            lane = jax.lax.broadcasted_iota(
                jnp.int32, (padded_fields, page_tokens), 1
            )

            def window(w, carry):
                first_record = pl.multiple_of(w * page_tokens, page_tokens)
                rotated = pltpu.roll(
                    value_ref[:, pl.ds(first_record, page_tokens)], shift, axis=1
                )
                low = jnp.maximum(start, first_record)
                high = jnp.minimum(end, first_record + page_tokens)
                for h in range(halves):
                    rows = (slot, pl.ds(h, padded_fields, stride=halves), slice(None))
                    record = start + h * page_tokens + lane - c0
                    keep = (record >= low) & (record < high)
                    pages[rows] = jnp.where(keep, rotated, pages[rows])
                return carry

            jax.lax.fori_loop(
                start // page_tokens, (end - 1) // page_tokens + 1, window, 0
            )

        each_valid(merge)
        copies(write=True, wait=False)
        copies(write=True, wait=True)

    prefetch = (bases, columns)
    if window_merge:
        # First record of every page, in page order, and the page count.
        live = bases[:count] < total_rows
        new_page = live & jnp.concatenate(
            (jnp.ones((1,), bool), bases[1:count] != bases[: count - 1])
        )
        (starts,) = jnp.nonzero(new_page, size=count, fill_value=0)
        prefetch += (starts.astype(jnp.int32), new_page.sum(dtype=jnp.int32)[None])
    return pl.pallas_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct(bank.shape, bank.dtype) for bank in banks),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(prefetch),
            grid=(pl.cdiv(count, batch),),
            in_specs=(
                pl.BlockSpec(memory_space=pltpu.VMEM),
                *(pl.BlockSpec(memory_space=pltpu.HBM) for _ in banks),
            ),
            out_specs=tuple(pl.BlockSpec(memory_space=pltpu.HBM) for _ in banks),
            scratch_shapes=(
                pltpu.VMEM((batch, page_rows, page_tokens), jnp.int32),
                pltpu.SemaphoreType.DMA,
            ),
        ),
        input_output_aliases={len(prefetch) + 1 + i: i for i in range(len(banks))},
        interpret=pltpu.InterpretParams() if interpret else False,
        name="write_packed_fp8_pages",
    )(*prefetch, values, *banks)
