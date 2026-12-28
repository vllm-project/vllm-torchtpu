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

from vllm_torchtpu.kernels.fp8_wire import FP8_E4M3_MAX, dequantize_to_bf16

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
    exponent = jnp.ceil(jnp.log2(amax / FP8_E4M3_MAX)).astype(jnp.int32)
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
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Sort writes by (base, column) and compact unique pages and runs."""
    count = bases.shape[0]
    first_rows = banks[0].shape[0]
    total_rows = sum(bank.shape[0] for bank in banks)
    batch = min(count, PACKED_FP8_WRITE_BATCH)
    out_len = pl.cdiv(count, batch) * batch + 1
    bases = bases.astype(jnp.int32)
    valid = (bases >= 0) & (bases + page_rows <= first_rows)
    if len(banks) == 2:
        valid |= (bases >= first_rows) & (bases + page_rows <= total_rows)
    bases, columns, order = jax.lax.sort(
        (
            jnp.where(valid, bases, total_rows),
            columns.astype(jnp.int32),
            jnp.arange(count, dtype=jnp.int32),
        ),
        num_keys=2,
    )
    valid = bases < total_rows
    page_first = valid & (bases != jnp.pad(bases[:-1], (1, 0), constant_values=-1))
    run_first = page_first | (
        valid & (columns != jnp.pad(columns[:-1], (1, 0), constant_values=-2) + 1)
    )
    run_ends = jnp.cumsum(run_first, dtype=jnp.int32)
    page_ends = jnp.cumsum(page_first, dtype=jnp.int32)
    used = valid.sum(dtype=jnp.int32)

    def compact(first, ends, values, end):
        dst = jnp.where(first, ends - 1, out_len)
        return (
            jnp.full((out_len,), end, dtype=jnp.int32).at[dst].set(values, mode="drop")
        )

    return (
        order,
        compact(page_first, page_ends, bases, total_rows),
        compact(page_first, page_ends, run_ends - 1, run_ends[-1]),
        compact(run_first, run_ends, jnp.arange(count, dtype=jnp.int32), used),
        columns,
    )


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
    order, base_ids, page_runs, run_starts, sorted_columns = _plan_page_runs(
        banks, jnp.where(valid, bases, -1), columns, layout.page_rows
    )
    _, scales, _ = quantize_index_rows(keys)
    _, values = prepare_sorted_fp8(keys, columns, order, scales)
    return _write_sorted_packed_pages(
        banks,
        base_ids,
        page_runs,
        run_starts,
        sorted_columns,
        values,
        count=records.size,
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
    field_offsets = jnp.arange(PAGE_ROWS)[None, :] * layout.page_size + columns[:, None]
    rows = base[:, None] + field_offsets // PAGE_RECORDS
    lanes = field_offsets % PAGE_RECORDS
    updated = []
    offset = 0
    for bank in banks:
        local = rows - offset
        active = valid[:, None] & (local >= 0) & (local < bank.shape[0])
        local = jnp.where(active, local, bank.shape[0])
        updated.append(bank.at[local, lanes].set(values, mode="drop"))
        offset += bank.shape[0]
    return tuple(updated)


def read_fp8_records(
    banks: tuple[jax.Array, ...], records: jax.Array, layout: PackedFP8Layout
) -> jax.Array:
    """Decode selected records to BF16 for eager consumers; invalid slots are zero."""
    layout.validate(tuple(bank.shape[0] for bank in banks))
    shape = records.shape
    base, columns, valid = _record_addresses(records.reshape(-1), layout)
    field_offsets = jnp.arange(PAGE_ROWS)[None, :] * layout.page_size + columns[:, None]
    rows = base[:, None] + field_offsets // PAGE_RECORDS
    lanes = field_offsets % PAGE_RECORDS
    words = jnp.zeros(rows.shape, jnp.int32)
    offset = 0
    for bank in banks:
        local = rows - offset
        active = valid[:, None] & (local >= 0) & (local < bank.shape[0])
        gathered = bank[jnp.clip(local, 0, bank.shape[0] - 1), lanes]
        words = jnp.where(active, gathered, words)
        offset += bank.shape[0]
    bits = (words[:, :32, None].astype(jnp.uint32) >> (jnp.arange(4) * 8)) & 255
    values = jax.lax.bitcast_convert_type(
        bits.astype(jnp.uint8).reshape(-1, PAGE_RECORDS), jnp.float8_e4m3fn
    )
    scales = jax.lax.bitcast_convert_type(words[:, 32], jnp.float32)
    result = dequantize_to_bf16(values, scales[:, None])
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
    order, base_ids, page_runs, run_starts, columns = _plan_page_runs(
        banks, bases, columns, page_rows
    )
    values = jnp.pad(
        values[order].T, ((0, padded_fields - fields), (0, -count % page_tokens))
    )

    return _write_sorted_packed_pages(
        banks,
        base_ids,
        page_runs,
        run_starts,
        columns,
        values,
        count=count,
        fields=fields,
        page_size=page_size,
        interpret=interpret,
    )


def _write_sorted_packed_pages(
    banks,
    base_ids,
    page_runs,
    run_starts,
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
    value_lanes = values.shape[1]
    parts = page_size // page_tokens
    stride = None if parts == 1 else parts

    def kernel(base_id_ref, page_run_ref, run_ref, column_ref, value_ref, *refs):
        outputs = refs[len(banks) : 2 * len(banks)]
        staged, sem = refs[2 * len(banks) :]
        pid = pl.program_id(0)
        lanes = jnp.arange(page_tokens)

        def each_page(action):
            def body(slot):
                action(slot, pid * batch + slot)
                return slot + 1

            # Sorting puts invalid records last; decode writes only compressed
            # token boundaries, so most input rows need no page work.
            jax.lax.while_loop(
                lambda slot: (slot < batch)
                & (base_id_ref[pid * batch + slot] < total_rows),
                body,
                jnp.int32(0),
            )

        def copies(*, write, wait):
            def body(slot, page):
                base = base_id_ref[page]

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
                    row_slice = pl.ds(index, fields, stride)
                    offset = low + lanes - column
                    staged[slot, row_slice, :] = jnp.where(
                        (offset[None, :] >= 0) & (offset[None, :] < run_len),
                        lane_block(index),
                        staged[slot, row_slice, :],
                    )

            for index in range(parts):
                update_part(index)

        def merge(slot, page):
            if page_size >= page_tokens:

                def run(index, carry):
                    start = run_ref[index]
                    window(slot, start, run_ref[index + 1] - start)
                    return carry

                jax.lax.fori_loop(page_run_ref[page], page_run_ref[page + 1], run, 0)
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

                jax.lax.fori_loop(
                    run_ref[page_run_ref[page]],
                    run_ref[page_run_ref[page + 1]],
                    update,
                    0,
                )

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
                pltpu.SemaphoreType.DMA,
            ),
        ),
        input_output_aliases={5 + i: i for i in range(len(banks))},
        interpret=pltpu.InterpretParams() if interpret else False,
        name="write_packed_fp8_pages",
    )(base_ids, page_runs, run_starts, columns, values, *banks)
