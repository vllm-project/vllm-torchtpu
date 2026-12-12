# Copyright 2026 Google LLC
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
# Copied from src/vllm_torchtpu/kernels/experimental/deepseek_v41/decode_preparation.py at commit cecb9f1467d0ba94b54c566c01823966e5f3d9ab
# (open PR #4467 dropped these regions at 6e9829949c); graduation decides their shared home.
"""Packed compressor metadata: decode flags, state-ring tables and ratio-2
main/index addresses for one whole compressor tile, specialized for a bound
cache layout. Callers ask `decode_fusion.admit` before taking these paths
and keep their native fallback."""

import dataclasses

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.deepseek_v41.experimental.kernels import (
    decode_preparation as prep,
)

from . import decode_fusion

# Token counts whose fused lowering and native parity were measured on v7.
COMPRESSOR_STATE_TOKENS = frozenset({96, 192, 240, 256, 288})
COMPRESSOR_ADDRESS_TOKENS = frozenset({288})


@dataclasses.dataclass(frozen=True)
class CompressorLayout:
    """Cache geometry the compressor address kernel is specialized for."""

    state_capacity: int = 16  # rows per compressor state ring page
    state_stride: int = 16
    state_offset: int = 0
    window: int = 128  # SWA bounded-replay window
    main_capacity: int = 128  # compressed records per main KV page
    main_stride: int = 128
    main_offset: int = 0
    index_capacity: int = 256  # records per FP8 index page

    @property
    def tag(self) -> str:
        return "_".join(str(v) for v in dataclasses.astuple(self))


DEFAULT_COMPRESSOR_LAYOUT = CompressorLayout()


def compressor_layout_problem(
    actual: CompressorLayout, expected: CompressorLayout = DEFAULT_COMPRESSOR_LAYOUT
) -> str | None:
    """Fields where the bound cache differs from the registered kernel."""
    diffs = [
        f"{f.name}={getattr(actual, f.name)} (kernel {getattr(expected, f.name)})"
        # Pass an instance: Dynamo cannot trace ``fields`` on the class.
        for f in dataclasses.fields(expected)
        if getattr(actual, f.name) != getattr(expected, f.name)
    ]
    return "cache layout " + ", ".join(diffs) if diffs else None


def _half_vmem() -> pltpu.CompilerParams:
    return pltpu.CompilerParams(
        vmem_limit_bytes=pltpu.get_tpu_info().vmem_capacity_bytes // 2
    )


def compressor_inputs_problem(
    table, starts, kv_starts, positions, minimum, *page_tables
) -> str | None:
    """Shape/dtype contract shared by both compressor metadata kernels.

    Request and token counts come from the arguments; nothing is fixed to one
    batch. Every input is INT32: the kernels never cast metadata.
    """
    requests = table.shape[0] if table.ndim == 2 else -1
    expected = (
        (table, "table", (requests, max(table.shape[-1], 1))),
        (starts, "query_start_loc", (requests + 1,)),
        (kv_starts, "kv query_start_loc", (requests + 1,)),
        (positions, "positions", (positions.shape[0],) if positions.ndim else ()),
        (minimum, "window_starts", (requests,)),
        *((t, "page table", (requests, max(t.shape[-1], 1))) for t in page_tables),
    )
    for value, name, shape in expected:
        if value.shape != shape or not shape or value.dtype != jnp.int32:
            return (
                f"{name} is {value.dtype}{list(value.shape)}, needs int32{list(shape)}"
            )
    if requests < 1:
        return "no requests"
    return None


def _compressor_state_addresses(
    table, starts, kv_starts, positions, minimum, layout: CompressorLayout
):
    capacity, stride, offset = (
        layout.state_capacity,
        layout.state_stride,
        layout.state_offset,
    )
    tokens, requests = positions.size, table.shape[0]
    rows = jnp.arange(tokens, dtype=jnp.int32)
    r = jnp.arange(requests, dtype=jnp.int32)[:, None]

    def map_requests(boundaries):
        req = jnp.minimum(
            jnp.sum(rows[None, :] >= boundaries[1:, None], axis=0), requests - 1
        )
        return req[None, :] == r

    selected = map_requests(starts)

    def select(values):
        return jnp.sum(jnp.where(selected, values[:, None], 0), axis=0)

    first, end, blocks = select(starts[:-1]), select(starts[1:]), select(table[:, 0])
    has_prev = rows != first
    active = rows < starts[-1]
    slots = jnp.where(active, blocks * capacity + positions % capacity, -1)
    previous = jnp.where(active, blocks * capacity + (positions - 1) % capacity, -1)
    stored = (slots >= 0) & (rows >= end - capacity)
    replay_start = jnp.sum(
        jnp.where(map_requests(kv_starts), minimum[:, None], 0), axis=0
    )
    replay = (
        (replay_start > 0)
        & (positions >= replay_start)
        & (positions < replay_start + layout.window)
    )
    valid = (rows < kv_starts[-1]) & ((positions + 1) % 2 == 0) & ~replay

    def physical(slot):
        return offset + slot // capacity * stride + slot % capacity

    return (
        has_prev.astype(jnp.int32),
        valid.astype(jnp.int32),
        jnp.where(stored, physical(slots), -1),
        jnp.where(has_prev | (slots < 0), -1, physical(previous)),
    )


def _compact_ring(records, total_records):
    """Stable ``(token, record)`` pairs and ``[0, count)`` for one whole tile."""
    n = records.size
    r = records.reshape(1, n)
    valid = (r >= 0) & (r < total_records)
    rank = decode_fusion.prefix_sum(valid.astype(jnp.int32), axis=1) - 1
    match = valid & (rank == jnp.arange(n, dtype=jnp.int32)[:, None])
    token = jnp.sum(jnp.where(match, jnp.arange(n)[None, :], 0), axis=1)
    record = jnp.sum(jnp.where(match, r, 0), axis=1)
    count = jnp.sum(valid, dtype=jnp.int32)
    return jnp.stack((token, record), axis=1), jnp.stack((jnp.int32(0), count))


def _check_compressor_inputs(*args):
    problem = compressor_inputs_problem(*args)
    if problem is not None:
        raise ValueError(f"Packed compressor metadata: {problem}")


def compressor_state_packed(
    table: jax.Array,
    starts: jax.Array,
    kv_starts: jax.Array,
    positions: jax.Array,
    minimum: jax.Array,
    *,
    total_records: int,
    layout: CompressorLayout = DEFAULT_COMPRESSOR_LAYOUT,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Decode flags and stable ring tables for one whole compressor tile."""
    args = (table, starts, kv_starts, positions, minimum)
    _check_compressor_inputs(*args)

    def kernel(*refs):
        state, ss, ks, pos, mins = (r[...] for r in refs[:5])
        prev, valid, write, read = _compressor_state_addresses(
            state, ss, ks, pos, mins, layout
        )
        outputs = (
            prev,
            valid,
            *_compact_ring(write, total_records),
            *_compact_ring(read, total_records),
        )
        for ref, value in zip(refs[5:], outputs, strict=True):
            ref[...] = value

    n = positions.shape[0]
    outputs = pl.pallas_call(
        kernel,
        out_shape=tuple(
            jax.ShapeDtypeStruct(s, jnp.int32)
            for s in ((n,), (n,), (n, 2), (2,), (n, 2), (2,))
        ),
        name="dsv41_compressor_state_packed",
        interpret=interpret,
        compiler_params=None if interpret else _half_vmem(),
    )(*args)
    return (
        outputs[0][:, None],
        outputs[1][:, None],
        outputs[2].reshape(-1),
        outputs[3],
        outputs[4].reshape(-1),
        outputs[5],
    )


def compressor_addresses_packed(
    table: jax.Array,
    starts: jax.Array,
    kv_starts: jax.Array,
    positions: jax.Array,
    minimum: jax.Array,
    main: jax.Array,
    index: jax.Array,
    *,
    total_records: int,
    layout: CompressorLayout = DEFAULT_COMPRESSOR_LAYOUT,
    interpret: bool = False,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Decode state, stable ring tables and ratio-2 main/index addresses.

    Main records are physical rows (``main_offset + page * main_stride +
    slot``), matching ``PagedCacheRows.row_indices``; index slots stay
    logical, matching the native ``_cache_slots``.
    """
    args = (table, starts, kv_starts, positions, minimum, main, index)
    _check_compressor_inputs(*args)
    n, requests = positions.shape[0], table.shape[0]

    def kernel(*refs):
        state, ss, ks, pos, mins, mt, it = (r[...] for r in refs[:7])
        prev, valid, write, read = _compressor_state_addresses(
            state, ss, ks, pos, mins, layout
        )
        rows = jnp.arange(n, dtype=jnp.int32)
        request = jnp.minimum(
            jnp.sum(rows[None, :] >= ks[1:, None], axis=0), requests - 1
        )
        selected = request[None, :] == jnp.arange(requests)[:, None]

        def slots(page_table, capacity):
            # Returns (page, slot within page), -1 page past the last request.
            logical = pos // 2
            col = jnp.minimum(logical // capacity, page_table.shape[1] - 1)
            col = jnp.where(col < 0, col + page_table.shape[1], col)
            indices = jnp.broadcast_to((col % 128)[None, :], (requests, n))
            chunks = (page_table.shape[1] + 127) // 128
            padded = jnp.pad(
                page_table, ((0, 0), (0, chunks * 128 - page_table.shape[1]))
            )
            per_request = jnp.zeros((requests, n), jnp.int32)
            for chunk in range(chunks):
                tile = padded[:, chunk * 128 : (chunk + 1) * 128]
                gathered = prep.take_along(tile, indices, axis=1)
                per_request += jnp.where(col[None, :] // 128 == chunk, gathered, 0)
            blocks = jnp.sum(jnp.where(selected, per_request, 0), axis=0)
            return rows < ks[-1], blocks, logical % capacity

        live, block, slot = slots(mt, layout.main_capacity)
        main_rows = layout.main_offset + block * layout.main_stride + slot
        records = jnp.where(live & (block >= 0) & (valid != 0), main_rows, -1)
        live, block, slot = slots(it, layout.index_capacity)
        index_slots = jnp.where(live, block * layout.index_capacity + slot, -1)
        outputs = (
            prev,
            valid,
            *_compact_ring(write, total_records),
            *_compact_ring(read, total_records),
            records,
            index_slots,
        )
        for ref, value in zip(refs[7:], outputs, strict=True):
            ref[...] = value

    outputs = pl.pallas_call(
        kernel,
        out_shape=tuple(
            jax.ShapeDtypeStruct(s, jnp.int32)
            for s in ((n,), (n,), (n, 2), (2,), (n, 2), (2,), (n,), (n,))
        ),
        name=(
            "dsv41_compressor_addresses_packed"
            f"_c{layout.main_capacity}_i{layout.index_capacity}"
        ),
        interpret=interpret,
        compiler_params=None if interpret else _half_vmem(),
    )(*args)
    return tuple(
        x.reshape(s)
        for x, s in zip(
            outputs,
            ((n, 1), (n, 1), (2 * n,), (2,), (2 * n,), (2,), (n,), (n,)),
            strict=True,
        )
    )
