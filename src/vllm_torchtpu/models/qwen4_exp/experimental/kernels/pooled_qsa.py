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

# Provenance: copied from src/vllm_torchtpu/kernels/qwen4_exp/pooled_qsa.py at
# 5e8bbc8ff07b16beb8b08920ebe5a5a29a294d65.
#   Owned by models/qwen4_exp from this copy on.
"""QSA over one donated pool, with independent group-native block tables."""

import dataclasses
import functools
import math
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.qwen4_exp.experimental import envs

from . import (
    qsa_glueb as glueb,
)
from . import shape_tuned
from .decode_indexer import (
    decode_query_chunk_size,
)
from .fused_kv_write import (
    fused_layer_write,
    fused_write_supported,
    lean_main_kv_write,
    read_ring_and_tags_concurrent,
)
from .indexer_components import (
    qsa_indexing,
)
from .qsa import (
    _indexer_updates,
    _shift_clip,
    _token_metadata,
    produce,
    produce_main,
)
from .qsa_rpa import (
    pack_rows,
    qsa_attention,
    selected_tokens,
    virtual_page_metadata,
)
from .qsa_state import (
    read_ring_and_tags,
    write_ring_and_tags,
)
from .qsa_step_plan import _plan_site
from .request_types import (
    decode_prefix,
    short_request_prefix_count,
)
from .sparsecore_topk import (
    BITS_NEG_INF,
)
from .streamindex_topk import (
    cp_local_to_global,
    streamindex_topk,
)
from .streamindex_topk.topk_backend import (
    SparseCoreTopK,
)
from .tuned_block_sizes import (
    get_main_kv_dma_batch,
)

# Served-setup options, set by the model plan through `configure` (defaults:
# the reference env defaults).
_OPTIONS = {
    "VLLM_TPU_QSA_COMPRESSED_PAIR_SHIFT": envs.environment_variables[
        "VLLM_TPU_QSA_COMPRESSED_PAIR_SHIFT"
    ](),
    "VLLM_TPU_QSA_COMPRESSED_RUN_WRITE": envs.environment_variables[
        "VLLM_TPU_QSA_COMPRESSED_RUN_WRITE"
    ](),
    "VLLM_TPU_QSA_INDEXER_MIXED_ONLY": envs.environment_variables[
        "VLLM_TPU_QSA_INDEXER_MIXED_ONLY"
    ](),
    "VLLM_TPU_QSA_FUSED_DCP_BLOCKS": envs.environment_variables[
        "VLLM_TPU_QSA_FUSED_DCP_BLOCKS"
    ](),
    "VLLM_TPU_QSA_INDEXER_HOIST_META": envs.environment_variables[
        "VLLM_TPU_QSA_INDEXER_HOIST_META"
    ](),
    "VLLM_TPU_QSA_INDEXER_TILE_ALIGNED_SCORES": envs.environment_variables[
        "VLLM_TPU_QSA_INDEXER_TILE_ALIGNED_SCORES"
    ](),
    "VLLM_TPU_QSA_DECODE_POOL_PAGE_DMA": envs.environment_variables[
        "VLLM_TPU_QSA_DECODE_POOL_PAGE_DMA"
    ](),
    "VLLM_TPU_QSA_DECODE_POOL_PAGE_TABLE": envs.environment_variables[
        "VLLM_TPU_QSA_DECODE_POOL_PAGE_TABLE"
    ](),
    "VLLM_TPU_QSA_INDEXER_SC_BOUNDED_COPY": envs.environment_variables[
        "VLLM_TPU_QSA_INDEXER_SC_BOUNDED_COPY"
    ](),
    "VLLM_TPU_QSA_PREFILL_SC_BOUNDED_COPY": envs.environment_variables[
        "VLLM_TPU_QSA_PREFILL_SC_BOUNDED_COPY"
    ](),
    "VLLM_TPU_QSA_DECODE_SINGLE_KV_BLOCK": envs.environment_variables[
        "VLLM_TPU_QSA_DECODE_SINGLE_KV_BLOCK"
    ](),
    "VLLM_TPU_QSA_RING_SELECT": envs.environment_variables[
        "VLLM_TPU_QSA_RING_SELECT"
    ](),
}


def configure(**options) -> None:
    """Set this module's per-setup options (keys of ``_OPTIONS``)."""
    unknown = set(options) - set(_OPTIONS)
    if unknown:
        raise ValueError(f"unknown options: {sorted(unknown)}")
    _OPTIONS.update(options)


def _write_main_cache_universal(
    pool, rows, page, logical, valid, tile=128, overlap_edges=False
):
    """Write contiguous prefill tiles without copying the full cache pool.

    Complete page-local tiles use one large DMA. Tiles that cross a request or
    page boundary fall back to row DMAs inside the same aliased custom call.
    An outer ``lax.cond`` cannot be used here: XLA then copies the multi-GiB
    cache to reconcile the two aliased branch outputs. ``tile`` rows per
    grid step (the staged PD repack uses 64: a decode page holds 64 rows of
    one layer's compressed keys).
    """

    if len(rows) % tile or pool.shape[1] % tile:
        return pool.at[page, logical % pool.shape[1]].set(rows, mode="drop")

    offsets = logical % pool.shape[1]
    pages_by_tile = page.reshape(-1, tile)
    offsets_by_tile = offsets.reshape(-1, tile)
    valid_by_tile = valid.reshape(-1, tile)
    bulk = (
        jnp.all(valid_by_tile, axis=1)
        & jnp.all(pages_by_tile == pages_by_tile[:, :1], axis=1)
        & jnp.all(
            offsets_by_tile
            == offsets_by_tile[:, :1] + jnp.arange(tile, dtype=offsets.dtype),
            axis=1,
        )
    )

    def kernel(
        pages_ref,
        offsets_ref,
        valid_ref,
        bulk_ref,
        source_ref,
        _old_ref,
        target_ref,
        semaphore,
    ):
        program = pl.program_id(0)
        first = program * tile

        @pl.when(bulk_ref[program] != 0)
        def store_tile():
            pltpu.async_copy(
                source_ref,
                target_ref.at[pages_ref[first], pl.ds(offsets_ref[first], tile)],
                semaphore,
            ).wait()

        def row_copy(lane, row):
            return pltpu.make_async_copy(
                source_ref.at[pl.ds(lane, 1)],
                target_ref.at[pages_ref[row], pl.ds(offsets_ref[row], 1)],
                semaphore,
            )

        if overlap_edges:
            # Start every valid row's DMA, then wait them all: a serial
            # start/wait per row paid one DMA round trip per row. Rows of
            # one tile may repeat a destination only with identical bytes
            # (align_rows pads by repeating a row), so the order is free.
            @pl.when(bulk_ref[program] == 0)
            def store_edges_overlapped():
                for lane in range(tile):
                    row = first + lane

                    @pl.when(valid_ref[row] != 0)
                    def start_row(*, lane=lane, row=row):
                        row_copy(lane, row).start()

                for lane in range(tile):
                    row = first + lane

                    @pl.when(valid_ref[row] != 0)
                    def wait_row(*, lane=lane, row=row):
                        row_copy(lane, row).wait()

        else:

            @pl.when(bulk_ref[program] == 0)
            def store_edges():
                for lane in range(tile):
                    row = first + lane

                    @pl.when(valid_ref[row] != 0)
                    def store_row(*, lane=lane, row=row):
                        row_copy(lane, row).start()
                        row_copy(lane, row).wait()

    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            grid=(len(rows) // tile,),
            in_specs=[
                pl.BlockSpec(
                    (tile, *rows.shape[1:]),
                    lambda program, *_: (program,) + (0,) * (rows.ndim - 1),
                ),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[pltpu.SemaphoreType.DMA],
        ),
        out_shape=jax.ShapeDtypeStruct(pool.shape, pool.dtype),
        input_output_aliases={5: 0},
        name="qwen4_exp_main_kv_universal_tiled_scatter",
    )(
        page.astype(jnp.int32),
        offsets.astype(jnp.int32),
        valid.astype(jnp.int32),
        bulk.astype(jnp.int32),
        rows,
        pool,
    )


def main_slot_rows(rows: jax.Array, slot: int) -> jax.Array:
    """Move ``pack_rows`` output (K, V, 0, 0) to head slot ``slot``'s pair."""
    return jnp.roll(rows, 2 * slot, axis=-2) if slot else rows


def _main_slot_keep_mask(slot: int) -> int:
    # The kernels unpack an FP8 32-bit word low byte first: slot s of a
    # paired page owns bytes 2s (K) and 2s + 1 (V); see
    # ``batched_rpa.utils.convert_to_target_bitwidth``.
    return ~(0xFFFF << (16 * slot)) & 0xFFFFFFFF


def pad_rows_to_tile(rows, page, offsets, valid, tile, null_page):
    """Pads per-row write inputs to a whole number of ``tile`` rows.

    Padded rows are invalid and address ``null_page``, so the tile writers
    issue no DMA for them.
    """
    pad = (-len(rows)) % tile
    if not pad:
        return rows, page, offsets, valid
    return (
        jnp.pad(rows, ((0, pad),) + ((0, 0),) * (rows.ndim - 1)),
        jnp.pad(page, (0, pad), constant_values=null_page),
        jnp.pad(offsets, (0, pad)),
        jnp.pad(valid, (0, pad), constant_values=False),
    )


def _write_main_cache_paired(pool, rows, page, logical, valid, slot):
    """Write one layer's K/V head pair, preserving the partner layer's pair.

    Paired main KV pages (``QWEN4_EXP_PACK_MAIN_KV``) hold two layers' single
    KV heads: layer slot ``s`` stores K and V at head slots ``2s`` and
    ``2s + 1`` of every token row. FP8 packs a lane's four head slots into
    one 32-bit word, below DMA granularity, so each written row is read,
    merged word-wise and written back. Reads of one 128-row tile complete
    before any of its writes, and tiles run in order, so a token written
    twice in one step keeps its last value while the partner bytes never
    change.
    """
    packing = pool.shape[-2]
    if (
        pool.dtype != jnp.float8_e4m3fn
        or pool.shape[2] != 1
        or rows.shape[1:] != pool.shape[2:]
        or not 0 <= slot < packing // 2
    ):
        raise ValueError("Paired main KV needs one FP8 head-slot row per token")
    rows = main_slot_rows(rows, slot)
    offsets = logical % pool.shape[1]
    tile = 128
    if envs.VLLM_TPU_QSA_PAIRED_MAIN_PAD_TILE and pool.shape[1] % tile == 0:
        rows, page, offsets, valid = pad_rows_to_tile(
            rows, page, offsets, valid, tile, len(pool)
        )
    if len(rows) % tile or pool.shape[1] % tile:
        # Small steps: a gather of the touched rows feeds the in-place scatter.
        mine = (jnp.arange(packing) // 2 == slot)[:, None]
        old = pool[jnp.minimum(page, len(pool) - 1), offsets]
        merged = jnp.where(mine, rows, old)
        return pool.at[page, offsets].set(merged, mode="drop")

    keep = _main_slot_keep_mask(slot)
    width = pool.shape[-1]
    pp, oo, vv = (
        page.reshape(-1, tile),
        offsets.reshape(-1, tile),
        valid.reshape(-1, tile).astype(jnp.bool_),
    )
    bulk = (
        jnp.all(vv, axis=1)
        & jnp.all(pp == pp[:, :1], axis=1)
        & jnp.all(oo == oo[:, :1] + jnp.arange(tile, dtype=offsets.dtype), axis=1)
    )
    conflict = (
        (pp[:, :, None] == pp[:, None, :])
        & (oo[:, :, None] == oo[:, None, :])
        & vv[:, :, None]
        & vv[:, None, :]
        & ~jnp.eye(tile, dtype=jnp.bool_)[None]
    )
    unique = ~jnp.any(conflict, axis=(1, 2))

    def kernel(
        pages_ref,
        offsets_ref,
        valid_ref,
        bulk_ref,
        unique_ref,
        source_ref,
        _old_ref,
        target_ref,
        buffer_ref,
        semaphore,
    ):
        program = pl.program_id(0)
        first = program * tile

        def merge():
            old = buffer_ref.bitcast(jnp.uint32).reshape(-1, width)
            new = source_ref.bitcast(jnp.uint32).reshape(-1, width)
            old[...] = (old[...] & jnp.uint32(keep)) | new[...]

        def row_copy(lane, read):
            row = first + lane
            stored = target_ref.at[pages_ref[row], pl.ds(offsets_ref[row], 1)]
            staged = buffer_ref.at[pl.ds(lane, 1)]
            source, target = (stored, staged) if read else (staged, stored)
            return pltpu.make_async_copy(source, target, semaphore)

        def each_valid(action):
            for lane in range(tile):

                @pl.when(valid_ref[first + lane] != 0)
                def run(*, lane=lane):
                    action(lane)

        @pl.when(bulk_ref[program] != 0)
        def store_tile():
            stored = target_ref.at[pages_ref[first], pl.ds(offsets_ref[first], tile)]
            pltpu.async_copy(stored, buffer_ref, semaphore).wait()
            merge()
            pltpu.async_copy(buffer_ref, stored, semaphore).wait()

        @pl.when(bulk_ref[program] == 0)
        def store_edges():
            each_valid(lambda lane: row_copy(lane, True).start())
            each_valid(lambda lane: row_copy(lane, True).wait())
            merge()

            @pl.when(unique_ref[program] != 0)
            def store_unique():
                each_valid(lambda lane: row_copy(lane, False).start())
                each_valid(lambda lane: row_copy(lane, False).wait())

            @pl.when(unique_ref[program] == 0)
            def store_ordered():
                def store(lane):
                    copy = row_copy(lane, False)
                    copy.start()
                    copy.wait()

                each_valid(store)

    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=5,
            grid=(len(rows) // tile,),
            in_specs=[
                pl.BlockSpec(
                    (tile, *rows.shape[1:]),
                    lambda program, *_: (program,) + (0,) * (rows.ndim - 1),
                ),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.VMEM((tile, *rows.shape[1:]), pool.dtype),
                pltpu.SemaphoreType.DMA,
            ],
        ),
        out_shape=jax.ShapeDtypeStruct(pool.shape, pool.dtype),
        input_output_aliases={6: 0},
        name="qwen4_exp_main_kv_paired_slot_scatter",
    )(
        page.astype(jnp.int32),
        offsets.astype(jnp.int32),
        valid.astype(jnp.int32),
        bulk.astype(jnp.int32),
        unique.astype(jnp.int32),
        rows,
        pool,
    )


def write_main_rows(pool, rows, page, offsets):
    """``pool.at[page, offsets].set(rows, mode="drop")`` for distinct (page, offset)
    pairs: one row DMA per row with ``page < len(pool)``, all in flight together.
    At decode sizes the XLA scatter costs ~150-175 ns per row (served decode
    bench: 48 rows in 8.4 us, 96 in 14.3 us).
    """
    if rows.shape[1:] != pool.shape[2:] or rows.dtype != pool.dtype:
        raise ValueError("main KV rows must be whole pool rows")
    count, pages = len(rows), len(pool)

    def kernel(pages_ref, offsets_ref, source_ref, _old_ref, target_ref, semaphore):
        def row_copy(row):
            return pltpu.make_async_copy(
                source_ref.at[pl.ds(row, 1)],
                target_ref.at[pages_ref[row], pl.ds(offsets_ref[row], 1)],
                semaphore,
            )

        def each_written(action):
            def body(row, carry):
                @pl.when(pages_ref[row] < pages)
                def run():
                    action(row)

                return carry

            jax.lax.fori_loop(0, count, body, 0)

        each_written(lambda row: row_copy(row).start())
        each_written(lambda row: row_copy(row).wait())

    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(),
            in_specs=[
                pl.BlockSpec(rows.shape, lambda *_: (0,) * rows.ndim),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[pltpu.SemaphoreType.DMA],
        ),
        out_shape=jax.ShapeDtypeStruct(pool.shape, pool.dtype),
        input_output_aliases={3: 0},
        name="qwen4_exp_main_kv_row_write",
    )(page.astype(jnp.int32), offsets.astype(jnp.int32), rows, pool)


def write_main_cache(
    pool: jax.Array,
    rows: jax.Array,
    page: jax.Array,
    logical: jax.Array,
    valid: jax.Array,
    slot: int | None = None,
) -> jax.Array:
    """Batch independent row DMAs while preserving duplicate write order.

    ``slot`` (paired main KV pages only) writes this layer's head pair of
    each row and keeps the other's; ``None`` writes whole rows.
    """
    if (
        envs.VLLM_TPU_QSA_MAIN_RUN_WRITE
        and len(rows) >= envs.VLLM_TPU_QSA_MAIN_RUN_WRITE_MIN_TOKENS
        and (slot is None or pool.dtype == jnp.float8_e4m3fn)
    ):
        from .main_write import (
            write_main_runs,
        )

        keep = None
        if slot is not None:
            if (
                pool.shape[2] != 1
                or rows.shape[1:] != pool.shape[2:]
                or not 0 <= slot < pool.shape[-2] // 2
            ):
                raise ValueError("Paired main KV needs one FP8 head-slot row per token")
            rows, keep = main_slot_rows(rows, slot), _main_slot_keep_mask(slot)
        return write_main_runs(
            pool,
            rows,
            page,
            logical % pool.shape[1],
            valid,
            keep=keep,
            tile=envs.VLLM_TPU_QSA_MAIN_RUN_WRITE_TILE,
        )
    if slot is not None:
        return _write_main_cache_paired(pool, rows, page, logical, valid, slot)
    if envs.VLLM_TPU_QSA_MAIN_PAD_TILE and pool.shape[1] % 128 == 0:
        # Pad to whole 128-row tiles (padded rows invalid, page len(pool)) as
        # the paired writer does, so 96- or 32-row MTP draft writes take the
        # tiled kernels below instead of the XLA scatter fallback.
        rows, page, logical, valid = pad_rows_to_tile(
            rows, page, logical, valid, 128, len(pool)
        )
    batch = get_main_kv_dma_batch(pool, rows)
    if envs.VLLM_TPU_QSA_DMA_BATCH_OPT:
        while batch > 1 and len(rows) % batch:
            batch //= 2
        if batch == 1 or pool.shape[1] % 128:
            return _write_main_cache_universal(pool, rows, page, logical, valid)
        tile = 128 if len(rows) >= 128 else len(rows)
        if len(rows) % tile:
            return _write_main_cache_universal(pool, rows, page, logical, valid)
    else:
        tile = 128
        if batch == 1 or len(rows) % tile or pool.shape[1] % tile:
            return _write_main_cache_universal(pool, rows, page, logical, valid)
    offsets = logical % pool.shape[1]
    pp, oo, vv = (
        page.reshape(-1, tile),
        offsets.reshape(-1, tile),
        valid.reshape(-1, tile),
    )
    bulk = (
        (tile == 128)
        & jnp.all(vv, axis=1)
        & jnp.all(pp == pp[:, :1], axis=1)
        & jnp.all(oo == oo[:, :1] + jnp.arange(tile, dtype=offsets.dtype), axis=1)
    )
    pg, off, val = (
        page.reshape(-1, batch),
        offsets.reshape(-1, batch),
        valid.reshape(-1, batch).astype(jnp.bool_),
    )
    conflict = (
        (pg[:, :, None] == pg[:, None, :])
        & (off[:, :, None] == off[:, None, :])
        & val[:, :, None]
        & val[:, None, :]
        & ~jnp.eye(batch, dtype=jnp.bool_)[None]
    )
    unique = ~jnp.any(conflict, axis=(1, 2))

    def kernel(
        pages_ref,
        offsets_ref,
        valid_ref,
        bulk_ref,
        unique_ref,
        source_ref,
        _old_ref,
        target_ref,
        semaphores,
    ):
        program = pl.program_id(0)
        first = program * tile

        @pl.when(bulk_ref[program] != 0)
        def store_tile():
            pltpu.async_copy(
                source_ref,
                target_ref.at[pages_ref[first], pl.ds(offsets_ref[first], tile)],
                semaphores.at[0],
            ).wait()

        @pl.when(bulk_ref[program] == 0)
        def store_edges():
            for packet in range(tile // batch):
                start = packet * batch
                group = program * (tile // batch) + packet

                @pl.when(unique_ref[group] != 0)
                def store_unique(*, start=start):
                    for lane in range(batch):
                        row = first + start + lane

                        @pl.when(valid_ref[row] != 0)
                        def begin(*, lane=lane, row=row, start=start):
                            pltpu.make_async_copy(
                                source_ref.at[pl.ds(start + lane, 1)],
                                target_ref.at[
                                    pages_ref[row], pl.ds(offsets_ref[row], 1)
                                ],
                                semaphores.at[lane],
                            ).start()

                    for lane in range(batch):
                        row = first + start + lane

                        @pl.when(valid_ref[row] != 0)
                        def finish(*, lane=lane, row=row, start=start):
                            pltpu.make_async_copy(
                                source_ref.at[pl.ds(start + lane, 1)],
                                target_ref.at[
                                    pages_ref[row], pl.ds(offsets_ref[row], 1)
                                ],
                                semaphores.at[lane],
                            ).wait()

                @pl.when(unique_ref[group] == 0)
                def store_ordered(*, start=start):
                    for lane in range(batch):
                        row = first + start + lane

                        @pl.when(valid_ref[row] != 0)
                        def store(*, lane=lane, row=row, start=start):
                            pltpu.async_copy(
                                source_ref.at[pl.ds(start + lane, 1)],
                                target_ref.at[
                                    pages_ref[row], pl.ds(offsets_ref[row], 1)
                                ],
                                semaphores.at[0],
                            ).wait()

    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=5,
            grid=(len(rows) // tile,),
            in_specs=[
                pl.BlockSpec(
                    (tile, *rows.shape[1:]),
                    lambda program, *_: (program,) + (0,) * (rows.ndim - 1),
                ),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[pltpu.SemaphoreType.DMA((batch,))],
        ),
        out_shape=jax.ShapeDtypeStruct(pool.shape, pool.dtype),
        input_output_aliases={6: 0},
        name="qwen4_exp_main_kv_batched_ordered_scatter",
    )(
        page.astype(jnp.int32),
        offsets.astype(jnp.int32),
        valid.astype(jnp.int32),
        bulk.astype(jnp.int32),
        unique.astype(jnp.int32),
        rows,
        pool,
    )


# Steps with fewer key rows (decode and draft steps, small chunks) take the gather
# in `compressed_pairs`.
_PAIR_SHIFT_MIN_ROWS = 128


def _pair_values_by_shift(keys, local, mask, ratio):
    """``keys[clip(local)]`` for the rows ``mask`` keeps, without a gather.

    Row ``t``'s group members sit at ``local[t, h] = t + o`` with a small
    static offset ``o`` (``[-ratio, ratio)`` for the first half, ``[0,
    2 * ratio)`` for the second, when the row's logical position follows its
    token index), so a select over statically shifted copies gives the same
    rows. Rows ``mask`` drops are never written and may hold any value; if a
    kept row's offset is outside that range the gather runs instead.
    """
    t = jnp.arange(len(keys), dtype=local.dtype)[:, None]
    offset = local - t
    halves, ok = [], []
    for h in range(local.shape[1]):
        o = offset[:, h]
        low = (h - 1) * ratio
        candidates = range(low, low + 2 * ratio)
        out = _shift_clip(keys, candidates[0])
        for d in candidates[1:]:
            out = jnp.where((o == d)[:, None], _shift_clip(keys, d), out)
        halves.append(out)
        ok.append(jnp.all(((o >= low) & (o < low + 2 * ratio)) | ~mask[:, h]))
    return jax.lax.cond(
        jnp.all(jnp.stack(ok)),
        lambda: jnp.stack(halves, axis=1),
        lambda: keys[jnp.clip(local, 0, len(keys) - 1)],
    )


MERGED_SPAN_CODES = 8


def merged_compressed_slot(region: int, span: int = 1) -> int:
    """``compressed_slot`` of a merged layer: the region's first column and
    the table entry's span in pool pages, in one negative int (static)."""
    assert region > 0 and 1 <= span <= MERGED_SPAN_CODES, (region, span)
    return -(region * MERGED_SPAN_CODES + span - 1)


def compressed_slot_layout(
    pool: jax.Array,
    slot: int,
    ratio: int,
    *,
    key_width: int | None = None,
) -> tuple[int, int, int]:
    """Map logical compressed-key ``slot`` to ``(row_slot, lane_offset, lane_width)``.

    When ``QWEN4_EXP_PACK_COMPRESSED_K_128`` is enabled and keys fit in 128
    lanes while the pool row is at least 256 lanes wide, slots first fill
    ``row_slot`` in ``[0, physical_slots)`` at lane half ``[0, 128)`` and then
    at ``[128, 256)``, preserving whole-row behavior whenever the flag is off.
    """
    width = pool.shape[-1]
    if (
        slot < 0
        or not envs.QWEN4_EXP_PACK_COMPRESSED_K_128
        or width < 256
        or width % 128 != 0
        or (key_width is not None and key_width > 128)
    ):
        return slot, 0, width
    packing = 4 if pool.dtype == jnp.float8_e4m3fn else 2
    pairs_per_page = math.prod(pool.shape[1:-1]) // packing
    layer_pairs = pool.shape[1] // (2 * ratio)
    physical_slots = pairs_per_page // layer_pairs
    halves = width // 128
    row_slot = slot % physical_slots
    lane_half = slot // physical_slots
    assert lane_half < halves, "packed compressed-key slot exceeds its pool page"
    return row_slot, lane_half * 128, 128


def compressed_region(slot: int) -> int:
    """First compressed-key column of the merged region for ``slot`` < 0.

    ``QWEN4_EXP_MERGE_COMPRESSED_K``: a layer's compressed keys live in its
    main KV carrier, after the scheduler's ``N`` pages. One page's worth of
    tokens has keys filling ``1 / cols`` of a page (``cols = page_bytes /
    keys_per_page``); a main-KV table entry spans ``merged_span(slot)`` pages
    of tokens (2 under PCP2), so entry ``c``'s keys are columns
    ``cols * N + span * c + i`` of that region. The layer binds
    ``merged_compressed_slot(cols * N, span)``.
    """
    assert slot < 0, slot
    return -slot // MERGED_SPAN_CODES


def merged_span(slot: int) -> int:
    """Pool pages of tokens one main-KV table entry covers, for ``slot`` < 0."""
    assert slot < 0, slot
    return -slot % MERGED_SPAN_CODES + 1


def _pair_fields(complete, req, logical, starts, context, ratio, page_rows, dcp, count):
    """``compressed_pairs``' table-free parts (the step plan's ``pairs`` site):
    ``(write, row_pair, mask, local_index)``; the pair index is
    ``table[req, logical // span] * pairs_per_page + row_pair`` (+ the slot's
    offset) and the values ``keys[local_index]``."""
    group = logical // ratio
    end = context[req] + starts[req + 1] - starts[req]
    write = complete & ((group % 2 == 1) | (logical + ratio >= end))
    if dcp is not None:
        rank, size = dcp
        owner = (logical // page_rows) % size
        write = write & (owner == jnp.asarray(rank).reshape(()).astype(owner.dtype))
    row_pair = (logical % page_rows) // (2 * ratio)
    first_end = (group // 2 * 2 + 1) * ratio - 1
    local = (
        starts[req, None]
        + first_end[:, None]
        + jnp.arange(2)[None] * ratio
        - context[req, None]
    )
    mask = (local >= starts[req, None]) & (local < starts[req + 1, None])
    return write, row_pair, mask, jnp.clip(local, 0, count - 1)


def compressed_pairs(
    pool,
    keys,
    complete,
    req,
    logical,
    starts,
    context,
    table,
    ratio,
    slot=0,
    dcp=None,
    step_plan=None,
):
    """Pair destinations, writers, half masks and values of ``write_compressed``.

    ``dcp=(rank int32[1], D)`` (``VLLM_TPU_QSA_COMPRESSED_DCP``): a table entry
    covers ``D`` pool blocks and this rank writes only the groups of its owned
    blocks (owner ``(t // B) % D``), at row ``t % B`` of the entry's page.

    Returns ``(pair, write, mask, values)``: ``pair`` indexes
    ``pool.reshape(-1, packing, width)``, ``write`` marks the one writer of
    each touched pair, ``mask[:, h]`` marks the BF16 halves it fills from
    ``values[:, h]`` (padded to the carrier width).
    """
    packing = 4 if pool.dtype == jnp.float8_e4m3fn else 2
    row_slot, _, lane_width = compressed_slot_layout(
        pool, slot, ratio, key_width=keys.shape[-1]
    )
    pairs_per_page = math.prod(pool.shape[1:-1]) // packing
    if step_plan is not None:
        if slot < 0:
            raise ValueError("step_plan covers unmerged compressed keys (slot >= 0)")
        write, row_pair, mask, local_index = step_plan.site(
            "pairs",
            lambda: _pair_fields(
                complete,
                req,
                logical,
                starts,
                context,
                ratio,
                pool.shape[1],
                dcp,
                len(keys),
            ),
        )
        span = pool.shape[1] if dcp is None else dcp[1] * pool.shape[1]
        layer_pairs = pool.shape[1] // (2 * ratio)
        pair = table[req, logical // span] * pairs_per_page + row_pair
        if row_slot > 0:
            assert (row_slot + 1) * layer_pairs <= pairs_per_page, (
                "packed compressed-key slot exceeds its pool page"
            )
            pair = pair + row_slot * layer_pairs
        values = keys[local_index]
        values = jnp.pad(values, ((0, 0), (0, 0), (0, lane_width - keys.shape[-1])))
        return pair, write, mask, values
    group = logical // ratio
    end = context[req] + starts[req + 1] - starts[req]
    write = complete & ((group % 2 == 1) | (logical + ratio >= end))
    span = pool.shape[1]
    if dcp is not None:
        rank, size = dcp
        span = size * pool.shape[1]
        owner = (logical // pool.shape[1]) % size
        write = write & (owner == jnp.asarray(rank).reshape(()).astype(owner.dtype))
    layer_pairs = pool.shape[1] // (2 * ratio)
    if slot < 0:
        # Merged keys: a page's worth of keys fills one column of the pool's
        # compressed-key region; a table entry of `merged_span` pages owns that
        # many consecutive columns, column ``span * table + i + region``.
        m = merged_span(slot)
        if dcp is not None:
            # Split merged keys (PCP + compressed DCP): this rank keeps one
            # column per entry, the keys of its owned page of the entry.
            column = table[req, logical // span]
        else:
            entry = m * pool.shape[1]
            column = (
                table[req, logical // entry] * m + (logical % entry) // pool.shape[1]
            )
        pair = (column + compressed_region(slot)) * layer_pairs + (
            logical % pool.shape[1]
        ) // (2 * ratio)
    else:
        pair = table[req, logical // span] * pairs_per_page + (
            logical % pool.shape[1]
        ) // (2 * ratio)
    if row_slot > 0:
        assert (row_slot + 1) * layer_pairs <= pairs_per_page, (
            "packed compressed-key slot exceeds its pool page"
        )
        pair = pair + row_slot * layer_pairs
    first_end = (group // 2 * 2 + 1) * ratio - 1
    local = (
        starts[req, None]
        + first_end[:, None]
        + jnp.arange(2)[None] * ratio
        - context[req, None]
    )
    mask = (local >= starts[req, None]) & (local < starts[req + 1, None])
    # The shift select replaces a prefill step's per-row gather; on a step under
    # _PAIR_SHIFT_MIN_ROWS its cond and constant operands cost more than the gather.
    if (
        _OPTIONS["VLLM_TPU_QSA_COMPRESSED_PAIR_SHIFT"]
        and len(local) == len(keys)
        and len(keys) >= _PAIR_SHIFT_MIN_ROWS
    ):
        values = _pair_values_by_shift(keys, local, mask, ratio)
    else:
        values = keys[jnp.clip(local, 0, len(keys) - 1)]
    values = jnp.pad(values, ((0, 0), (0, 0), (0, lane_width - keys.shape[-1])))
    return pair, write, mask, values


def write_compressed_pairs(pool, pair, write, mask, values, *, lane_offset: int = 0):
    """``write_compressed``'s per-pair writer for ``compressed_pairs`` outputs.

    Rows are written in order, so a destination listed twice keeps its last
    value; callers may concatenate several layers' pairs into one call.
    """
    packing = 4 if pool.dtype == jnp.float8_e4m3fn else 2
    width = pool.shape[-1]
    lane_width = values.shape[-1] if values.ndim == 3 else width
    if (
        lane_offset < 0
        or lane_offset % 128
        or lane_width <= 0
        or lane_width % 128
        or lane_offset + lane_width > width
    ):
        raise ValueError(
            f"lane window [{lane_offset}, {lane_offset + lane_width}) out of "
            f"bounds for width {width}"
        )
    slice_lanes = lane_width < width or lane_offset != 0
    view = pool.reshape(-1, packing, width)

    def per_pair_kernel(indices, active, row_mask, values_ref, old, updated):
        t = pl.program_id(0)

        @pl.when(active[t] != 0)
        def store():
            def copy(tile, semaphore):
                target = (
                    updated.at[indices[t], :, pl.ds(lane_offset, lane_width)]
                    if slice_lanes
                    else updated.at[indices[t]]
                )
                bf = tile.bitcast(jnp.bfloat16) if pool.dtype != jnp.bfloat16 else tile
                full_pair = (row_mask[t, 0] != 0) & (row_mask[t, 1] != 0)

                @pl.when(full_pair)
                def initialize_full_pair():
                    # Both BF16 rows cover every byte in the packed carrier;
                    # no old value is semantically observable.
                    bf[...] = values_ref[0]

                @pl.when(~full_pair)
                def merge_partial_pair():
                    pltpu.async_copy(target, tile, semaphore).wait()
                    row = jnp.broadcast_to(jnp.arange(2)[:, None], (2, lane_width))
                    mask = jnp.where(row == 0, row_mask[t, 0], row_mask[t, 1]) != 0
                    bf[...] = jnp.where(mask, values_ref[0], bf[...])

                pltpu.async_copy(tile, target, semaphore).wait()

            pl.run_scoped(
                copy,
                pltpu.VMEM((packing, lane_width), pool.dtype),
                pltpu.SemaphoreType.DMA,
            )

    def update(view, indices, active, row_mask, rows):
        return pl.pallas_call(
            per_pair_kernel,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=3,
                grid=(len(indices),),
                in_specs=[
                    pl.BlockSpec((1, 2, lane_width), lambda t, *args: (t, 0, 0)),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                ],
                out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            ),
            out_shape=jax.ShapeDtypeStruct(view.shape, view.dtype),
            input_output_aliases={4: 0},
        )(indices, active, row_mask, rows, view)

    pair = pair.astype(jnp.int32)
    write = write.astype(jnp.int32)
    mask = mask.astype(jnp.int32)
    # The compiler prefetches the rows operand into SMEM. A 4K-token step
    # makes it 2 MiB, above v7's 1 MiB limit. Bound each write to 512 KiB.
    bytes_per_token = 2 * lane_width * jnp.dtype(jnp.bfloat16).itemsize
    max_rows = max(1, (512 * 1024) // bytes_per_token)
    chunk_size = min(len(pair), 512, 1 << (max_rows.bit_length() - 1))
    if len(pair) <= chunk_size:
        view = update(view, pair, write, mask, values)
    else:
        padding = (-len(pair)) % chunk_size

        def split(x):
            x = jnp.pad(x, ((0, padding),) + ((0, 0),) * (x.ndim - 1))
            return x.reshape(-1, chunk_size, *x.shape[1:])

        chunks = tuple(map(split, (pair, write, mask, values)))

        def step(owner, inputs):
            return update(owner, *inputs), None

        view, _ = jax.lax.scan(step, view, chunks)
    return view.reshape(pool.shape)


def write_compressed_pairs_unique(
    pool, pair, write, mask, values, *, lane_offset: int = 0
):
    """``write_compressed_pairs`` for steps whose writers hit distinct pairs.

    The writers (``write``) are compacted to the front in order and handled by
    one kernel step: all partial pairs are read with concurrent DMAs, merged in
    VMEM, then all pairs written with concurrent DMAs, instead of one grid step
    and two serial DMAs per row. Distinct destinations make the order of the
    writes unobservable, so the pool ends with ``write_compressed_pairs``'
    bytes. If two writers share a pair the ordered writer runs instead.
    """
    packing = 4 if pool.dtype == jnp.float8_e4m3fn else 2
    width = pool.shape[-1]
    lane_width = values.shape[-1] if values.ndim == 3 else width
    if (
        lane_offset < 0
        or lane_offset % 128
        or lane_width <= 0
        or lane_width % 128
        or lane_offset + lane_width > width
    ):
        raise ValueError(
            f"lane window [{lane_offset}, {lane_offset + lane_width}) out of "
            f"bounds for width {width}"
        )
    slice_lanes = lane_width < width or lane_offset != 0
    n = len(pair)
    write = write.astype(jnp.bool_)
    order = jnp.argsort(~write, stable=True)
    count = jnp.sum(write, dtype=jnp.int32)
    pair_c = pair.astype(jnp.int32)[order]
    mask_c = mask.astype(jnp.int32)[order]
    values_c = values[order]
    live = jnp.arange(n) < count
    dup = (pair_c[:, None] == pair_c[None, :]) & live[:, None] & live[None, :]
    unique = ~jnp.any(dup & ~jnp.eye(n, dtype=jnp.bool_))
    view = pool.reshape(-1, packing, width)

    def kernel(
        scalars, pair_ref, smask_ref, vmask_ref, values_ref, _old, out, buf, sem
    ):
        bf = buf.bitcast(jnp.bfloat16) if pool.dtype != jnp.bfloat16 else buf

        def partial(i):
            return (smask_ref[i, 0] == 0) | (smask_ref[i, 1] == 0)

        def copy(i, read):
            row_ref = (
                out.at[pair_ref[i], :, pl.ds(lane_offset, lane_width)]
                if slice_lanes
                else out.at[pair_ref[i]]
            )
            src, dst = row_ref, buf.at[i]
            # Equal-sized copies share one semaphore: each wait retires one copy.
            return pltpu.make_async_copy(*((src, dst) if read else (dst, src)), sem)

        def each(fn):
            def body(i, c):
                fn(i)
                return c

            jax.lax.fori_loop(0, scalars[0], body, 0)

        def if_partial(fn):
            def run(i):
                @pl.when(partial(i))
                def _():
                    fn(i)

            return run

        def merge_row(i):
            rows = jnp.broadcast_to(jnp.arange(2)[:, None], (2, lane_width))
            keep = jnp.where(rows == 0, vmask_ref[i, 0], vmask_ref[i, 1]) != 0
            bf[i] = jnp.where(keep, values_ref[i], bf[i])

        @pl.when(scalars[1] != 0)
        def concurrent():
            each(if_partial(lambda i: copy(i, True).start()))
            each(if_partial(lambda i: copy(i, True).wait()))
            each(merge_row)
            each(lambda i: copy(i, False).start())
            each(lambda i: copy(i, False).wait())

        @pl.when(scalars[1] == 0)
        def ordered():
            def row(i):
                @pl.when(partial(i))
                def _():
                    copy(i, True).start()
                    copy(i, True).wait()

                merge_row(i)
                copy(i, False).start()
                copy(i, False).wait()

            each(row)

    view = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(1,),
            in_specs=[
                pl.BlockSpec((n, 2), lambda i, *_: (0, 0)),
                pl.BlockSpec((n, 2, lane_width), lambda i, *_: (0, 0, 0)),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.VMEM((n, packing, lane_width), pool.dtype),
                pltpu.SemaphoreType.DMA,
            ],
        ),
        out_shape=jax.ShapeDtypeStruct(view.shape, view.dtype),
        input_output_aliases={5: 0},
        name="qwen4_exp_compressed_kv_unique_pairs",
    )(
        jnp.stack([count, unique.astype(jnp.int32)]),
        pair_c,
        mask_c,
        mask_c,
        values_c,
        view,
    )
    return view.reshape(pool.shape)


def write_compressed(
    pool,
    keys,
    complete,
    req,
    logical,
    starts,
    context,
    table,
    ratio,
    slot=0,
    dcp=None,
    *,
    decode=False,
):
    """One writer per BF16 pair, preserving the other half of partial pairs.

    An FP8 carrier packs two BF16 rows in one 32-bit sublane. Writing a lone
    BF16 row needs a read/modify/write; the last completion in each pair owns
    that write and includes both new rows when both completed this step.

    ``slot`` selects this layer's region of a page shared by packed layers:
    each layer's keys for one manager page occupy ``pool.shape[1] // (2 *
    ratio)`` consecutive pairs (see ``pool_layout.pooled_cache_specs``).

    ``decode`` marks a decode/verify-sized step. With ``dcp`` a rank owns
    about a quarter of such a step's few writers, and the run writer's
    compaction costs more than it saves; VLLM_TPU_QSA_COMPRESSED_WRITE picks
    the writer instead of the row count: ``scatter`` the per-pair kernel at
    any row count, ``inflight`` compressed_write.write_pairs (one program,
    every DMA in flight).
    """
    packing = 4 if pool.dtype == jnp.float8_e4m3fn else 2
    width = pool.shape[-1]
    _, lane_offset, lane_width = compressed_slot_layout(
        pool, slot, ratio, key_width=keys.shape[-1]
    )
    slice_lanes = lane_width < width or lane_offset != 0
    view = pool.reshape(-1, packing, width)
    pair, write, mask, values = compressed_pairs(
        pool,
        keys,
        complete,
        req,
        logical,
        starts,
        context,
        table,
        ratio,
        slot,
        **({"dcp": dcp} if dcp is not None else {}),
    )
    mode = envs.VLLM_TPU_QSA_COMPRESSED_WRITE if decode and dcp is not None else ""
    if mode == "inflight":
        from .compressed_write import (
            write_pairs,
        )

        return write_pairs(
            view, pair, write, mask, values, lane_offset=lane_offset
        ).reshape(pool.shape)
    per_pair = mode == "scatter"
    if (
        not per_pair
        and _OPTIONS["VLLM_TPU_QSA_COMPRESSED_RUN_WRITE"]
        and len(keys) >= envs.VLLM_TPU_QSA_COMPRESSED_RUN_WRITE_MIN_TOKENS
    ):
        from .compressed_write import (
            write_runs,
        )

        return write_runs(
            view,
            pair,
            write,
            mask,
            values,
            len(context),
            ratio,
            lane_offset=lane_offset,
        ).reshape(pool.shape)
    tile = 128
    if not per_pair and len(keys) >= tile and len(keys) % tile == 0:
        # A complete ratio-4 prefill page contains sixteen adjacent carrier
        # rows. Pack them in VMEM and issue one 16 KiB DMA instead of sixteen
        # 1 KiB writes. Only compact routing scalars live in SMEM; the full
        # fallback metadata is block-loaded into VMEM so T8192 fits v7 SMEM.
        pair_lanes = tuple(range(2 * ratio - 1, tile, 2 * ratio))
        expected = jnp.zeros((tile,), jnp.bool_).at[jnp.asarray(pair_lanes)].set(True)
        tiled_write = write.reshape(-1, tile)
        tiled_pair = pair.reshape(-1, tile)
        tiled_mask = mask.reshape(-1, tile, 2)
        first_pair = tiled_pair[:, pair_lanes[0]]
        bulk = (
            jnp.all(tiled_write == expected[None], axis=1)
            & jnp.all(tiled_mask[:, pair_lanes], axis=(1, 2))
            & jnp.all(
                tiled_pair[:, pair_lanes]
                == first_pair[:, None]
                + jnp.arange(len(pair_lanes), dtype=tiled_pair.dtype)[None],
                axis=1,
            )
        )

        def tiled_kernel(
            first_ref,
            bulk_ref,
            indices_ref,
            active_ref,
            masks_ref,
            values_ref,
            _old,
            updated,
        ):
            program = pl.program_id(0)

            @pl.when(bulk_ref[program] != 0)
            def store_tile():
                def copy(rows, semaphore):
                    bf = (
                        rows.bitcast(jnp.bfloat16)
                        if pool.dtype != jnp.bfloat16
                        else rows
                    )
                    for output, lane in enumerate(pair_lanes):
                        bf[output] = values_ref[lane]
                    target = (
                        updated.at[
                            pl.ds(first_ref[program], len(pair_lanes)),
                            :,
                            pl.ds(lane_offset, lane_width),
                        ]
                        if slice_lanes
                        else updated.at[pl.ds(first_ref[program], len(pair_lanes))]
                    )
                    pltpu.async_copy(rows, target, semaphore).wait()

                pl.run_scoped(
                    copy,
                    pltpu.VMEM((len(pair_lanes), packing, lane_width), pool.dtype),
                    pltpu.SemaphoreType.DMA,
                )

            @pl.when(bulk_ref[program] == 0)
            def store_edges():
                for lane in range(tile):

                    @pl.when(active_ref[lane] != 0)
                    def store_row(*, lane=lane):
                        def copy(row, semaphore, *, lane=lane):
                            target = (
                                updated.at[
                                    indices_ref[lane], :, pl.ds(lane_offset, lane_width)
                                ]
                                if slice_lanes
                                else updated.at[indices_ref[lane]]
                            )
                            bf = (
                                row.bitcast(jnp.bfloat16)
                                if pool.dtype != jnp.bfloat16
                                else row
                            )
                            pltpu.async_copy(target, row, semaphore).wait()
                            local_row = jnp.broadcast_to(
                                jnp.arange(2)[:, None], (2, lane_width)
                            )
                            row_mask = (
                                jnp.where(
                                    local_row == 0,
                                    masks_ref[lane, 0],
                                    masks_ref[lane, 1],
                                )
                                != 0
                            )
                            bf[...] = jnp.where(row_mask, values_ref[lane], bf[...])
                            pltpu.async_copy(row, target, semaphore).wait()

                        pl.run_scoped(
                            copy,
                            pltpu.VMEM((packing, lane_width), pool.dtype),
                            pltpu.SemaphoreType.DMA,
                        )

        view = pl.pallas_call(
            tiled_kernel,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=2,
                grid=(len(keys) // tile,),
                in_specs=[
                    pl.BlockSpec((tile,), lambda program, *_: (program,)),
                    pl.BlockSpec((tile,), lambda program, *_: (program,)),
                    pl.BlockSpec((tile, 2), lambda program, *_: (program, 0)),
                    pl.BlockSpec(
                        (tile, 2, lane_width), lambda program, *_: (program, 0, 0)
                    ),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                ],
                out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            ),
            out_shape=jax.ShapeDtypeStruct(view.shape, view.dtype),
            input_output_aliases={6: 0},
            name="qwen4_exp_compressed_kv_page_tiled_scatter",
        )(
            first_pair.astype(jnp.int32),
            bulk.astype(jnp.int32),
            pair.astype(jnp.int32),
            write.astype(jnp.int32),
            mask.astype(jnp.int32),
            values,
            view,
        )
        return view.reshape(pool.shape)

    return write_compressed_pairs(
        pool, pair, write, mask, values, lane_offset=lane_offset
    )


def _request_window(t0, size, starts, context):
    """The requests owning flat tokens ``[t0, t0 + size)``, as a ragged batch.

    Returns ``(ids, seq_lens, cu_q_lens, distribution)`` over ``size`` request
    rows. Nonempty requests overlapping the window come first in token order;
    each owns at least one window token, so ``size`` rows always suffice. A
    request cut by the window keeps only its window tokens, and its sequence
    length drops by the tokens cut from its end, so every kept token keeps
    its absolute position. Filler rows are empty and never scheduled.
    """
    num_requests = len(context)
    begins, ends = starts[:-1], starts[1:]
    overlap = (ends > begins) & (begins < t0 + size) & (ends > t0)
    if envs.VLLM_TPU_QSA_SCATTER_FREE_META:
        # Scatter-free / sort-free VPU prefix compaction: avoids XLA
        # nonzero bitonic sort + SparseCore scatter_offload at any window size.
        pos = jnp.cumsum(overlap.astype(jnp.int32)) - 1
        req_idx = jnp.arange(num_requests, dtype=jnp.int32)[None, :]
        ov = overlap[None, :]
        ps = pos[None, :]

        def _match(slots):
            hit = ov & (ps == slots[:, None])
            return jnp.where(
                jnp.any(hit, axis=1),
                jnp.sum(jnp.where(hit, req_idx, 0), axis=1),
                num_requests,
            )

        all_slots = jnp.arange(size, dtype=jnp.int32)
        if size * num_requests <= 65536:
            ids = _match(all_slots)
        else:
            tile = max(1, min(size, 65536 // max(1, num_requests)))
            pad = (-size) % tile
            padded = (
                jnp.pad(all_slots, (0, pad), constant_values=size) if pad else all_slots
            )
            ids = jax.lax.map(_match, padded.reshape(-1, tile)).reshape(-1)[:size]
    else:
        (ids,) = jnp.nonzero(overlap, size=size, fill_value=num_requests)
    real = ids < num_requests
    ids = jnp.minimum(ids, num_requests - 1)
    window_end = jnp.minimum(ends[ids], t0 + size)
    hi = jnp.where(real, window_end - t0, 0)
    hi = jnp.where(real, hi, jnp.max(hi))
    cu_q_lens = jnp.concatenate([jnp.zeros((1,), jnp.int32), hi.astype(jnp.int32)])
    seq_lens = jnp.where(real, context[ids] + window_end - begins[ids], 0)
    num_decodes = decode_prefix(cu_q_lens)
    num_seqs = jnp.sum(real.astype(jnp.int32))
    distribution = jnp.stack([num_decodes, num_decodes, num_seqs]).astype(jnp.int32)
    return ids, seq_lens.astype(jnp.int32), cu_q_lens, distribution


def _select_shared_stream(
    query, starts, context, table, *, chunk_size, score, step_plan=None
):
    """Decode/verify selection with one KV stream per request.

    The per-token decode path scores every query token as its own one-token
    sequence, so the K+1 verify tokens of a request each re-stream its whole
    compressed-key history. Here every ``chunk_size``-token window is scored as
    a ragged batch of its requests: one-token requests keep the batched decode
    pass, longer ones share one stream per query block. ``score`` returns
    ``[window, block_topk]`` selections for one window.
    """
    if step_plan is not None:
        if len(query) > chunk_size:
            raise ValueError(
                "step_plan covers one decode window "
                f"(rows {len(query)}, chunk {chunk_size})"
            )
        ids, seq_lens, cu_q_lens, distribution = step_plan.site(
            "window", lambda: _request_window(0, len(query), starts, context)
        )
        return score(query, seq_lens, table[ids], cu_q_lens, distribution)
    if len(query) <= chunk_size:
        return score(
            query, *_shared_stream_operands(0, len(query), starts, context, table)
        )
    padding = (-len(query)) % chunk_size
    q = jnp.pad(query, ((0, padding),) + ((0, 0),) * (query.ndim - 1))
    windows = q.reshape(-1, chunk_size, *q.shape[1:])
    t0s = jnp.arange(len(windows), dtype=jnp.int32) * chunk_size

    def window(carry, inputs):
        q, t0 = inputs
        return carry, score(
            q, *_shared_stream_operands(t0, chunk_size, starts, context, table)
        )

    _, selected = jax.lax.scan(window, None, (windows, t0s))
    return selected.reshape(-1, *selected.shape[2:])[: len(query)]


def _shared_stream_operands(t0, size, starts, context, table):
    ids, seq_lens, cu_q_lens, distribution = _request_window(t0, size, starts, context)
    return seq_lens, table[ids], cu_q_lens, distribution


def _shard_pages(pages, shard, align):
    """This rank's kernel pages of each row: columns ``rank, rank + size, ...``.

    ``pages`` is ``[rows, pages_per_row]`` of 128-token kernel pages. Rank
    ``r`` of ``size`` owns kernel page ``j`` of every request when
    ``j % size == r``, which is StreamIndex's context-parallel layout with a
    one-page interleave: local compressed index ``l`` is global
    ``cp_local_to_global(l, r, size, page_rows)``. The local width is padded
    to ``align`` pages (the widest KV block) with page 0; lengths mask it.
    """
    rank, size = shard
    width = pages.shape[1]
    local = -(-width // size)
    local += (-local) % align
    pages = jnp.pad(pages, ((0, 0), (0, local * size - width)))
    return pages.reshape(len(pages), local, size)[:, :, rank]


def _sharded_topk(
    q, weights, cache, seq_lens, pages, cu, distribution, *, shard, rows, **kw
):
    """``streamindex_topk`` over this rank's key slice, as merge candidates.

    Returns int32 ``[tokens, k, 2]``: f32 score bits and the *global*
    compressed position of each local winner; unfilled slots are ``-1`` with
    score ``-inf``. ``pages`` is the full ``[seqs, pages_per_seq]`` table.
    """
    align = max(
        kw["num_kv_pages_per_block"]
        if isinstance(kw["num_kv_pages_per_block"], tuple)
        else (kw["num_kv_pages_per_block"],)
    )
    rank, size = shard
    kw.pop("enable_early_exit", None)
    idx, bits = streamindex_topk(
        q,
        weights,
        cache,
        seq_lens,
        _shard_pages(pages, shard, align).reshape(-1),
        cu,
        distribution,
        enable_early_exit=False,
        cp_size=size,
        cp_rank=rank,
        interleave_size=rows * kw["compression_ratio"],
        return_scores=True,
        **kw,
    )
    filled = idx >= 0
    position = jnp.where(filled, cp_local_to_global(idx, rank, size, rows), -1)
    bits = jnp.where(filled, bits.astype(jnp.int32), BITS_NEG_INF)
    return jnp.stack([bits, position.astype(jnp.int32)], axis=-1)


@dataclasses.dataclass(frozen=True)
class _SequentialSparseCoreTopK(SparseCoreTopK):
    """The SparseCore selector without the score / next-chunk overlap: the
    DCP owned scan's chunked prefill otherwise leaves unannotated ops inside
    an overlap group ("annotation groups with gaps", bench)."""

    overlaps_scoring: ClassVar[bool] = False


def _dcp_topk(
    q,
    weights,
    cache,
    seq_lens,
    pages,
    cu,
    distribution,
    *,
    dcp,
    block_tokens,
    bounded_copy=False,
    step_plan=None,
    **kw,
):
    """``streamindex_topk`` over this DCP rank's owned compressed groups.

    Under ``VLLM_TPU_QSA_COMPRESSED_DCP`` a table entry covers ``D *
    block_tokens`` tokens and the rank holds the groups of its owned
    ``block_tokens``-token blocks (owner ``(t // block_tokens) % D``) in the
    entry's page: ``pages`` [seqs, kernel pages] lists them in local order,
    which is StreamIndex's context-parallel layout with a ``block_tokens``
    interleave. Returns int32 ``[tokens, k, 2]``: f32 score bits and the global
    group id of each local winner (``dcp_select.EMPTY`` / ``-inf`` unfilled).
    """
    from .dcp_select import EMPTY

    rank, size = dcp
    rank = jnp.asarray(rank, jnp.int32).reshape(-1)[0]
    align = max(
        kw["num_kv_pages_per_block"]
        if isinstance(kw["num_kv_pages_per_block"], tuple)
        else (kw["num_kv_pages_per_block"],)
    )
    kw.pop("enable_early_exit", None)
    kw["topk_backend"] = _SequentialSparseCoreTopK(bounded_copy=bool(bounded_copy))
    if envs.VLLM_TPU_QSA_COMPRESSED_DCP_LOCAL_MERGE:
        # Whole int32 sublane tiles per score row: the rank's local rows
        # (e.g. 130 x 128 positions) otherwise get a relayout copy before
        # the SparseCore top-k.
        kw["score_sublane_align"] = 8
    # `pages` are kernel pages, or pool pages the KV reader expands
    # (VLLM_TPU_QSA_DCP_POOL_PAGE_TABLE): pad to whole widest KV blocks.
    expansion = kw["components"].table_expansion[0] if kw.get("components") else 1
    align = -(-align // expansion)
    pages = jnp.pad(pages, ((0, 0), (0, (-pages.shape[1]) % align)))
    if step_plan is not None:
        kw["return_step_metadata" if step_plan.record else "step_metadata"] = (
            True if step_plan.record else step_plan.take("sidx")
        )
    result = streamindex_topk(
        q,
        weights,
        cache,
        seq_lens,
        pages.reshape(-1),
        cu,
        distribution,
        enable_early_exit=False,
        cp_size=size,
        cp_rank=rank,
        interleave_size=block_tokens,
        return_scores=True,
        **kw,
    )
    if step_plan is not None and step_plan.record:
        return step_plan.keep("sidx", result)
    idx, bits = result
    filled = idx >= 0
    ratio = kw["compression_ratio"]
    position = jnp.where(
        filled, cp_local_to_global(idx, rank, size, block_tokens // ratio), EMPTY
    )
    if bits.dtype != jnp.int32:
        bits = jax.lax.bitcast_convert_type(bits.astype(jnp.float32), jnp.int32)
    bits = jnp.where(filled, bits, BITS_NEG_INF)
    return jnp.stack([bits, position.astype(jnp.int32)], axis=-1)


def merge_candidates(candidates, k, *, topk=None):
    """Exact top-``k`` of all ranks' candidates, lower position first on ties.

    ``candidates`` is int32 ``[tokens, n, 2]`` (f32 score bits, global
    position; position ``-1`` is empty). Every global winner is in its owner
    rank's local top-``k``: that rank ranks it with the same (score, lower
    position) order, so at most ``k - 1`` of its own keys precede it. A
    SparseCore top-``k`` over the gathered scores finds the threshold score;
    only rows with more threshold ties than free slots are re-selected, taking
    the lowest-position ties as the replicated indexer does. Returns int32
    ``[tokens, k]`` positions with a ``-1`` suffix.
    """
    if topk is None:
        from .sparsecore_topk import (
            sparsecore_topk,
        )

        def topk(bits, k):
            return sparsecore_topk(bits, k, write_empty_rows=True)

    bits, position = candidates[..., 0], candidates[..., 1]
    filled = position >= 0
    bits = jnp.where(filled, bits, BITS_NEG_INF)
    slots = topk(bits, k)
    taken = slots >= 0
    safe = jnp.maximum(slots, 0)
    blocks = jnp.where(taken, jnp.take_along_axis(position, safe, axis=1), -1)

    scores = jax.lax.bitcast_convert_type(bits, jnp.float32)
    threshold = jnp.min(
        jnp.where(taken, jnp.take_along_axis(scores, safe, axis=1), jnp.inf),
        axis=1,
        keepdims=True,
    )
    strict = filled & (scores > threshold)
    tied = filled & (scores == threshold)
    quota = jnp.sum(taken, axis=1) - jnp.sum(strict, axis=1)
    ambiguous = jnp.sum(tied, axis=1) > quota

    def reselect(blocks):
        # The quota-th smallest tied position, one bit at a time.
        def bit(i, cut):
            trial = cut + jnp.left_shift(1, 30 - i)
            below = jnp.sum(tied & (position < trial[:, None]), axis=1)
            return jnp.where(below < quota, trial, cut)

        cut = jax.lax.fori_loop(0, 31, bit, jnp.zeros_like(quota))
        won = strict | (tied & (position <= cut[:, None]))
        slot = jnp.where(won, jnp.cumsum(won, axis=1) - 1, k)
        rows = jnp.broadcast_to(jnp.arange(len(won))[:, None], won.shape)
        exact = (
            jnp.full(blocks.shape, -1, jnp.int32)
            .at[rows, slot]
            .set(position, mode="drop")
        )
        return jnp.where(ambiguous[:, None], exact, blocks)

    return jax.lax.cond(jnp.any(ambiguous), reselect, lambda b: b, blocks)


def token_shard_step(starts, context, shard_index, rows):
    """Request layout of token rows ``[s * rows, (s + 1) * rows)`` of a step.

    ``shard_index``: int32 ``[1]`` (an operand, so every rank traces the same
    program). Returns ``(base, sub_starts, sub_context)``: the shard's first
    row, the request starts re-based to the shard and each request's context
    advanced by its rows before the shard. A request's rows in the shard see
    the same keys as in the whole step, so the indexer selects the same
    blocks for them; rows past ``starts[-1]`` stay outside every request.
    """
    base = shard_index.reshape(()).astype(jnp.int32) * rows
    sub_starts = jnp.clip(starts - base, 0, rows).astype(starts.dtype)
    before = jnp.clip(base - starts[:-1], 0, starts[1:] - starts[:-1])
    return base, sub_starts, (context + before).astype(context.dtype)


def request_shard_width(starts, rows, size, align):
    """Live rows per rank of a request-sharded decode step (O1s).

    The step's ``starts[-1]`` live token rows are split into ``size``
    consecutive ranges of ``w`` rows: ``ceil(live / size)`` rounded up to
    ``align`` (the rows of one MTP verify request, so a request stays on one
    rank when every request carries ``align`` rows), capped at the static
    per-rank slice ``rows = T / size`` so a rank's range always fits its
    slice.
    """
    live = starts[-1].astype(jnp.int32)
    w = (live + size - 1) // size
    w = (w + align - 1) // align * align
    return jnp.clip(w, 1, rows)


def request_shard_step(starts, context, shard_index, rows, size, align):
    """``token_shard_step`` over this rank's ``request_shard_width`` rows.

    Returns ``(base, sub_starts, sub_context)`` for the static slice
    ``[base, base + rows)``: rows past this rank's ``w`` live rows lie outside
    every request, so the indexer skips them.
    """
    w = request_shard_width(starts, rows, size, align)
    base = shard_index.reshape(()).astype(jnp.int32) * w
    sub_starts = jnp.clip(starts - base, 0, w).astype(starts.dtype)
    before = jnp.clip(base - starts[:-1], 0, starts[1:] - starts[:-1])
    return base, sub_starts, (context + before).astype(context.dtype)


def request_shard_blocks(gathered, starts, align):
    """The step's ``[T, k]`` blocks from every rank's ``[size, T / size, k]``
    request-shard selections (rank order): flat row ``t`` is row ``t - r * w``
    of rank ``r = t // w``. Rows past the live tokens get ``-1``.
    """
    size, rows, _ = gathered.shape
    w = request_shard_width(starts, rows, size, align)
    t = jnp.arange(size * rows, dtype=jnp.int32)
    rank = jnp.minimum(t // w, size - 1)
    offset = jnp.clip(t - rank * w, 0, rows - 1)
    blocks = gathered[rank, offset]
    return jnp.where((t < starts[-1])[:, None], blocks, -1).astype(jnp.int32)


# Indexer cost of one request segment of a shard, in rows: each 128-row query
# block of a segment costs about this many rows on top of its rows (StreamIdx
# at BKV 2048: ~22 us per block, ~0.45 us per row), all scaled by the keys the
# segment streams. Used only to choose a layout; the selection never depends
# on it.
_SEGMENT_BLOCK_ROWS = 48


@dataclasses.dataclass(frozen=True)
class BalancedShardPlan:
    """Row layout of ``balanced_token_shard_plan`` (int32 arrays).

    Short requests (verify / decode rows) go whole to one shard; every other
    row, padding included, fills the shards' remaining rows in step order
    ("long ranks"). ``count[s, i]`` / ``offset[s, i]``: rows of request ``i``
    in shard ``s`` and the first one's offset in the request; ``prefix[s, i]``:
    shard ``s`` rows of the requests before ``i``; ``fill[s]``: first long rank
    of shard ``s``; ``long_begin`` ``[R + 1]``: each request's first long rank
    (the padding's last); ``short_rows``: rows of all short requests.
    """

    width: int
    short: jax.Array
    shard_of: jax.Array
    count: jax.Array
    offset: jax.Array
    prefix: jax.Array
    fill: jax.Array
    long_begin: jax.Array
    short_rows: jax.Array


jax.tree_util.register_dataclass(
    BalancedShardPlan,
    data_fields=[
        "short",
        "shard_of",
        "count",
        "offset",
        "prefix",
        "fill",
        "long_begin",
        "short_rows",
    ],
    meta_fields=["width"],
)


def _shard_plan(short, shard_of, starts, width, size):
    """``BalancedShardPlan`` for given short requests and their shards, and
    whether every shard's short rows fit in ``width``."""
    starts = starts.astype(jnp.int32)
    n = starts[1:] - starts[:-1]
    short_n = jnp.where(short, n, 0)
    load = (
        jnp.zeros((size,), jnp.int32)
        .at[jnp.where(short, shard_of, size)]
        .add(short_n, mode="drop")
    )
    zero = jnp.zeros((1,), jnp.int32)
    fill = jnp.concatenate([zero, jnp.cumsum(width - load).astype(jnp.int32)])
    short_before = jnp.concatenate([zero, jnp.cumsum(short_n).astype(jnp.int32)])
    long_begin = starts - short_before
    first = long_begin[None, :-1]
    lo = jnp.clip(first, fill[:-1, None], fill[1:, None])
    hi = jnp.clip(first + n[None], fill[:-1, None], fill[1:, None])
    mine = short[None] & (shard_of[None] == jnp.arange(size)[:, None])
    count = jnp.where(short[None], jnp.where(mine, n[None], 0), hi - lo)
    offset = jnp.where(short[None], 0, jnp.clip(lo - first, 0, n[None]))
    prefix = jnp.concatenate(
        [jnp.zeros((size, 1), jnp.int32), jnp.cumsum(count, axis=1).astype(jnp.int32)],
        axis=1,
    )
    plan = BalancedShardPlan(
        width,
        short,
        shard_of,
        count.astype(jnp.int32),
        offset.astype(jnp.int32),
        prefix,
        fill,
        long_begin,
        short_before[-1],
    )
    return plan, jnp.all(load <= width)


def _plan_cost(plan, context):
    """Modelled indexer time of each shard (arbitrary units)."""
    rows = plan.count.astype(jnp.float32)
    blocks = jnp.ceil(rows / 128.0)
    keys = context[None].astype(jnp.float32) + plan.offset.astype(jnp.float32) + rows
    cost = (_SEGMENT_BLOCK_ROWS * blocks + rows) * keys
    return jnp.sum(jnp.where(rows > 0, cost, 0.0), axis=1)


def balanced_token_shard_plan(starts, context, tokens, size):
    """The rank-balanced token shard layout of a step, or the contiguous one.

    ``token_shard_step`` gives shard ``s`` rows ``[s * W, (s + 1) * W)``; the
    runner orders decode / verify requests first, so shard 0 indexes every
    verify request (one query block each) while the other shards index only
    prefill rows, and every rank waits for shard 0 at the selection
    all-gather. Here each short request (at most ``min(127, W // 8)`` rows)
    goes whole to one shard, round-robin from the longest context, and the
    other rows fill each shard to ``W`` rows in step order. Every row keeps
    its request, causal length and keys, so its selection is unchanged. Falls
    back to the contiguous layout (``token_shard_step``'s) when the short
    requests do not fit or the modelled slowest shard is not faster.
    """
    width = tokens // size
    starts = starts.astype(jnp.int32)
    n = starts[1:] - starts[:-1]
    slots = len(n)
    threshold = max(1, min(127, width // 8))
    short = (n > 0) & (n <= threshold)
    ctx = context.astype(jnp.int32)
    index = jnp.arange(slots)
    ahead = short[None, :] & (
        (ctx[None, :] > ctx[:, None])
        | ((ctx[None, :] == ctx[:, None]) & (index[None, :] < index[:, None]))
    )
    shard_of = (jnp.sum(ahead, axis=1) % size).astype(jnp.int32)
    balanced, fits = _shard_plan(short, shard_of, starts, width, size)
    contiguous, _ = _shard_plan(jnp.zeros_like(short), shard_of, starts, width, size)
    use = fits & (
        jnp.max(_plan_cost(balanced, ctx)) < jnp.max(_plan_cost(contiguous, ctx))
    )
    return jax.tree_util.tree_map(
        lambda a, b: jnp.where(use, a, b), balanced, contiguous
    )


def balanced_shard_rows(plan, starts, context, shard_index):
    """Shard ``shard_index`` (int32 ``[1]``) of ``plan``: ``(rows, sub_starts,
    sub_context)``, its ``W`` step rows in step order and their ragged batch
    (each request's rows in the shard see the keys they see in the step)."""
    s = shard_index.reshape(()).astype(jnp.int32)
    starts = starts.astype(jnp.int32)
    slots = plan.count.shape[1]
    prefix, offset = plan.prefix[s], plan.offset[s]
    p = jnp.arange(plan.width, dtype=jnp.int32)
    req = jnp.sum(prefix[None, 1:] <= p[:, None], axis=1)
    safe = jnp.minimum(req, slots - 1)
    row = starts[safe] + offset[safe] + (p - prefix[safe])
    pad_rank = jnp.maximum(plan.fill[s], plan.long_begin[-1]) + (p - prefix[-1])
    rows = jnp.where(req < slots, row, pad_rank + plan.short_rows)
    return rows.astype(jnp.int32), prefix, (context + offset).astype(context.dtype)


def balanced_shard_positions(plan, starts, tokens):
    """``[tokens]``: each step row's index in the rank-major concatenation of
    ``plan``'s shards."""
    starts = starts.astype(jnp.int32)
    slots = len(starts) - 1
    t = jnp.arange(tokens, dtype=jnp.int32)
    req = jnp.sum(starts[None, 1:] <= t[:, None], axis=1)  # slots: padding
    safe = jnp.minimum(req, slots - 1)
    short = (req < slots) & plan.short[safe]
    rank = t - (starts[req] - plan.long_begin[req])
    size = len(plan.fill) - 1
    shard = jnp.sum(plan.fill[None, 1:size] <= rank[:, None], axis=1)
    shard = jnp.where(short, plan.shard_of[safe], shard)
    within = jnp.where(
        short,
        t - starts[safe],
        rank - jnp.maximum(plan.long_begin[req], plan.fill[shard]),
    )
    return (shard * plan.width + plan.prefix[shard, req] + within).astype(jnp.int32)


def token_shard_unpermute(
    gathered: jax.Array, starts: jax.Array, context: jax.Array, size: int
) -> jax.Array:
    """Step-ordered rows of the rank-major all-gather of the balanced shards
    (VLLM_TPU_QSA_INDEXER_BALANCED_SHARD)."""
    tokens = gathered.shape[0]
    _balanced_logger().warning(
        "QSA indexer: rank-balanced token shard active "
        "(VLLM_TPU_QSA_INDEXER_BALANCED_SHARD, %d tokens, TP %d, %d slots)",
        tokens,
        size,
        len(context),
    )
    plan = balanced_token_shard_plan(starts, context, tokens, size)
    return gathered[balanced_shard_positions(plan, starts, tokens)]


@functools.cache
def _balanced_logger():
    from vllm_torchtpu.logger import init_logger

    return init_logger(__name__)


def token_shard_selection(
    select,
    iq,
    lengths,
    req,
    starts,
    context,
    max_query_len,
    token_shard,
    *,
    balanced: bool = False,
):
    """``select``'s rows of token shard ``token_shard=(index, size)`` of a step.

    ``select(query, lengths=, req=, starts=, context=, max_query_len=)`` is the
    indexer over a ragged request batch. Shards wider than the request slots
    take the ragged prefill indexer on the shard, as the replicated shard
    does. Narrower shards take the decode indexer, which selects a request's
    rows exactly only when the shard holds the whole request: a step in which
    any request crosses a shard boundary indexes the whole step instead and
    keeps the shard's rows.
    """
    index, size = token_shard
    width = len(iq) // size
    if balanced and width > len(context) and width * size == len(iq):
        plan = balanced_token_shard_plan(starts, context, len(iq), size)
        shard_rows, sub_starts, sub_context = balanced_shard_rows(
            plan, starts, context, index
        )
        return select(
            iq[shard_rows],
            lengths=lengths[shard_rows],
            req=req[shard_rows],
            starts=sub_starts,
            context=sub_context,
            max_query_len=1,
        )
    base, sub_starts, sub_context = token_shard_step(starts, context, index, width)

    def own(x):
        return jax.lax.dynamic_slice_in_dim(x, base, width)

    def sharded(_):
        return select(
            own(iq),
            lengths=own(lengths),
            req=own(req),
            starts=sub_starts,
            context=sub_context,
            max_query_len=1,
        )

    if width > len(context):
        return sharded(None)

    def whole(_):
        out = select(
            iq,
            lengths=lengths,
            req=req,
            starts=starts,
            context=context,
            max_query_len=max_query_len,
        )
        return jax.tree_util.tree_map(own, out)

    return jax.lax.cond(requests_within_shards(starts, width), sharded, whole, None)


def requests_within_shards(starts, width):
    """Whether every nonempty request's rows lie in one ``width``-row shard."""
    begins, ends = starts[:-1], starts[1:]
    live = ends > begins
    return jnp.all(~live | (begins // width == (ends - 1) // width))


# Indexer cost of one request segment of a shard, in rows: each 128-row query
# block of a segment costs about this many rows on top of its rows (StreamIdx
# at BKV 2048: ~22 us per block, ~0.45 us per row), all scaled by the keys the
# segment streams. Used only to choose a layout; the selection never depends
# on it.
def _compressed_expansion(logical_pages: int, physical_pages: int, slot: int):
    """StreamIndex ``table_expansion`` for a compressed block table (see
    ``compressed_kernel_pages``): kernel page ``k`` of column ``c`` is
    ``c * stride + offset + k % logical_pages``."""
    if slot < 0:
        # `logical_pages` here is the entry's (merged_span pages of keys).
        base = logical_pages // merged_span(slot)
        return (logical_pages, logical_pages, compressed_region(slot) * base)
    return (logical_pages, physical_pages, slot * logical_pages)


def compressed_kernel_pages(
    pages: jax.Array, pool: jax.Array, slot: int = 0, ratio: int = 4
) -> jax.Array:
    """Flat kernel-page ids of compressed block-table columns `pages`.

    Each column (a pool block of `pool.shape[1]` tokens) holds `pool.shape[1] // 128`
    kernel pages of `128 // ratio` compressed keys for this layer, at `slot` times that
    within the block's physical pages: column `c` ->
    `c * physical_pages + slot * logical_pages + j` (merged keys, `slot` < 0:
    `(c * merged_span(slot) + compressed_region(slot)) * logical_pages + j`). The
    one addressing of compressed keys, shared by the stock selection and the whole-step
    megakernel's page tables.
    """
    rows = 128 // ratio
    row_slot, _, _ = compressed_slot_layout(pool, slot, ratio)
    physical_pages = (
        math.prod(pool.shape[1:]) * pool.dtype.itemsize // (rows * pool.shape[-1] * 2)
    )
    logical_pages = pool.shape[1] // 128
    first = jnp.arange(logical_pages)
    if row_slot < 0:
        # Merged keys (``compressed_region``): entry ``c`` covers ``m`` columns,
        # kernel pages ``(m * c + region) * logical_pages + j``, j < m * logical_pages.
        m = merged_span(row_slot)
        first = jnp.arange(m * logical_pages)
        return (
            (pages[..., None] * m + compressed_region(row_slot)) * logical_pages + first
        ).reshape(-1)
    scaled = pages[..., None] * physical_pages
    if row_slot:
        first = first + row_slot * logical_pages
    return (scaled + first).reshape(-1)


def prefill_indexer_chunk(tokens: int) -> int | None:
    """Token chunk of the ragged prefill indexer, or None for one call.

    Default: 512 when it divides the step. VLLM_TPU_QSA_PREFILL_INDEXER_CHUNK
    overrides it with any multiple of 8 that divides the step.
    VLLM_TPU_QSA_PREFILL_INDEXER_SMALL_CHUNK applies its chunk only to steps of
    at most ``SMALL_INDEXER_STEP_TOKENS`` rows, whose top-k the default leaves
    exposed (one call, or two 512-row chunks).
    """
    override = envs.VLLM_TPU_QSA_PREFILL_INDEXER_CHUNK
    if override and override % 8 == 0 and tokens % override == 0:
        return override
    small = envs.VLLM_TPU_QSA_PREFILL_INDEXER_SMALL_CHUNK
    if (
        small
        and small % 8 == 0
        and tokens <= SMALL_INDEXER_STEP_TOKENS
        and small < tokens
        and tokens % small == 0
    ):
        return small
    return 512 if tokens % 512 == 0 else None


# Largest per-rank prefill indexer step VLLM_TPU_QSA_PREFILL_INDEXER_SMALL_CHUNK
# re-chunks (replicated 256/512/1024 buckets; SP 2K/4K/8K chunks per rank).
SMALL_INDEXER_STEP_TOKENS = 1024


# Largest expanded kernel-page table the ragged prefill indexer prefetches
# into SMEM (64 request slots at max_model_len 262144 fit; 96 do not).
PREFILL_PAGE_TABLE_SMEM_BYTES = 512 * 1024

_PREFILL_NO_COND_LOGGED: set[tuple[int, int | None, bool, int | None]] = set()
_IDXX_LOGGED: set = set()


def _log_idxx_once(key, msg, *args) -> None:
    if key in _IDXX_LOGGED:
        return
    _IDXX_LOGGED.add(key)
    from vllm_torchtpu.logger import init_logger

    init_logger(__name__).info(msg, *args)


def _log_prefill_no_cond(
    tokens: int, chunk: int | None, engaged: bool, group_base: int | None = None
) -> None:
    key = (tokens, chunk, engaged, group_base)
    if key in _PREFILL_NO_COND_LOGGED:
        return
    _PREFILL_NO_COND_LOGGED.add(key)
    from vllm_torchtpu.logger import init_logger

    init_logger(__name__).info(
        "QSA prefill indexer no-cond %s: tokens %d, chunk %s "
        "(VLLM_TPU_QSA_PREFILL_INDEXER_NO_COND) group base %s",
        "ENGAGED" if engaged else "NOT ENGAGED",
        tokens,
        chunk,
        group_base,
    )


def one_window_kv_block(tokens: int, kv_block: int, one_window: int, chunk_for) -> int:
    """``VLLM_TPU_QSA_DECODE_KV_BLOCK_ONE_WINDOW``: replace ``kv_block`` only
    when ``tokens`` stays within one shared-stream window for ``one_window``."""
    if not one_window or one_window == kv_block:
        return kv_block
    return one_window if tokens <= chunk_for(one_window) else kv_block


def select_blocks(
    query,
    pool,
    lengths,
    table,
    req,
    starts,
    context,
    *,
    ratio,
    block_topk,
    slot=0,
    max_query_len=1,
    shard=None,
    dcp=None,
    indexer_group_base=None,
    step_plan=None,
) -> Any:
    """Read BF16 key tiles directly from the carrier, without a cache conversion.

    ``dcp=(rank int32[1], D)`` (``VLLM_TPU_QSA_COMPRESSED_DCP``): ``table``
    entries cover ``D`` pool blocks and hold this rank's owned groups; score
    only those and return the local top-k as ``(vals f32 [T, k], pos int32
    [T, k])`` with global group ids (``dcp_select.EMPTY`` unfilled) for the
    pair merge (``dcp_select.merge_threshold``). Exclusive with ``shard``.

    ``indexer_group_base`` (``VLLM_TPU_QSA_PREFILL_INDEXER_NO_COND``): the
    layer's fixed scheduling-group range for the ragged prefill indexer.
    """
    if step_plan is not None and dcp is None:
        raise ValueError("step_plan covers the owned-group (dcp=) indexer")
    if dcp is None:
        return _select_blocks(
            query,
            pool,
            lengths,
            table,
            req,
            starts,
            context,
            ratio=ratio,
            block_topk=block_topk,
            slot=slot,
            max_query_len=max_query_len,
            shard=shard,
            **(
                {"indexer_group_base": indexer_group_base}
                if indexer_group_base is not None
                else {}
            ),
        )
    if shard is not None:
        raise ValueError("select_blocks: shard= and dcp= are exclusive")
    out = _select_blocks(
        query,
        pool,
        lengths,
        table,
        req,
        starts,
        context,
        ratio=ratio,
        block_topk=block_topk,
        slot=slot,
        max_query_len=max_query_len,
        dcp=dcp,
        **({"step_plan": step_plan} if step_plan is not None else {}),
    )
    if step_plan is not None and step_plan.record:
        return None
    return jax.lax.bitcast_convert_type(out[..., 0], jnp.float32), out[..., 1]


def _select_blocks(
    query,
    pool,
    lengths,
    table,
    req,
    starts,
    context,
    *,
    ratio,
    block_topk,
    slot=0,
    max_query_len=1,
    shard=None,
    dcp=None,
    indexer_group_base=None,
    step_plan=None,
) -> Any:
    """``select_blocks``; under ``dcp`` the local top-k as int32 [T, k, 2]
    (score bits, global group id).

    ``max_query_len`` routes as in ``qsa_attention``: steps with at most that
    many tokens per request row use the per-token decode indexer.

    ``slot`` selects this layer's kernel pages in a packed page, as in
    ``write_compressed``.

    ``shard=(rank, size)`` scores only this rank's interleaved 1/size of every
    request's compressed keys (``_shard_pages``) and returns merge candidates
    ``[tokens, block_topk, 2]`` for ``merge_candidates`` instead of blocks.
    """
    if step_plan is not None and not (
        dcp is not None
        and shard is None
        and len(query) <= len(context) * max_query_len
        and envs.VLLM_TPU_QSA_DECODE_QUERY_BLOCK
    ):
        raise ValueError(
            "step_plan covers the owned-group shared-stream decode indexer "
            "(VLLM_TPU_QSA_DECODE_QUERY_BLOCK) on a decode/verify step"
        )
    width = pool.shape[-1]
    rows = 128 // ratio
    packing = 4 if pool.dtype == jnp.float8_e4m3fn else 2
    row_slot, lane_offset, lane_width = compressed_slot_layout(
        pool, slot, ratio, key_width=query.shape[-1]
    )
    slice_lanes = lane_width < width or lane_offset != 0
    key_lanes = envs.VLLM_TPU_QSA_INDEXER_KEY_LANES
    if key_lanes and (key_lanes % 128 or not query.shape[-1] <= key_lanes <= width):
        raise ValueError(
            "VLLM_TPU_QSA_INDEXER_KEY_LANES must be 0 or a multiple of 128 between"
            f" the index query width ({query.shape[-1]}) and the key row width"
            f" ({width}), got {key_lanes}"
        )
    eff_key_lanes = (
        (min(key_lanes, lane_width) if key_lanes else lane_width)
        if slice_lanes
        else key_lanes
    )
    if (
        envs.VLLM_TPU_QSA_PREFILL_INDEXER_AUTO_KEY_LANES
        and not eff_key_lanes
        and not slice_lanes
        and query.shape[-1] < width
        and query.shape[-1] % 128 == 0
    ):
        eff_key_lanes = query.shape[-1]
    eff_lane_offset = lane_offset if slice_lanes else 0
    decode_width = eff_key_lanes or width
    prefill_width = eff_key_lanes or width
    if (
        eff_key_lanes
        and (eff_key_lanes < width or eff_lane_offset)
        and len(query) <= len(context) * max_query_len
    ):
        _log_idxx_once(
            ("key_lanes", eff_key_lanes, eff_lane_offset, len(query)),
            "QSA INDEXER_KEY_LANES engaged: decode indexer copies lanes [%d, %d) "
            "of %d per key row (rows %d, DCP %s)",
            eff_lane_offset,
            eff_lane_offset + eff_key_lanes,
            width,
            len(query),
            dcp is not None,
        )
    physical_pages = (
        math.prod(pool.shape[1:]) * pool.dtype.itemsize // (rows * width * 2)
    )
    logical_pages = pool.shape[1] // 128
    cache = pool.reshape(-1, rows // 2, packing, width)
    assert row_slot <= 0 or (row_slot + 1) * logical_pages <= physical_pages, (
        "packed compressed-key slot exceeds its pool page"
    )
    if row_slot < 0:
        # Merged keys: one table entry expands to merged_span pages of keys.
        logical_pages *= merged_span(row_slot)

    def expand_pages(pages):
        return compressed_kernel_pages(pages, pool, row_slot, ratio)

    def topk(
        q,
        weights,
        cache,
        seq_lens,
        pages,
        cu,
        distribution,
        dcp_bounded_copy=False,
        **kw,
    ):
        """``pages``: [seqs, kernel pages per seq]."""
        if dcp is not None:
            kw.pop("topk_backend", None)
            return _dcp_topk(
                q,
                weights,
                cache,
                seq_lens,
                pages,
                cu,
                distribution,
                dcp=dcp,
                block_tokens=pool.shape[1],
                bounded_copy=dcp_bounded_copy,
                **kw,
            )
        if shard is None:
            return streamindex_topk(
                q, weights, cache, seq_lens, pages.reshape(-1), cu, distribution, **kw
            )
        return _sharded_topk(
            q,
            weights,
            cache,
            seq_lens,
            pages,
            cu,
            distribution,
            shard=shard,
            rows=rows,
            **kw,
        )

    def select_chunk(q, lens, pages):
        batch = len(q)
        expanded = expand_pages(pages).reshape(batch, -1)
        index_query = (
            jnp.pad(q, ((0, 0), (0, 0), (0, decode_width - q.shape[-1])))
            if pool.dtype == jnp.bfloat16
            else q
        )
        return topk(
            index_query,
            jnp.full(q.shape[:2], q.shape[-1] ** -0.5, jnp.float32),
            cache,
            lens,
            expanded,
            jnp.arange(batch + 1, dtype=jnp.int32),
            jnp.full((3,), batch, jnp.int32),
            k=block_topk,
            compression_ratio=ratio,
            num_kv_pages_per_block=256 // rows,
            num_queries_per_block=1,
            decode_req_batch_size=8 if batch >= 8 else 4,
            enable_early_exit=True,
            components=qsa_indexing(
                key_lanes=eff_key_lanes, key_lane_offset=eff_lane_offset
            ),
        )

    if len(query) > len(context) * max_query_len:
        # Present prefill as its native ragged request batch. The previous path
        # treated every query as a one-token decode sequence, so every row
        # reloaded the same KV history and ran an M=1 score matmul. BQ128 reuses
        # each KV tile across neighboring queries; chunking overlaps chunk g's
        # SparseCore top-k with chunk g+1's TensorCore scoring.
        query_lens = starts[1:] - starts[:-1]
        num_seqs = jnp.max(
            jnp.where(query_lens > 0, jnp.arange(len(context), dtype=jnp.int32) + 1, 0)
        )
        num_decodes = decode_prefix(starts)
        seq_lens = context + query_lens
        chunk_tokens = prefill_indexer_chunk(len(query))
        prefill_bkv = envs.VLLM_TPU_QSA_PREFILL_INDEXER_BKV
        prefill_bq = envs.VLLM_TPU_QSA_PREFILL_INDEXER_BQ
        tuned = shape_tuned.indexer_prefill_tiles(len(query))
        if tuned is not None:
            # VLLM_TPU_SHAPE_TUNED: measured (BKV, BQ, chunk) by per-rank rows;
            # a chunk that does not divide the rows keeps the default chunking.
            prefill_bkv, prefill_bq, chunk = tuned
            if chunk and len(query) % chunk == 0:
                chunk_tokens = None if chunk == len(query) else chunk
        # The scalar-prefetched kernel-page table holds every request slot's
        # whole row (slots x max_model_len / 128 pages). Past the SMEM budget
        # (e.g. 96 slots at 262144 tokens: 768 KiB) hand StreamIndex the
        # pool-page table and let its KV reader expand each entry, as the
        # decode path's VLLM_TPU_QSA_DECODE_POOL_PAGE_TABLE does.
        expansion = (1, 1, 0)
        pages = table
        if (
            dcp is None
            and len(table) * table.shape[1] * logical_pages * 4
            > PREFILL_PAGE_TABLE_SMEM_BYTES
        ):
            expansion = _compressed_expansion(logical_pages, physical_pages, row_slot)
        else:
            pages = expand_pages(table).reshape(len(table), -1)
        no_cond = (
            envs.VLLM_TPU_QSA_PREFILL_INDEXER_NO_COND
            and shard is None
            and dcp is None
            and indexer_group_base is not None
        )
        if envs.VLLM_TPU_QSA_PREFILL_INDEXER_NO_COND:
            _log_prefill_no_cond(len(query), chunk_tokens, no_cond, indexer_group_base)
        prefill_strided = bool(
            envs.VLLM_TPU_QSA_PREFILL_INDEXER_STRIDED_128
            and eff_key_lanes == 128
            and query.shape[-1] == 128
            and eff_lane_offset == 0
        )
        short_bq = envs.VLLM_TPU_QSA_PREFILL_INDEXER_SHORT_BQ
        short_kw = {}
        if short_bq > 0:
            if short_bq % 4 != 0:
                raise ValueError(
                    "VLLM_TPU_QSA_PREFILL_INDEXER_SHORT_BQ must be a positive "
                    f"multiple of 4, got {short_bq}"
                )
            short_bkv = max(prefill_bkv, 2048)
            short_end = jnp.minimum(
                num_seqs,
                jnp.maximum(
                    num_decodes,
                    short_request_prefix_count(starts, max_request_tokens=short_bq),
                ),
            )
            short_kw = {
                "short_seq_end": short_end,
                "short_num_queries_per_block": short_bq,
                "short_num_kv_pages_per_block": short_bkv // rows,
                "short_components": qsa_indexing(
                    ratio - 1,
                    per_token_scores=True,
                    table_expansion=expansion,
                    coalesce_entries=envs.VLLM_TPU_QSA_DECODE_POOL_PAGE_DMA,
                    strided_keys=prefill_strided,
                    dense_step=envs.VLLM_TPU_QSA_INDEXER_DENSE_STEP,
                    tail_skip=envs.VLLM_TPU_QSA_INDEXER_TAIL_SKIP,
                    key_lanes=eff_key_lanes,
                    key_lane_offset=eff_lane_offset,
                ),
            }
        return topk(
            jnp.pad(query, ((0, 0), (0, 0), (0, prefill_width - query.shape[-1]))),
            jnp.full(query.shape[:2], query.shape[-1] ** -0.5, jnp.float32),
            cache,
            seq_lens,
            pages,
            starts,
            jnp.asarray([num_decodes, num_decodes, num_seqs], dtype=jnp.int32),
            k=block_topk,
            compression_ratio=ratio,
            num_kv_pages_per_block=(prefill_bkv // rows,) * 3,
            num_queries_per_block=(1,) + (prefill_bq,) * 2,
            decode_req_batch_size=8,
            enable_early_exit=not no_cond,
            **(
                {"early_exit_select": True, "scheduling_group_base": indexer_group_base}
                if no_cond
                else {}
            ),
            chunk_tokens=chunk_tokens,
            components=(
                qsa_indexing(
                    ratio - 1,
                    table_expansion=expansion,
                    coalesce_entries=envs.VLLM_TPU_QSA_DECODE_POOL_PAGE_DMA,
                    strided_keys=prefill_strided,
                    tail_skip=envs.VLLM_TPU_QSA_INDEXER_TAIL_SKIP,
                    key_lanes=eff_key_lanes,
                    key_lane_offset=eff_lane_offset,
                )
                if envs.VLLM_TPU_QSA_PREFILL_INDEXER_DMA_OPTS
                else qsa_indexing(
                    ratio - 1,
                    table_expansion=expansion,
                    strided_keys=prefill_strided,
                    key_lanes=eff_key_lanes,
                    key_lane_offset=eff_lane_offset,
                )
            ),
            tile_aligned_scores=(
                envs.VLLM_TPU_QSA_INDEXER_TILE_ALIGNED_SCORES
                if envs.VLLM_TPU_QSA_PREFILL_INDEXER_DMA_OPTS
                else False
            ),
            **short_kw,
            # VLLM_TPU_QSA_PREFILL_SC_BOUNDED_COPY: as the decode flag, for
            # the prefill chunks' rows (short contexts early in a prompt).
            **(
                {"topk_backend": SparseCoreTopK(bounded_copy=True)}
                if _OPTIONS["VLLM_TPU_QSA_PREFILL_SC_BOUNDED_COPY"]
                and shard is None
                and dcp is None
                else {}
            ),
        )

    pages_per_query = table.shape[1] * logical_pages
    if shard is not None:
        pages_per_query = -(-pages_per_query // shard[1])
    chunk_size = min(len(query), decode_query_chunk_size(pages_per_query))
    query_block = envs.VLLM_TPU_QSA_DECODE_QUERY_BLOCK
    tuned = shape_tuned.indexer_decode_tiles(len(query)) if query_block else None
    if query_block:
        kv_block = envs.VLLM_TPU_QSA_DECODE_KV_BLOCK
        if tuned is not None:
            # VLLM_TPU_SHAPE_TUNED: measured (KV block, query block) by rows.
            kv_block, query_block = tuned
        # The larger single-token block only pays on steps whose requests
        # carry one token (MTP draft rows, plain decode). On verify steps the
        # one-token decode passes are empty and a larger block makes them
        # slower, so they keep the 256-key block.
        decode_kv_block = (
            _OPTIONS["VLLM_TPU_QSA_DECODE_SINGLE_KV_BLOCK"]
            if len(query) <= len(context)
            else 256
        )
        one_window = envs.VLLM_TPU_QSA_DECODE_KV_BLOCK_ONE_WINDOW
        for name, block in (
            ("VLLM_TPU_QSA_DECODE_KV_BLOCK", kv_block),
            ("VLLM_TPU_QSA_DECODE_SINGLE_KV_BLOCK", decode_kv_block),
        ) + (
            (("VLLM_TPU_QSA_DECODE_KV_BLOCK_ONE_WINDOW", one_window),)
            if one_window
            else ()
        ):
            if block < rows or block % 128 or block % rows:
                raise ValueError(
                    f"{name} must be a positive multiple of 128 "
                    f"and of {rows} compressed keys per page, got {block}"
                )
        pool_table = shard is None and (
            envs.VLLM_TPU_QSA_DCP_POOL_PAGE_TABLE
            if dcp is not None
            else _OPTIONS["VLLM_TPU_QSA_DECODE_POOL_PAGE_TABLE"]
        )
        if one_window:

            def window_for(block):
                widest = max(256, block, decode_kv_block)
                if shard is not None or dcp is not None:
                    return decode_query_chunk_size(pages_per_query + widest // rows)
                if pool_table:
                    return decode_query_chunk_size(
                        table.shape[1] + -(-widest // (rows * logical_pages))
                    )
                return decode_query_chunk_size(pages_per_query)

            kv_block = one_window_kv_block(len(query), kv_block, one_window, window_for)
        mixed_only = _OPTIONS["VLLM_TPU_QSA_INDEXER_MIXED_ONLY"]
        if shard is not None or dcp is not None:
            # Room for the local table padded to the widest KV block.
            pages_per_query += max(256, kv_block, decode_kv_block) // rows
            chunk_size = min(len(query), decode_query_chunk_size(pages_per_query))
        expansion = (1, 1, 0)
        if pool_table:
            # Same headroom as the sharded table, in pool pages.
            pool_pages = table.shape[1] + -(
                -max(256, kv_block, decode_kv_block) // (rows * logical_pages)
            )
            chunk_size = min(len(query), decode_query_chunk_size(pool_pages))
            expansion = _compressed_expansion(logical_pages, physical_pages, row_slot)
        # VLLM_TPU_QSA_INDEXER_SC_BOUNDED_COPY: the score rows are sized for
        # max_model_len; select from each row's live prefix only instead of
        # copying the whole row to the SparseCore.
        bounded = (
            _OPTIONS["VLLM_TPU_QSA_INDEXER_SC_BOUNDED_COPY"]
            and shard is None
            and dcp is None
        )

        def score_window(q, seq_lens, pages, cu, distribution):
            backend = (
                {"topk_backend": SparseCoreTopK(bounded_copy=True)} if bounded else {}
            )
            return topk(
                jnp.pad(q, ((0, 0), (0, 0), (0, decode_width - q.shape[-1])))
                if pool.dtype == jnp.bfloat16
                else q,
                jnp.full(q.shape[:2], q.shape[-1] ** -0.5, jnp.float32),
                cache,
                seq_lens,
                pages if pool_table else expand_pages(pages).reshape(len(pages), -1),
                cu,
                # VLLM_TPU_QSA_INDEXER_MIXED_ONLY: every sequence through the
                # mixed pass. With per-token scores it scores a 1-token request
                # exactly as the decode passes do, and the two decode launches
                # are empty on verify steps.
                distribution.at[:2].set(0) if mixed_only else distribution,
                k=block_topk,
                compression_ratio=ratio,
                num_kv_pages_per_block=(decode_kv_block // rows,)
                + (kv_block // rows,) * 2,
                num_queries_per_block=(1, query_block, query_block),
                decode_req_batch_size=8 if len(q) >= 8 else 4,
                enable_early_exit=not envs.VLLM_TPU_QSA_DECODE_NO_EARLY_EXIT,
                components=qsa_indexing(
                    ratio - 1,
                    per_token_scores=True,
                    table_expansion=expansion,
                    # VLLM_TPU_QSA_DECODE_POOL_PAGE_DMA: one DMA per pool
                    # page when the KV block holds whole pool pages (e.g.
                    # VLLM_TPU_QSA_DECODE_KV_BLOCK=3328 = 8 x 13 x 32 keys).
                    coalesce_entries=_OPTIONS["VLLM_TPU_QSA_DECODE_POOL_PAGE_DMA"],
                    key_lanes=eff_key_lanes,
                    dense_step=envs.VLLM_TPU_QSA_INDEXER_DENSE_STEP,
                    tail_skip=envs.VLLM_TPU_QSA_INDEXER_TAIL_SKIP,
                    key_lane_offset=eff_lane_offset,
                ),
                decode_passes=not mixed_only,
                hoist_step_metadata=_OPTIONS["VLLM_TPU_QSA_INDEXER_HOIST_META"],
                tile_aligned_scores=_OPTIONS[
                    "VLLM_TPU_QSA_INDEXER_TILE_ALIGNED_SCORES"
                ],
                **backend,
                **(
                    {"dcp_bounded_copy": True}
                    if dcp is not None and envs.VLLM_TPU_QSA_DCP_SC_BOUNDED_COPY
                    else {}
                ),
                **({"step_plan": step_plan} if step_plan is not None else {}),
            )

        return _select_shared_stream(
            query,
            starts,
            context,
            table,
            chunk_size=chunk_size,
            score=score_window,
            **({"step_plan": step_plan} if step_plan is not None else {}),
        )
    if shard is not None or dcp is not None:
        pages_per_query += 256 // rows
        chunk_size = min(len(query), decode_query_chunk_size(pages_per_query))
    if len(query) <= chunk_size:
        return select_chunk(query, lengths, table[req])

    padding = (-len(query)) % chunk_size
    q = jnp.pad(query, ((0, padding),) + ((0, 0),) * (query.ndim - 1))
    lens = jnp.pad(lengths, (0, padding))
    request_ids = jnp.pad(req, (0, padding))
    chunks = (
        q.reshape(-1, chunk_size, *q.shape[1:]),
        lens.reshape(-1, chunk_size),
        request_ids.reshape(-1, chunk_size),
    )
    _, selected = jax.lax.scan(
        lambda carry, inputs: (
            carry,
            select_chunk(inputs[0], inputs[1], table[inputs[2]]),
        ),
        None,
        chunks,
    )
    return selected.reshape(-1, *selected.shape[2:])[: len(query)]


# (tokens, request slots, main slot, decision) already logged by _log_fused_kv_write.
_FUSED_KV_WRITE_LOGGED: set = set()


def _log_fused_kv_write(
    tokens: int, slots: int, main_slot: int, decode_rows: int, fused: bool
) -> None:
    """One INFO line per distinct traced shape / decision when
    VLLM_TPU_QSA_FUSED_KV_WRITE is set."""
    key = (tokens, slots, main_slot, fused)
    if key in _FUSED_KV_WRITE_LOGGED:
        return
    _FUSED_KV_WRITE_LOGGED.add(key)
    from vllm_torchtpu.logger import init_logger

    init_logger(__name__).info(
        "QSA fused KV write %s: tokens %d, request slots %d, main slot %d "
        "(decode-sized up to %d tokens; VLLM_TPU_QSA_FUSED_KV_WRITE)",
        "ENGAGED" if fused else "NOT ENGAGED",
        tokens,
        slots,
        main_slot,
        decode_rows,
    )


def _token_fields(count, starts, context, num_slots, page_rows, dcp):
    """``qsa_cache_writes``' table-free token metadata: ``(active, slots, req,
    logical, valid, main_valid, main_rows)`` (the step plan's ``tokmeta`` site)."""
    active = starts[1:] > starts[:-1]
    slots = jnp.where(active, jnp.arange(num_slots, dtype=jnp.int32), -1)
    req, logical, valid = _token_metadata(count, starts, context, slots)
    main_valid = valid
    main_rows = logical
    if dcp is not None:
        from .qsa_rpa import dcp_interleave, dcp_owner_row

        rank, size = dcp[0], dcp[1]
        owner, row = dcp_owner_row(
            logical, page_rows, size, dcp_interleave(dcp, page_rows)
        )
        main_valid = valid & (owner == rank.reshape(()).astype(owner.dtype))
        main_rows = row
    return active, slots, req, logical, valid, main_valid, main_rows


def _plan_lengths(valid, logical):
    """Each token's causal length (the step plan's ``lengths`` site)."""
    return jnp.where(valid, logical + 1, 0).astype(jnp.int32)


def _shard_fields(starts, context, index, width, lengths, req):
    """The row shard's layout and its rows' lengths / requests (the step plan's
    ``shard`` site; ``_pooled_qsa`` row-shard branch)."""
    base, sub_starts, sub_context = token_shard_step(starts, context, index, width)
    own_lengths = jax.lax.dynamic_slice_in_dim(lengths, base, width)
    own_req = jax.lax.dynamic_slice_in_dim(req, base, width)
    return base, sub_starts, sub_context, own_lengths, own_req


def qsa_cache_writes(
    pool: jax.Array,
    k: jax.Array,
    v: jax.Array,
    raw: jax.Array,
    positions: jax.Array,
    nik: jax.Array,
    trig: jax.Array,
    starts: jax.Array,
    context: jax.Array,
    ring_ids: jax.Array,
    main_table: jax.Array,
    compressed_table: jax.Array,
    *,
    compress_ratio: int,
    norm_eps: float,
    rotary_dim: int,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    compressed_slot: int = 0,
    main_slot: int = -1,
    max_query_len: int = 1,
    dcp: tuple | None = None,
    compressed_dcp: tuple[jax.Array, int] | None = None,
    write_indexer: bool = True,
    main_write: bool = True,
    indexer_writes: bool | None = None,
    index_state: bool = True,
    step_plan=None,
) -> tuple:
    """One QSA layer's cache writes for a step's tokens: main K/V, the completed groups'
    compressed keys, ring rows and tags. Returns ``(pool, req, logical, valid)``.

    ``write_indexer=False`` / ``indexer_writes=False``: main K/V only.

    ``main_write=False`` (separate writers only) leaves the main K/V out and returns
    ``(pool, req, logical, valid, write)``, where ``write(pool)`` stores them: the
    indexer never reads main K/V, so the caller can run it beside the selection.

    ``dcp=(rank, size[, interleave])`` (VLLM_TPU_QSA_MAIN_KV_DCP; ``rank`` int32
    ``[1]``):
    a main-KV block-table entry covers ``size`` physical pages' worth of tokens and this
    rank stores only the rows it owns: token ``t`` at page
    ``main_table[req, t // (size * B)]``, row ``t % B``, owned iff
    ``(t // B) % size == rank`` (``B = pool.shape[1]``; or in ``interleave`` units under
    PCP). Compressed keys and rings stay replicated unless ``compressed_dcp``
    (VLLM_TPU_QSA_COMPRESSED_DCP, same rule): then each rank writes only its owned
    groups' compressed keys, at row ``t % B`` of page
    ``compressed_table[req, t // (size * B)]``. Rings stay replicated (every rank
    compresses).

    ``k`` / ``v`` are ``produce``'s normed+roped keys and values, ``raw`` its raw
    indexer
    keys; tables are the per-request rows (``ring_ids`` already column 0). Every token
    writes, verify drafts included (later steps overwrite rejected positions). Shared by
    ``_pooled_qsa`` and the Qwen3.8 whole-step megakernel's post-kernel scatter, so both
    leave the same cache bytes for the same inputs.
    """
    do_indexer = index_state and (
        write_indexer if indexer_writes is None else indexer_writes
    )
    # Native allocation supplies an owner for every nonempty query row;
    # padded/idle rows have empty query ranges. Keep lengths independent of
    # layer-specific page IDs so XLA can share RPA schedules across layers.
    active, slots, req, logical, valid, main_valid, main_rows = _plan_site(
        step_plan,
        "tokmeta",
        lambda: _token_fields(
            len(k), starts, context, len(ring_ids), pool.shape[1], dcp
        ),
    )
    span = pool.shape[1] if dcp is None else dcp[1] * pool.shape[1]
    page = jnp.where(main_valid, main_table[req, logical // span], len(pool))
    fp8 = pool.dtype == jnp.float8_e4m3fn
    rows_packed = pack_rows(k, v, fp8=fp8, k_scale=k_scale, v_scale=v_scale)
    slot_kw = {"slot": main_slot} if main_slot >= 0 else {}
    # Decode/verify-sized steps only; prefill keeps the bulk tile writers.
    fused = (
        envs.VLLM_TPU_QSA_FUSED_KV_WRITE
        and do_indexer
        and len(k) <= len(context) * max_query_len
        and fused_write_supported(
            pool, len(k), len(ring_ids), main_slot if main_slot >= 0 else None
        )
    )
    if envs.VLLM_TPU_QSA_FUSED_KV_WRITE and do_indexer:
        _log_fused_kv_write(
            len(k), len(ring_ids), main_slot, len(context) * max_query_len, bool(fused)
        )
    if fused and not main_write:
        raise ValueError("main_write=False needs the separate cache writers")

    fast_dcp_step = bool(envs.VLLM_TPU_QSA_FAST_DCP_STEP)
    eff_run_len = (
        len(k) // len(context)
        if (
            fast_dcp_step
            and not do_indexer
            and len(context) > 0
            and len(k) > len(context) * max_query_len
            and len(k) % len(context) == 0
        )
        else max_query_len
    )
    fast_main_dma = (
        (
            fast_dcp_step
            or (not do_indexer and bool(envs.VLLM_TPU_MTP_DRAFT_FAST_QSA))
        )
        and not fused
        and len(k) <= len(context) * eff_run_len
        and fused_write_supported(
            pool, len(k), len(ring_ids), main_slot if main_slot >= 0 else None
        )
    )

    def write_main(pool):
        if fast_main_dma:
            return lean_main_kv_write(
                pool,
                main_rows=main_slot_rows(rows_packed, main_slot)
                if main_slot > 0
                else rows_packed,
                main_page=page,
                main_offset=main_rows,
                main_valid=main_valid & (page >= 0) & (page < len(pool)),
                main_slot=main_slot if main_slot >= 0 else None,
                run_starts=starts[:-1],
                run_lengths=starts[1:] - starts[:-1],
                run_length=eff_run_len,
            )
        return write_main_cache(
            pool, rows_packed, page, main_rows, main_valid, **slot_kw
        )

    if not do_indexer:
        if not main_write:
            return pool, req, logical, valid, write_main
        return write_main(pool), req, logical, valid
    if not fused and main_write:
        pool = write_main(pool)
    ring_rows = math.ceil(compress_ratio / 8) * 8
    ring_elements = ring_rows * raw.shape[-1]
    # A RING_DMA_BATCH override keeps the ring reads on the batched reader.
    read_state = (
        read_ring_and_tags_concurrent
        if fused and not envs.VLLM_TPU_QSA_RING_DMA_BATCH
        else read_ring_and_tags
    )
    ring, tags = read_state(pool, ring_ids, ring_elements, ring_rows * 2)
    ring = ring.reshape(len(ring_ids), ring_rows, -1)
    tags = tags.reshape(len(ring_ids), ring_rows, 2)
    # The fused writer also takes the main-KV row as `offset % page`.
    main_logical = main_rows
    completed, complete, req, logical, ring, tags = _indexer_updates(
        raw,
        positions,
        ring,
        tags,
        nik,
        trig,
        starts,
        context,
        slots,
        compress_ratio,
        norm_eps,
        rotary_dim,
        # Request row r reads and writes ring row r (slots is r or -1).
        rows_are_slots=fused or _OPTIONS["VLLM_TPU_QSA_RING_SELECT"],
        **(
            {"prefill_rows": True}
            if glueb.prefill_step(len(k), len(ring_ids), max_query_len)
            else {}
        ),
        **(
            {"token_meta": (req, logical, valid), "step_plan": step_plan}
            if step_plan is not None
            else {}
        ),
    )
    ids = jnp.where(active, ring_ids, 0)
    if fused:
        pair, write, mask, values = compressed_pairs(
            pool,
            completed,
            complete,
            req,
            logical,
            starts,
            context,
            compressed_table,
            compress_ratio,
            compressed_slot,
            **({"dcp": compressed_dcp} if compressed_dcp is not None else {}),
            **({"step_plan": step_plan} if step_plan is not None else {}),
        )
        _, comp_lane_offset, comp_lane_width = compressed_slot_layout(
            pool,
            compressed_slot,
            compress_ratio,
            key_width=completed.shape[-1],
        )
        pool = fused_layer_write(
            pool,
            main_rows=main_slot_rows(rows_packed, main_slot)
            if main_slot > 0
            else rows_packed,
            main_page=page,
            main_offset=main_logical,
            main_valid=main_valid,
            main_slot=main_slot if main_slot >= 0 else None,
            comp_pair=pair,
            comp_write=write,
            comp_mask=mask,
            comp_values=values,
            ring=ring.reshape(len(ids), -1),
            tags=tags.reshape(len(ids), -1),
            # Stopgap: the served model hangs on its first warmup forward
            # when this kernel also writes the rings (it serves with any one
            # region on the separate writers; the kernel alone does not
            # hang). Keep the rings on write_ring_and_tags until the
            # interaction is understood.
            ring_ids=jnp.zeros_like(ids),
            run_starts=starts[:-1],
            run_lengths=starts[1:] - starts[:-1],
            run_length=max_query_len,
            comp_lane_offset=comp_lane_offset,
            comp_lane_width=comp_lane_width,
            **({"step_plan": step_plan} if step_plan is not None else {}),
        )
        pool = write_ring_and_tags(
            pool, ring.reshape(len(ids), -1), tags.reshape(len(ids), -1), ids
        )
    else:
        pool = write_compressed(
            pool,
            completed,
            complete,
            req,
            logical,
            starts,
            context,
            compressed_table,
            compress_ratio,
            compressed_slot,
            **({"dcp": compressed_dcp} if compressed_dcp is not None else {}),
            **(
                {"decode": True}
                if compressed_dcp is not None
                and len(k) <= len(context) * max_query_len
                and envs.VLLM_TPU_QSA_COMPRESSED_WRITE
                else {}
            ),
        )
        pool = write_ring_and_tags(
            pool, ring.reshape(len(ids), -1), tags.reshape(len(ids), -1), ids
        )
    if not main_write:
        return pool, req, logical, valid, write_main
    return pool, req, logical, valid


def _pooled_qsa(
    qgate: jax.Array,
    key: jax.Array,
    value: jax.Array,
    index_qk: jax.Array,
    nq: jax.Array,
    nk: jax.Array,
    niq: jax.Array,
    nik: jax.Array,
    positions: jax.Array,
    trig: jax.Array,
    pool: jax.Array,
    starts: jax.Array,
    context: jax.Array,
    ring_ids: jax.Array,
    main_table: jax.Array,
    compressed_table: jax.Array,
    compress_ratio: int,
    token_topk: int,
    norm_eps: float,
    rotary_dim: int,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    compressed_slot: int = 0,
    main_slot: int = -1,
    max_query_len: int = 1,
    rows: jax.Array | None = None,
    select_only: bool = False,
    shard: tuple[int, int] | None = None,
    token_shard: tuple[jax.Array, int] | None = None,
    shared: jax.Array | None = None,
    dcp: tuple | None = None,
    compressed_dcp: bool = False,
    request_shard: tuple[jax.Array, int] | None = None,
    write_indexer: bool = True,
    indexer_writes: bool | None = None,
    token_shard_decode: bool = False,
    indexer_group_base: int | None = None,
    index_state: bool = True,
    step_plan=None,
    q_already_picked: bool = False,
    skip_gate_out: bool = False,
    need_selected: bool = True,
) -> tuple[jax.Array, ...]:
    """One QSA layer over the unified pool.

    ``write_indexer=False`` / ``indexer_writes=False`` (with ``shared``):
    ``qsa_cache_writes`` writes main K/V only.

    ``compressed_dcp`` (VLLM_TPU_QSA_COMPRESSED_DCP, with ``dcp``): compressed
    keys are written and scored on their owner only. Without ``shared`` the
    layer stops after the indexer and returns ``(pool, q, gate, lengths, req,
    starts, vals, pos)``, this rank's local top-k for
    ``pooled_qsa_compressed_dcp_attend_step``.

    ``select_only``: stop after the indexer and return ``(pool, q, gate, pages,
    kv_lens)`` for an attention computed elsewhere (the Qwen3.8 segment
    megakernel): ``q`` / ``gate`` ``[T, heads, D]`` BF16 and the virtual
    micro-page ids / visible lengths of ``virtual_page_metadata``.

    ``main_slot`` >= 0 selects this layer's KV head pair in main KV pages
    shared by two layers (``pool_layout.pooled_cache_specs``); the default -1
    keeps the layer's whole-row pages.

    ``shard=(rank, size)`` stops after this rank's slice of the indexer and
    returns ``(pool, q, gate, lengths, req, starts, candidates)`` for
    ``pooled_qsa_shard_attend``; ``req`` then indexes the per-request main
    table rows and ``starts`` is the attended token layout.

    ``token_shard=(index, size)`` (``index`` int32 ``[1]``) runs the indexer
    on token rows ``[index * T / size, (index + 1) * T / size)`` only and
    returns the same tuple with that shard's ``[T / size, k]`` blocks in place
    of ``candidates``; all-gather them for ``pooled_qsa_shard_attend`` with
    ``merged``.

    ``token_shard_decode`` (VLLM_TPU_QSA_COMPRESSED_DCP_ROW_SHARD;
    ``compressed_dcp`` with ``token_shard`` only): the shard's rows keep the
    step's ``max_query_len`` routing (the decode / verify indexer) instead of
    the ragged prefill indexer.
    """
    do_indexer = index_state and (
        write_indexer if indexer_writes is None else indexer_writes
    )
    assert do_indexer or shared is not None, "the layer's own indexer reads its ring"
    # Keep the Runner's flat group tables at the Torch boundary. Static JAX
    # shapes reconstruct their per-request rows inside the operator.
    main_table = main_table.reshape(len(context), -1)
    compressed_table = compressed_table.reshape(len(context), -1)
    # Native BlockTable pads this one-block ring row to token alignment.
    # Only column zero owns storage; the remaining entries are padding.
    ring_ids = ring_ids.reshape(len(context), -1)[:, 0]
    fast_skip_idx = (
        not do_indexer
        and shared is not None
        and shard is None
        and token_shard is None
        and request_shard is None
        and bool(envs.VLLM_TPU_MTP_DRAFT_FAST_QSA)
    )
    fast_noidx_q = (not index_state or fast_skip_idx) and bool(
        envs.VLLM_TPU_MTP_DRAFT_FAST_QSA
    )
    q_only_noidx = False
    q_pre_picked = False
    if qgate.ndim == 4:
        if fast_noidx_q:
            # Rank-major Q-only [pair, T, H, D]: join ranks directly without
            # allocating/concatenating a zeros_like gate buffer (DCP attention
            # is ungated).
            qgate = jnp.moveaxis(qgate, 0, 1).reshape(
                qgate.shape[1], -1, qgate.shape[3]
            )
            q_only_noidx = True
        else:
            # With VLLM_TPU_QSA_DCP_Q_GATHER too: [pair, T, H, D] q heads only;
            # the DCP attention is ungated, so their gates are zeros.
            qgate = jnp.concatenate([qgate, jnp.zeros_like(qgate)], axis=-1)
            qgate = qgate.reshape(*qgate.shape[:2], -1)
    if not q_only_noidx and qgate.ndim == 3:
        # VLLM_TPU_QSA_DCP_QGATE_PAIR_MAJOR: the pair's q/gate rows arrive
        # rank-major ([pair, T, C], a dim-0 all-gather); join each token's
        # ranks here, where XLA fuses the transpose into its consumers.
        qgate = jnp.moveaxis(qgate, 0, 1).reshape(qgate.shape[1], -1)
    iq_pre_sharded = False
    if index_state and not fast_skip_idx:
        iq_shard = None
        fast_decode_iq_slice = (
            bool(envs.VLLM_TPU_QSA_DCP_FAST_VMEM)
            and compressed_dcp
            and token_shard is not None
            and token_shard_decode
            and rows is None
            and shared is None
            and (len(index_qk) % token_shard[1] == 0)
        )
        if fast_decode_iq_slice or (
            envs.VLLM_TPU_QSA_TOKEN_SHARD_IQ_SLICE
            and token_shard is not None
            and not token_shard_decode
            and not envs.VLLM_TPU_QSA_INDEXER_BALANCED_SHARD
            and rows is None
            and shared is None
            and (len(index_qk) % token_shard[1] == 0)
            and (len(index_qk) // token_shard[1]) > len(context)
        ):
            iq_width = len(index_qk) // token_shard[1]
            iq_base = token_shard[0].reshape(()).astype(jnp.int32) * iq_width
            iq_shard = (iq_base, iq_width)
            iq_pre_sharded = fast_decode_iq_slice
        q, k, v, gate, iq, raw = produce(
            qgate,
            key,
            value,
            index_qk,
            nq,
            nk,
            niq,
            positions,
            trig,
            norm_eps,
            rotary_dim,
            **(
                {"prefill_rows": True}
                if glueb.prefill_step(len(qgate), len(context), max_query_len)
                else {}
            ),
            iq_shard=iq_shard,
            need_gate=not (skip_gate_out and compressed_dcp and shared is None),
        )
    else:
        assert shared is not None and shard is None and token_shard is None, (
            "index_state=False attends another layer's selection (shared) only"
        )
        q_pre_picked = (
            (q_already_picked or fast_noidx_q)
            and rows is not None
            and len(rows) <= len(context)
        )
        q_in = qgate
        q_pos = None
        if q_pre_picked:
            assert not q_already_picked or len(qgate) == len(rows)
            picked_q = jnp.clip(rows, 0, len(key) - 1)
            if not q_already_picked and len(qgate) == len(key):
                q_in = qgate[picked_q]
            q_pos = positions[picked_q]
        q, k, v, gate = produce_main(
            q_in,
            key,
            value,
            nq,
            nk,
            positions,
            trig,
            norm_eps,
            rotary_dim,
            q_positions=q_pos,
            q_only=q_only_noidx,
        )
        iq = raw = None
    pool, req, logical, valid = qsa_cache_writes(
        pool,
        k,
        v,
        raw,
        positions,
        nik,
        trig,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        compress_ratio=compress_ratio,
        norm_eps=norm_eps,
        rotary_dim=rotary_dim,
        k_scale=k_scale,
        v_scale=v_scale,
        compressed_slot=compressed_slot,
        main_slot=main_slot,
        max_query_len=max_query_len,
        dcp=dcp,
        compressed_dcp=dcp[:2] if (compressed_dcp and dcp is not None) else None,
        write_indexer=do_indexer,
        index_state=index_state,
        **({"step_plan": step_plan} if step_plan is not None else {}),
    )
    fp8 = pool.dtype == jnp.float8_e4m3fn
    if step_plan is not None:
        if not (
            compressed_dcp
            and token_shard is not None
            and token_shard_decode
            and shared is None
            and rows is None
        ):
            raise ValueError(
                "step_plan covers the row-sharded owned-group decode select"
            )
        lengths = step_plan.site("lengths", lambda: _plan_lengths(valid, logical))
    else:
        lengths = jnp.where(valid, logical + 1, 0).astype(jnp.int32)
    # Attend only the requested rows; every token above still wrote its KV,
    # compressed key and ring state. Up to one row per request slot, the
    # rows take the row-wise decode indexer and RPA.
    keep = None if rows is None else rows >= 0
    picked = None if rows is None else jnp.clip(rows, 0, len(k) - 1)
    req_rows = req
    if rows is not None and len(rows) <= len(context):
        assert keep is not None
        if not q_pre_picked:
            q, gate = q[picked], gate[picked]
        req = req[picked]
        if iq is not None:
            iq = iq[picked]
        lengths = jnp.where(keep, lengths[picked], 0)
        # Present the rows as their own decode batch: row i is a one-token
        # request with its own tables and causal length. The shared-stream
        # indexer (VLLM_TPU_QSA_DECODE_QUERY_BLOCK) maps query rows to
        # requests through starts/context, not req/lengths; the step's token
        # layout would hand row i the i-th token of the step's first requests.
        main_table, compressed_table = main_table[req], compressed_table[req]
        req_rows = req
        req = jnp.arange(len(rows), dtype=jnp.int32)
        starts = jnp.arange(len(rows) + 1, dtype=jnp.int32)
        context = jnp.maximum(lengths - 1, 0)
        keep = picked = None
    if compressed_dcp and shared is None:
        assert dcp is not None and shard is None
        assert rows is None or token_shard is None
        select = functools.partial(
            select_blocks,
            pool=pool,
            table=compressed_table,
            ratio=compress_ratio,
            block_topk=token_topk // compress_ratio,
            slot=compressed_slot,
            dcp=dcp[:2],
        )
        if token_shard is None:
            vals, pos = select(
                iq,
                lengths=lengths,
                req=req,
                starts=starts,
                context=context,
                max_query_len=max_query_len,
            )
        elif token_shard_decode:
            # A decode-shaped step's row shard keeps the decode indexer
            # (VLLM_TPU_QSA_COMPRESSED_DCP_ROW_SHARD).
            index, size = token_shard
            width = len(iq) if iq_pre_sharded else (len(iq) // size)
            if step_plan is not None:
                base, sub_starts, sub_context, own_lengths, own_req = step_plan.site(
                    "shard",
                    lambda: _shard_fields(starts, context, index, width, lengths, req),
                )
                own_iq = (
                    iq
                    if iq_pre_sharded
                    else jax.lax.dynamic_slice_in_dim(iq, base, width)
                )
            else:
                base, sub_starts, sub_context = token_shard_step(
                    starts, context, index, width
                )

                def own(x):
                    return jax.lax.dynamic_slice_in_dim(x, base, width)

                own_iq = iq if iq_pre_sharded else own(iq)
                own_lengths, own_req = own(lengths), own(req)

            vals, pos = select(
                own_iq,
                lengths=own_lengths,
                req=own_req,
                starts=sub_starts,
                context=sub_context,
                max_query_len=max_query_len,
                **({"step_plan": step_plan} if step_plan is not None else {}),
            )
        else:
            # The pair scores one token shard together (``index`` = the pair's
            # shard) and keeps that shard's rows of the selection.
            vals, pos = token_shard_selection(
                select, iq, lengths, req, starts, context, max_query_len, token_shard
            )
        if picked is None and rows is not None:
            # The rows' own decode batch: row i owns main table row req[i].
            req = req_rows
        return pool, q, gate, lengths, req, starts, vals, pos
    if request_shard is not None:
        assert (
            rows is None
            and token_shard is None
            and shard is None
            and shared is None
            and index_state
        ), "the request shard covers the all-token decode path"
        index, size = request_shard
        width = len(iq) // size
        assert width * size == len(iq), (
            "request shard: tokens must divide by the shard count"
        )
        base, sub_starts, sub_context = request_shard_step(
            starts, context, index, width, size, max_query_len
        )

        def own_req_shard(x):
            return jax.lax.dynamic_slice_in_dim(x, base, width)

        blocks = select_blocks(
            own_req_shard(iq),
            pool,
            own_req_shard(lengths),
            compressed_table,
            own_req_shard(req),
            sub_starts,
            sub_context,
            ratio=compress_ratio,
            block_topk=token_topk // compress_ratio,
            slot=compressed_slot,
            max_query_len=max_query_len,
        )
        return pool, q, gate, lengths, req, starts, blocks
    if token_shard is not None:
        assert rows is None, "the token shard covers the all-token prefill path"
        # Shards with more rows than request slots take the ragged prefill
        # indexer (it serves verify-sized requests as well). Narrower shards
        # (the decode buckets of VLLM_TPU_QSA_DECODE_INDEXER_REQ_SHARD) take
        # the decode indexer when every request lies in one shard, else the
        # whole step is indexed and the shard's rows kept.
        blocks = token_shard_selection(
            functools.partial(
                select_blocks,
                pool=pool,
                table=compressed_table,
                ratio=compress_ratio,
                block_topk=token_topk // compress_ratio,
                slot=compressed_slot,
            ),
            iq,
            lengths,
            req,
            starts,
            context,
            max_query_len,
            token_shard,
            balanced=envs.VLLM_TPU_QSA_INDEXER_BALANCED_SHARD,
        )
        return pool, q, gate, lengths, req, starts, blocks
    if shard is not None:
        block_topk = token_topk // compress_ratio

        def everything_visible(_):
            # Every visible block wins; the merge never runs on these rows.
            return jnp.full((len(iq), block_topk, 2), -1, jnp.int32)

        def score(_):
            return select_blocks(
                iq,
                pool,
                lengths,
                compressed_table,
                req,
                starts,
                context,
                ratio=compress_ratio,
                block_topk=block_topk,
                slot=compressed_slot,
                max_query_len=max_query_len,
                shard=shard,
            )

        candidates = jax.lax.cond(
            jnp.max(lengths) // compress_ratio <= block_topk,
            everything_visible,
            score,
            None,
        )
        if picked is None and rows is not None:
            # The rows' own decode batch: row i owns main table row req[i].
            req = req_rows
        return pool, q, gate, lengths, req, starts, candidates
    if shared is not None:
        blocks = shared_blocks(shared, lengths, compress_ratio, token_topk)
    else:

        def score_blocks(_=None):
            return select_blocks(
                iq,
                pool,
                lengths,
                compressed_table,
                req,
                starts,
                context,
                ratio=compress_ratio,
                block_topk=token_topk // compress_ratio,
                slot=compressed_slot,
                max_query_len=max_query_len,
                **(
                    {"indexer_group_base": indexer_group_base}
                    if indexer_group_base is not None
                    else {}
                ),
            )

        if envs.VLLM_TPU_QSA_VISIBLE_BYPASS:
            # Steps whose rows' completed groups all fit the budget select
            # every visible group: skip the StreamIndex launch and metadata.
            block_topk = token_topk // compress_ratio
            blocks = jax.lax.cond(
                jnp.max(lengths) // compress_ratio <= block_topk,
                lambda _: visible_blocks(lengths, compress_ratio, block_topk),
                score_blocks,
                None,
            )
        else:
            blocks = score_blocks()
    if envs.VLLM_TPU_QSA_TOPK_STATS:
        from . import topk_stats

        topk_stats.record(blocks, lengths, starts, envs.VLLM_TPU_QSA_TOPK_STATS)
    if select_only:
        assert rows is None, "select_only covers the all-token decode/verify path"
        pages, kv_lens, _, _ = virtual_page_metadata(
            blocks,
            lengths,
            main_table[req],
            ratio=compress_ratio,
            page_size=pool.shape[1],
        )
        heads = q.shape[1]
        return (
            pool,
            q.astype(jnp.bfloat16),
            gate.reshape(len(q), heads, -1).astype(jnp.bfloat16),
            pages.astype(jnp.int32),
            kv_lens.astype(jnp.int32),
        )
    if (
        rows is None
        and shared is None
        and dcp is None
        and len(q) > len(context) * max_query_len
        and envs.VLLM_TPU_QSA_QCHAIN
    ):
        from . import qsa_qchain

        if qsa_qchain.engaged(3):
            q, gate = qsa_qchain.e3_q_after_selection(
                produce,
                blocks,
                qgate,
                key,
                value,
                index_qk,
                nq,
                nk,
                niq,
                positions,
                trig,
                norm_eps,
                rotary_dim,
            )
        if qsa_qchain.engaged(4) and len(q) % 64 == 0 and len(q) >= 1024:
            gate = qsa_qchain.e4_gate_2d(qgate, q.shape[1], q.shape[2])
    return _attend(
        pool,
        q,
        gate,
        blocks,
        lengths,
        main_table[req],
        starts,
        keep,
        picked,
        kv_heads=k.shape[1],
        compress_ratio=compress_ratio,
        token_topk=token_topk,
        k_scale=k_scale if fp8 else 1.0,
        v_scale=v_scale if fp8 else 1.0,
        main_slot=main_slot,
        max_query_len=max_query_len,
        dcp=dcp,
        need_selected=need_selected,
    )


def _attend(
    pool,
    q,
    gate,
    blocks,
    lengths,
    table,
    starts,
    keep,
    picked,
    *,
    kv_heads,
    compress_ratio,
    token_topk,
    k_scale,
    v_scale,
    main_slot,
    max_query_len,
    dcp=None,
    ascending=False,
    union=False,
    o1s_target=False,
    need_selected=True,
):
    """``dcp`` (see ``qsa_cache_writes``): returns ``(pool, out, lse, selected)``
    with this rank's partial, ungated attention for ``dcp_combine``.
    ``ascending``: ``blocks`` rows are ascending (``qsa_rpa.virtual_page_metadata``).
    ``union`` / ``o1s_target``: see ``qsa_attention``."""
    result = qsa_attention(
        q,
        gate,
        blocks,
        lengths,
        table,
        pool,
        starts,
        kv_heads=kv_heads,
        ratio=compress_ratio,
        k_scale=k_scale,
        v_scale=v_scale,
        **({"kv_head_offset": main_slot} if main_slot > 0 else {}),
        max_query_len=max_query_len,
        **({"dcp": dcp} if dcp is not None else {}),
        **({"ascending": True} if ascending and dcp is not None else {}),
        **({"union": True} if union else {}),
        **({"o1s_target": True} if o1s_target else {}),
    )
    selected = (
        selected_tokens(blocks, lengths, token_topk, compress_ratio)
        if need_selected
        else jnp.zeros((1, 1), dtype=jnp.int32)
    )
    if dcp is not None:
        output, lse, pool = result
        if picked is not None:
            # More rows than the decode path holds: attend every token, then
            # pick; an unpicked row has no key on either rank.
            output = jnp.where(keep[:, None, None], output[picked], 0)
            lse = jnp.where(keep[:, None], lse[picked], -jnp.inf)
            if need_selected:
                selected = jnp.where(keep[:, None], selected[picked], -1)
        return pool, output, lse, selected
    output, pool = result
    output = output.reshape(len(q), -1)
    if picked is not None:
        # More rows than the decode path holds: attend every token, then pick.
        output = jnp.where(keep[:, None], output[picked], 0)
        if need_selected:
            selected = jnp.where(keep[:, None], selected[picked], -1)
    return pool, output, selected


def shared_blocks(shared, lengths, compress_ratio, token_topk):
    """Blocks taken from another layer's selection instead of this indexer.

    ``shared`` is that layer's ``selected`` (``selected_tokens`` layout,
    ``[rows, token_topk + ratio - 1]``) for the rows attended here: block j
    sits at columns ``[j * ratio, (j + 1) * ratio)``. Rows whose completed
    groups all fit keep every visible block, as the indexer would; a group
    the other layer did not cover falls back to group 0.
    """
    block_topk = token_topk // compress_ratio
    groups = shared[:, :token_topk:compress_ratio]
    groups = jnp.where(groups >= 0, groups // compress_ratio, 0).astype(jnp.int32)
    visible = visible_blocks(lengths, compress_ratio, block_topk)
    fits = (lengths // compress_ratio <= block_topk)[:, None]
    return jnp.where(fits, visible, groups)


def visible_blocks(lengths, compress_ratio, block_topk):
    """Every completed group of each row: the selection when all fit."""
    count = lengths // compress_ratio
    ids = jnp.arange(block_topk, dtype=jnp.int32)
    return jnp.where(ids < count[:, None], ids, -1)


def pooled_qsa_shard_select_step(
    qgate: jax.Array,
    key: jax.Array,
    value: jax.Array,
    index_qk: jax.Array,
    nq: jax.Array,
    nk: jax.Array,
    niq: jax.Array,
    nik: jax.Array,
    positions: jax.Array,
    trig: jax.Array,
    pool: jax.Array,
    starts: jax.Array,
    context: jax.Array,
    ring_ids: jax.Array,
    main_table: jax.Array,
    compressed_table: jax.Array,
    compress_ratio: int,
    token_topk: int,
    norm_eps: float,
    rotary_dim: int,
    shard_rank: int,
    shard_size: int,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    compressed_slot: int = 0,
    main_slot: int = -1,
    max_query_len: int = 1,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Cache writes and this TP rank's indexer slice of ``pooled_qsa_step``.

    Returns ``(pool, q, gate, lengths, req, starts, candidates)``; gather
    ``candidates`` over the TP group and finish with
    ``pooled_qsa_shard_attend_step``.
    """
    return _pooled_qsa(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        k_scale,
        v_scale,
        compressed_slot,
        main_slot,
        max_query_len=max_query_len,
        rows=None,
        shard=(shard_rank, shard_size),
    )


def pooled_qsa_token_select_step(
    qgate: jax.Array,
    key: jax.Array,
    value: jax.Array,
    index_qk: jax.Array,
    nq: jax.Array,
    nk: jax.Array,
    niq: jax.Array,
    nik: jax.Array,
    positions: jax.Array,
    trig: jax.Array,
    pool: jax.Array,
    starts: jax.Array,
    context: jax.Array,
    ring_ids: jax.Array,
    main_table: jax.Array,
    compressed_table: jax.Array,
    shard_index: jax.Array,
    compress_ratio: int,
    token_topk: int,
    norm_eps: float,
    rotary_dim: int,
    shard_size: int,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    compressed_slot: int = 0,
    main_slot: int = -1,
    max_query_len: int = 1,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Cache writes and the indexer on this TP rank's token shard.

    ``shard_index``: int32 ``[1]``, the rank. Returns ``(pool, q, gate,
    lengths, req, starts, blocks)``; all-gather ``blocks`` over the TP group
    and finish with ``pooled_qsa_shard_attend_step(merged=True)``.
    """
    return _pooled_qsa(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        k_scale,
        v_scale,
        compressed_slot,
        main_slot,
        max_query_len=max_query_len,
        token_shard=(shard_index, shard_size),
    )


def pooled_qsa_shard_select_rows_step(
    qgate: jax.Array,
    key: jax.Array,
    value: jax.Array,
    index_qk: jax.Array,
    nq: jax.Array,
    nk: jax.Array,
    niq: jax.Array,
    nik: jax.Array,
    positions: jax.Array,
    trig: jax.Array,
    pool: jax.Array,
    starts: jax.Array,
    context: jax.Array,
    ring_ids: jax.Array,
    main_table: jax.Array,
    compressed_table: jax.Array,
    rows: jax.Array,
    compress_ratio: int,
    token_topk: int,
    norm_eps: float,
    rotary_dim: int,
    shard_rank: int,
    shard_size: int,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    compressed_slot: int = 0,
    main_slot: int = -1,
    max_query_len: int = 1,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """``pooled_qsa_shard_select_step`` for ``pooled_qsa_rows_step``'s rows."""
    return _pooled_qsa(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        k_scale,
        v_scale,
        compressed_slot,
        main_slot,
        max_query_len=max_query_len,
        rows=rows,
        shard=(shard_rank, shard_size),
    )


def pooled_qsa_shard_merge(
    received: jax.Array, compress_ratio: int, token_topk: int
) -> jax.Array:
    """Merge ``[ranks, tokens, k, 2]`` candidates into ``[tokens, k]`` blocks."""
    ranks, tokens, block_topk, _ = received.shape
    candidates = jnp.moveaxis(received, 0, 1).reshape(tokens, ranks * block_topk, 2)
    return merge_candidates(candidates, token_topk // compress_ratio)


def _shard_attend(
    q,
    gate,
    lengths,
    req,
    starts,
    main_table,
    context,
    pool,
    gathered,
    rows,
    *,
    kv_heads,
    compress_ratio,
    token_topk,
    k_scale,
    v_scale,
    main_slot,
    max_query_len,
    merged,
    dcp=None,
    union=False,
    o1s_target=False,
    need_selected=True,
) -> Any:
    """Merge the gathered candidates, attend, and pick ``rows`` if given.

    ``gathered`` is ``[ranks, tokens, k, 2]`` candidates, or ``[tokens, k]``
    already merged blocks when ``merged``. ``k_scale``/``v_scale`` are the
    FP8 scales (1.0 for BF16 KV). ``union``: see ``qsa_attention`` (target
    verify steps without ``rows``).
    """
    block_topk = token_topk // compress_ratio
    main_table = main_table.reshape(len(context), -1)

    def merge(_):
        if merged:
            return gathered
        return pooled_qsa_shard_merge(gathered, compress_ratio, token_topk)

    blocks = jax.lax.cond(
        jnp.max(lengths) // compress_ratio <= block_topk,
        lambda _: visible_blocks(lengths, compress_ratio, block_topk),
        merge,
        None,
    )
    keep = picked = None
    if rows is not None and len(rows) > len(context):
        keep = rows >= 0
        picked = jnp.clip(rows, 0, len(q) - 1)
    # Merged blocks come from compressed_dcp_blocks (ascending, -1 padded) and
    # visible_blocks is ascending too; local_merge own-lists (dcp[3]) and the
    # shard merge's top-k order are not.
    own_list = dcp is not None and len(dcp) > 3 and bool(dcp[3])
    return _attend(
        pool,
        q,
        gate,
        blocks,
        lengths,
        main_table[req],
        starts,
        keep,
        picked,
        kv_heads=kv_heads,
        compress_ratio=compress_ratio,
        token_topk=token_topk,
        k_scale=k_scale,
        v_scale=v_scale,
        main_slot=main_slot,
        max_query_len=max_query_len,
        dcp=dcp,
        ascending=merged and not own_list,
        union=union and picked is None,
        o1s_target=o1s_target and picked is None,
        need_selected=need_selected,
    )


def pooled_qsa_shard_attend_step(
    q: jax.Array,
    gate: jax.Array,
    lengths: jax.Array,
    req: jax.Array,
    starts: jax.Array,
    main_table: jax.Array,
    context: jax.Array,
    pool: jax.Array,
    gathered: jax.Array,
    kv_heads: int,
    compress_ratio: int,
    token_topk: int,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    main_slot: int = -1,
    max_query_len: int = 1,
    merged: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Finish ``pooled_qsa_shard_select_step``: merge, attend, select."""
    return _shard_attend(
        q,
        gate,
        lengths,
        req,
        starts,
        main_table,
        context,
        pool,
        gathered,
        None,
        kv_heads=kv_heads,
        compress_ratio=compress_ratio,
        token_topk=token_topk,
        k_scale=k_scale,
        v_scale=v_scale,
        main_slot=main_slot,
        max_query_len=max_query_len,
        merged=merged,
    )


def pooled_qsa_shard_attend_rows_step(
    q: jax.Array,
    gate: jax.Array,
    lengths: jax.Array,
    req: jax.Array,
    starts: jax.Array,
    main_table: jax.Array,
    context: jax.Array,
    pool: jax.Array,
    gathered: jax.Array,
    rows: jax.Array,
    kv_heads: int,
    compress_ratio: int,
    token_topk: int,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    main_slot: int = -1,
    max_query_len: int = 1,
    merged: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``pooled_qsa_shard_attend_step`` picking ``rows`` as the rows step."""
    return _shard_attend(
        q,
        gate,
        lengths,
        req,
        starts,
        main_table,
        context,
        pool,
        gathered,
        rows,
        kv_heads=kv_heads,
        compress_ratio=compress_ratio,
        token_topk=token_topk,
        k_scale=k_scale,
        v_scale=v_scale,
        main_slot=main_slot,
        max_query_len=max_query_len,
        merged=merged,
    )


def pooled_qsa_shard_pages_step(
    q: jax.Array,
    gate: jax.Array,
    lengths: jax.Array,
    req: jax.Array,
    main_table: jax.Array,
    context: jax.Array,
    gathered: jax.Array,
    compress_ratio: int,
    token_topk: int,
    page_size: int,
    merged: bool = False,
) -> tuple[jax.Array, ...]:
    """Finish ``pooled_qsa_shard_select_step`` for the segment megakernel.

    Merges the gathered candidates as ``pooled_qsa_shard_attend_step`` does and
    returns ``pooled_qsa_select_step``'s attention inputs ``(q, gate, pages,
    kv_lens)`` instead of attending.
    """
    block_topk = token_topk // compress_ratio

    def merge(_):
        if merged:
            return gathered
        return pooled_qsa_shard_merge(gathered, compress_ratio, token_topk)

    blocks = jax.lax.cond(
        jnp.max(lengths) // compress_ratio <= block_topk,
        lambda _: visible_blocks(lengths, compress_ratio, block_topk),
        merge,
        None,
    )
    table = main_table.reshape(len(context), -1)[req]
    pages, kv_lens, _, _ = virtual_page_metadata(
        blocks, lengths, table, ratio=compress_ratio, page_size=page_size
    )
    heads = q.shape[1]
    return (
        q.astype(jnp.bfloat16),
        gate.reshape(len(q), heads, -1).astype(jnp.bfloat16),
        pages.astype(jnp.int32),
        kv_lens.astype(jnp.int32),
    )


def pooled_qsa_step(
    qgate: jax.Array,
    key: jax.Array,
    value: jax.Array,
    index_qk: jax.Array,
    nq: jax.Array,
    nk: jax.Array,
    niq: jax.Array,
    nik: jax.Array,
    positions: jax.Array,
    trig: jax.Array,
    pool: jax.Array,
    starts: jax.Array,
    context: jax.Array,
    ring_ids: jax.Array,
    main_table: jax.Array,
    compressed_table: jax.Array,
    compress_ratio: int,
    token_topk: int,
    norm_eps: float,
    rotary_dim: int,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    compressed_slot: int = 0,
    main_slot: int = -1,
    max_query_len: int = 1,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """One QSA layer over the unified pool.

    ``main_slot`` >= 0 selects this layer's KV head pair in main KV pages
    shared by two layers (``pool_layout.pooled_cache_specs``); the default -1
    keeps the layer's whole-row pages.
    """
    return _pooled_qsa(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        k_scale,
        v_scale,
        compressed_slot,
        main_slot,
        max_query_len=max_query_len,
    )


def pooled_qsa_nocond_step(
    qgate: jax.Array,
    key: jax.Array,
    value: jax.Array,
    index_qk: jax.Array,
    nq: jax.Array,
    nk: jax.Array,
    niq: jax.Array,
    nik: jax.Array,
    positions: jax.Array,
    trig: jax.Array,
    pool: jax.Array,
    starts: jax.Array,
    context: jax.Array,
    ring_ids: jax.Array,
    main_table: jax.Array,
    compressed_table: jax.Array,
    compress_ratio: int,
    token_topk: int,
    norm_eps: float,
    rotary_dim: int,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    compressed_slot: int = 0,
    main_slot: int = -1,
    max_query_len: int = 1,
    indexer_group_base: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``pooled_qsa_step`` for ``VLLM_TPU_QSA_PREFILL_INDEXER_NO_COND``.

    ``indexer_group_base`` (> 0) is the layer's fixed scheduling-group range for
    the ragged prefill indexer without its early-exit cond. 0 keeps the cond.
    """
    return _pooled_qsa(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        k_scale,
        v_scale,
        compressed_slot,
        main_slot,
        max_query_len=max_query_len,
        indexer_group_base=indexer_group_base if indexer_group_base > 0 else None,
    )


def pooled_qsa_dcp_step(
    qgate: jax.Array,
    key: jax.Array,
    value: jax.Array,
    index_qk: jax.Array,
    nq: jax.Array,
    nk: jax.Array,
    niq: jax.Array,
    nik: jax.Array,
    positions: jax.Array,
    trig: jax.Array,
    pool: jax.Array,
    starts: jax.Array,
    context: jax.Array,
    ring_ids: jax.Array,
    main_table: jax.Array,
    compressed_table: jax.Array,
    dcp_rank: jax.Array,
    compress_ratio: int,
    token_topk: int,
    norm_eps: float,
    rotary_dim: int,
    dcp_size: int = 2,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    compressed_slot: int = 0,
    main_slot: int = -1,
    max_query_len: int = 1,
    dcp_interleave: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """``pooled_qsa_step`` with the main KV split over a DCP group
    (VLLM_TPU_QSA_MAIN_KV_DCP): ``qgate`` holds the group's concatenated
    heads; returns ``(pool, out [T, heads, D] f32, lse [T, heads], selected)``
    for ``qsa_rpa.dcp_combine``."""
    return _pooled_qsa(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        k_scale,
        v_scale,
        compressed_slot,
        main_slot,
        max_query_len=max_query_len,
        dcp=(dcp_rank, dcp_size, dcp_interleave),
    )


def pooled_qsa_token_select_dcp_step(
    qgate: jax.Array,
    key: jax.Array,
    value: jax.Array,
    index_qk: jax.Array,
    nq: jax.Array,
    nk: jax.Array,
    niq: jax.Array,
    nik: jax.Array,
    positions: jax.Array,
    trig: jax.Array,
    pool: jax.Array,
    starts: jax.Array,
    context: jax.Array,
    ring_ids: jax.Array,
    main_table: jax.Array,
    compressed_table: jax.Array,
    shard_index: jax.Array,
    dcp_rank: jax.Array,
    compress_ratio: int,
    token_topk: int,
    norm_eps: float,
    rotary_dim: int,
    shard_size: int,
    dcp_size: int = 2,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    compressed_slot: int = 0,
    main_slot: int = -1,
    max_query_len: int = 1,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """``pooled_qsa_token_select_step`` whose main-KV writes follow the DCP
    ownership (``qsa_cache_writes(dcp=...)``)."""
    return _pooled_qsa(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        k_scale,
        v_scale,
        compressed_slot,
        main_slot,
        max_query_len=max_query_len,
        token_shard=(shard_index, shard_size),
        dcp=(dcp_rank, dcp_size),
    )


def pooled_qsa_shard_attend_dcp_step(
    q: jax.Array,
    gate: jax.Array,
    lengths: jax.Array,
    req: jax.Array,
    starts: jax.Array,
    main_table: jax.Array,
    context: jax.Array,
    pool: jax.Array,
    gathered: jax.Array,
    dcp_rank: jax.Array,
    kv_heads: int,
    compress_ratio: int,
    token_topk: int,
    dcp_size: int = 2,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    main_slot: int = -1,
    max_query_len: int = 1,
    merged: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """``pooled_qsa_shard_attend_step`` over this rank's DCP main-KV rows:
    returns ``(pool, out, lse, selected)`` for ``qsa_rpa.dcp_combine``."""
    return _shard_attend(
        q,
        gate,
        lengths,
        req,
        starts,
        main_table,
        context,
        pool,
        gathered,
        None,
        kv_heads=kv_heads,
        compress_ratio=compress_ratio,
        token_topk=token_topk,
        k_scale=k_scale,
        v_scale=v_scale,
        main_slot=main_slot,
        max_query_len=max_query_len,
        merged=merged,
        dcp=(dcp_rank, dcp_size),
    )


def pooled_qsa_request_select_dcp_step(
    qgate: jax.Array,
    key: jax.Array,
    value: jax.Array,
    index_qk: jax.Array,
    nq: jax.Array,
    nk: jax.Array,
    niq: jax.Array,
    nik: jax.Array,
    positions: jax.Array,
    trig: jax.Array,
    pool: jax.Array,
    starts: jax.Array,
    context: jax.Array,
    ring_ids: jax.Array,
    main_table: jax.Array,
    compressed_table: jax.Array,
    shard_index: jax.Array,
    dcp_rank: jax.Array,
    compress_ratio: int,
    token_topk: int,
    norm_eps: float,
    rotary_dim: int,
    shard_size: int,
    dcp_size: int = 2,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    compressed_slot: int = 0,
    main_slot: int = -1,
    max_query_len: int = 1,
) -> tuple[
    jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array
]:
    """O1s (VLLM_TPU_QSA_DECODE_REQUEST_SHARD): decode step writes (main KV by
    DCP ownership) and the indexer for this TP rank's request shard only.
    Returns ``(pool, q, gate, lengths, req, starts, blocks [T / shard_size, k])``.
    """
    from vllm_torchtpu.logger import init_logger

    init_logger(__name__).info(
        "QSA O1s request-sharded select traced: tokens %d, slots %d, "
        "shard %d of %d rows, DCP %d, rows per request %d",
        qgate.shape[0],
        context.shape[0],
        qgate.shape[0] // shard_size,
        qgate.shape[0],
        dcp_size,
        max_query_len,
    )
    return _pooled_qsa(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        k_scale,
        v_scale,
        compressed_slot,
        main_slot,
        max_query_len=max_query_len,
        request_shard=(shard_index, shard_size),
        dcp=(dcp_rank, dcp_size),
    )


def pooled_qsa_request_attend_dcp_step(
    q: jax.Array,
    gate: jax.Array,
    lengths: jax.Array,
    req: jax.Array,
    starts: jax.Array,
    main_table: jax.Array,
    context: jax.Array,
    pool: jax.Array,
    gathered: jax.Array,
    dcp_rank: jax.Array,
    kv_heads: int,
    compress_ratio: int,
    token_topk: int,
    dcp_size: int = 2,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    main_slot: int = -1,
    max_query_len: int = 1,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """O1s: ``gathered`` is every TP rank's request-shard blocks
    ``[shard_size, T / shard_size, k]`` in rank order. Rebuild the step's
    ``[T, k]`` selection and attend this rank's DCP main-KV rows of it."""
    blocks = request_shard_blocks(gathered, starts, max_query_len)
    return _shard_attend(
        q,
        gate,
        lengths,
        req,
        starts,
        main_table,
        context,
        pool,
        blocks,
        None,
        kv_heads=kv_heads,
        compress_ratio=compress_ratio,
        token_topk=token_topk,
        k_scale=k_scale,
        v_scale=v_scale,
        main_slot=main_slot,
        max_query_len=max_query_len,
        merged=True,
        dcp=(dcp_rank, dcp_size),
        o1s_target=True,
    )


def pooled_qsa_request_plain_dcp_step(
    qgate: jax.Array,
    key: jax.Array,
    value: jax.Array,
    index_qk: jax.Array,
    nq: jax.Array,
    nk: jax.Array,
    niq: jax.Array,
    nik: jax.Array,
    positions: jax.Array,
    trig: jax.Array,
    pool: jax.Array,
    starts: jax.Array,
    context: jax.Array,
    ring_ids: jax.Array,
    main_table: jax.Array,
    compressed_table: jax.Array,
    shard_index: jax.Array,
    dcp_rank: jax.Array,
    compress_ratio: int,
    token_topk: int,
    norm_eps: float,
    rotary_dim: int,
    dcp_size: int = 2,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    compressed_slot: int = 0,
    main_slot: int = -1,
    max_query_len: int = 1,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """O1s: ``pooled_qsa_dcp_step`` for graphs of a request-sharded module that
    do not take the request shard (prefill-shaped or below min_rows). Keeps
    ``shard_index`` as an unused operand so compile ranges share one input list.
    """
    del shard_index
    return pooled_qsa_dcp_step(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        dcp_rank,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        dcp_size=dcp_size,
        k_scale=k_scale,
        v_scale=v_scale,
        compressed_slot=compressed_slot,
        main_slot=main_slot,
        max_query_len=max_query_len,
    )


def _fused_merge(rows: int, mode: str, *, allow_tc: bool = True) -> bool:
    """``VLLM_TPU_QSA_DCP_FUSED_MERGE`` (or ``VLLM_TPU_QSA_DCP_FAST_VMEM`` when
    ``allow_tc`` is True) engages the fused merge kernel (requires
    ``VLLM_TPU_QSA_DCP_MERGE_SCORES=1`` unless
    ``VLLM_TPU_QSA_DCP_MERGE_TC_THRESHOLD=1`` or ``VLLM_TPU_QSA_DCP_FAST_VMEM=1``)."""
    fast_vmem = allow_tc and bool(envs.VLLM_TPU_QSA_DCP_FAST_VMEM)
    if not envs.VLLM_TPU_QSA_DCP_FUSED_MERGE and not fast_vmem:
        return False
    tc_thr = allow_tc and (
        bool(envs.VLLM_TPU_QSA_DCP_MERGE_TC_THRESHOLD) or fast_vmem
    )
    if not tc_thr and not envs.VLLM_TPU_QSA_DCP_MERGE_SCORES:
        raise ValueError(
            "VLLM_TPU_QSA_DCP_FUSED_MERGE needs VLLM_TPU_QSA_DCP_MERGE_SCORES=1 "
            "(the kernel reads the SparseCore top-k's picked bits)"
        )
    _log_idxx_once(
        ("fused_merge", rows, mode, tc_thr, fast_vmem),
        "QSA DCP_FUSED_MERGE engaged: rows %d, %s list(s)%s%s",
        rows,
        mode,
        " (tc_threshold)" if tc_thr else "",
        " (fast_vmem)" if fast_vmem else "",
    )
    return True


def compressed_dcp_blocks(vals_pair, pos_pair, block_topk, *, topk=None):
    """The global selection ``[T, block_topk]`` (ascending group ids, -1 padded)
    from a DCP pair's owned local top-k lists ``[2, T, k]``: the entries of
    both lists that ``dcp_select.keep_mask`` keeps. Every rank gets the same
    blocks; the DCP attention drops the groups another rank owns."""
    from . import dcp_select

    if (
        topk is None
        and _OPTIONS["VLLM_TPU_QSA_FUSED_DCP_BLOCKS"]
        and not envs.VLLM_TPU_QSA_DCP_MERGE_SCORES
        and not envs.VLLM_TPU_QSA_DCP_FAST_VMEM
    ):
        from .fused_dcp_blocks import (
            fused_dcp_blocks,
        )

        return fused_dcp_blocks(vals_pair, pos_pair, block_topk)
    if _fused_merge(len(vals_pair[0]), "all", allow_tc=topk is None):
        from .dcp_merge_fused import fused_dcp_keep

        fast_vmem = topk is None and bool(envs.VLLM_TPU_QSA_DCP_FAST_VMEM)
        tc_thr = topk is None and (
            bool(envs.VLLM_TPU_QSA_DCP_MERGE_TC_THRESHOLD) or fast_vmem
        )
        if envs.VLLM_TPU_QSA_DCP_FUSED_GLOBAL_SORT or (fast_vmem and tc_thr):
            return fused_dcp_keep(
                vals_pair,
                pos_pair,
                block_topk,
                topk=topk,
                sort_out=True,
                tc_threshold=tc_thr,
                fast_vmem=fast_vmem,
            )
        kept = fused_dcp_keep(
            vals_pair,
            pos_pair,
            block_topk,
            topk=topk,
            tc_threshold=tc_thr,
            fast_vmem=fast_vmem,
        )
    else:
        thr_val, thr_pos = dcp_select.merge_threshold(
            vals_pair,
            pos_pair,
            block_topk,
            topk=topk,
            from_scores=envs.VLLM_TPU_QSA_DCP_MERGE_SCORES,
        )
        keep = jax.vmap(dcp_select.keep_mask, in_axes=(0, 0, None, None))(
            vals_pair, pos_pair, thr_val, thr_pos
        )
        kept = jnp.where(keep, pos_pair, dcp_select.EMPTY)
    kept = jnp.moveaxis(kept, 0, 1).reshape(kept.shape[1], -1)
    kept = jnp.sort(kept, axis=1)[:, :block_topk]
    return jnp.where(kept == dcp_select.EMPTY, -1, kept).astype(jnp.int32)


def compressed_dcp_own_blocks(vals_pair, pos_pair, dcp_rank, block_topk, *, topk=None):
    """This rank's part of ``compressed_dcp_blocks``: its own local list
    ``[T, block_topk]`` (local slot order) with the entries that
    ``dcp_select.keep_mask`` drops set to -1. Every kept entry is an owned
    group, so the owned groups of the global selection are exactly these."""
    from . import dcp_select

    if _fused_merge(len(vals_pair[0]), "own", allow_tc=topk is None):
        from .dcp_merge_fused import fused_dcp_keep

        fast_vmem = topk is None and bool(envs.VLLM_TPU_QSA_DCP_FAST_VMEM)
        tc_thr = topk is None and (
            bool(envs.VLLM_TPU_QSA_DCP_MERGE_TC_THRESHOLD) or fast_vmem
        )
        return fused_dcp_keep(
            vals_pair,
            pos_pair,
            block_topk,
            jnp.asarray(dcp_rank, jnp.int32),
            topk=topk,
            tc_threshold=tc_thr,
            fast_vmem=fast_vmem,
        )
    thr_val, thr_pos = dcp_select.merge_threshold(
        vals_pair,
        pos_pair,
        block_topk,
        topk=topk,
        from_scores=envs.VLLM_TPU_QSA_DCP_MERGE_SCORES,
    )
    rank = jnp.asarray(dcp_rank, jnp.int32).reshape(-1)[0]
    vals = jax.lax.dynamic_index_in_dim(vals_pair, rank, 0, keepdims=False)
    pos = jax.lax.dynamic_index_in_dim(pos_pair, rank, 0, keepdims=False)
    keep = dcp_select.keep_mask(vals, pos, thr_val, thr_pos)
    return jnp.where(keep, pos, -1).astype(jnp.int32)


def pooled_qsa_compressed_dcp_select_step(
    qgate: jax.Array,
    key: jax.Array,
    value: jax.Array,
    index_qk: jax.Array,
    nq: jax.Array,
    nk: jax.Array,
    niq: jax.Array,
    nik: jax.Array,
    positions: jax.Array,
    trig: jax.Array,
    pool: jax.Array,
    starts: jax.Array,
    context: jax.Array,
    ring_ids: jax.Array,
    main_table: jax.Array,
    compressed_table: jax.Array,
    dcp_rank: jax.Array,
    compress_ratio: int,
    token_topk: int,
    norm_eps: float,
    rotary_dim: int,
    dcp_size: int = 2,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    compressed_slot: int = 0,
    main_slot: int = -1,
    max_query_len: int = 1,
    dcp_interleave: int = 0,
    skip_gate_out: bool = False,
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
    """``pooled_qsa_dcp_step`` up to this rank's owned-group indexer
    (VLLM_TPU_QSA_COMPRESSED_DCP): ``(pool, q, gate, lengths, req, starts,
    vals, pos)``; gather ``vals`` / ``pos`` over the pair for
    ``pooled_qsa_compressed_dcp_attend_step``."""
    return _pooled_qsa(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        k_scale,
        v_scale,
        compressed_slot,
        main_slot,
        max_query_len=max_query_len,
        # ``dcp_interleave`` (PCP): main KV alternates in those units; the
        # compressed keys keep page ownership (``compressed_pairs``).
        dcp=(dcp_rank, dcp_size, dcp_interleave),
        compressed_dcp=True,
        skip_gate_out=skip_gate_out,
    )


def pooled_qsa_compressed_dcp_select_rows_step(
    qgate: jax.Array,
    key: jax.Array,
    value: jax.Array,
    index_qk: jax.Array,
    nq: jax.Array,
    nk: jax.Array,
    niq: jax.Array,
    nik: jax.Array,
    positions: jax.Array,
    trig: jax.Array,
    pool: jax.Array,
    starts: jax.Array,
    context: jax.Array,
    ring_ids: jax.Array,
    main_table: jax.Array,
    compressed_table: jax.Array,
    rows: jax.Array,
    dcp_rank: jax.Array,
    compress_ratio: int,
    token_topk: int,
    norm_eps: float,
    rotary_dim: int,
    dcp_size: int = 2,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    compressed_slot: int = 0,
    main_slot: int = -1,
    max_query_len: int = 1,
    dcp_interleave: int = 0,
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
    """``pooled_qsa_compressed_dcp_select_step`` restricted to ``rows`` (the MTP
    draft running its own indexer under ``VLLM_TPU_QSA_COMPRESSED_DCP``)."""
    return _pooled_qsa(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        k_scale,
        v_scale,
        compressed_slot,
        main_slot,
        max_query_len=max_query_len,
        rows=rows,
        dcp=(dcp_rank, dcp_size, dcp_interleave),
        compressed_dcp=True,
    )


def pooled_qsa_token_select_compressed_dcp_step(
    qgate: jax.Array,
    key: jax.Array,
    value: jax.Array,
    index_qk: jax.Array,
    nq: jax.Array,
    nk: jax.Array,
    niq: jax.Array,
    nik: jax.Array,
    positions: jax.Array,
    trig: jax.Array,
    pool: jax.Array,
    starts: jax.Array,
    context: jax.Array,
    ring_ids: jax.Array,
    main_table: jax.Array,
    compressed_table: jax.Array,
    shard_index: jax.Array,
    dcp_rank: jax.Array,
    compress_ratio: int,
    token_topk: int,
    norm_eps: float,
    rotary_dim: int,
    shard_size: int,
    dcp_size: int = 2,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    compressed_slot: int = 0,
    main_slot: int = -1,
    max_query_len: int = 1,
    decode_rows: bool = False,
    skip_gate_out: bool = False,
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
    """``pooled_qsa_compressed_dcp_select_step`` on token shard
    ``shard_index`` of ``shard_size`` (one shard per DCP pair): ``vals`` /
    ``pos`` cover the shard's ``T / shard_size`` rows.

    ``decode_rows`` (VLLM_TPU_QSA_COMPRESSED_DCP_ROW_SHARD): a decode / verify
    step's row shard, scored with the decode indexer
    (``_pooled_qsa`` ``token_shard_decode``)."""
    if decode_rows:
        from vllm_torchtpu.logger import init_logger

        init_logger(__name__).info(
            "QSA compressed-DCP row-shard select traced: tokens %d, slots %d, "
            "shard rows %d (%d shards), DCP %d, rows per request %d",
            key.shape[0],
            context.shape[0],
            key.shape[0] // shard_size,
            shard_size,
            dcp_size,
            max_query_len,
        )
    return _pooled_qsa(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        k_scale,
        v_scale,
        compressed_slot,
        main_slot,
        max_query_len=max_query_len,
        token_shard=(shard_index, shard_size),
        dcp=(dcp_rank, dcp_size),
        compressed_dcp=True,
        token_shard_decode=decode_rows,
        skip_gate_out=skip_gate_out,
    )


def pooled_qsa_token_select_compressed_dcp_plan_step(
    qgate: jax.Array,
    key: jax.Array,
    value: jax.Array,
    index_qk: jax.Array,
    nq: jax.Array,
    nk: jax.Array,
    niq: jax.Array,
    nik: jax.Array,
    positions: jax.Array,
    trig: jax.Array,
    pool: jax.Array,
    starts: jax.Array,
    context: jax.Array,
    ring_ids: jax.Array,
    main_table: jax.Array,
    compressed_table: jax.Array,
    shard_index: jax.Array,
    dcp_rank: jax.Array,
    plan: list[jax.Array],
    compress_ratio: int,
    token_topk: int,
    norm_eps: float,
    rotary_dim: int,
    shard_size: int,
    dcp_size: int = 2,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    compressed_slot: int = 0,
    main_slot: int = -1,
    max_query_len: int = 1,
    decode_rows: bool = False,
    skip_gate_out: bool = False,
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
    """``pooled_qsa_token_select_compressed_dcp_step`` with ``decode_rows``
    that takes the step's layer-invariant metadata from ``plan`` (the
    ``qwen4_exp::qsa_step_plan`` op's leaves) instead of recomputing it."""
    if not decode_rows:
        raise ValueError(
            "the step plan covers the row-sharded decode select (decode_rows)"
        )
    from . import qsa_glue_keys, qsa_step_plan

    step_plan = qsa_step_plan.consume(
        plan,
        starts,
        context,
        positions,
        pool,
        compressed_table,
        shard_index,
        dcp_rank,
        compress_ratio=compress_ratio,
        token_topk=token_topk,
        shard_size=shard_size,
        dcp_size=dcp_size,
        compressed_slot=compressed_slot,
        main_slot=main_slot,
        max_query_len=max_query_len,
        index_heads=index_qk.shape[1] // niq.shape[0] - 1,
        index_dim=niq.shape[0],
    )
    qsa_glue_keys.engaged(
        "STEP_PLAN",
        "plan consumed: tokens %d slots %d shard rows %d compressed_slot %d "
        "main_slot %d plan=%s",
        key.shape[0],
        context.shape[0],
        key.shape[0] // shard_size,
        compressed_slot,
        main_slot,
        ",".join(sorted(step_plan.fields)),
    )
    out = _pooled_qsa(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        k_scale,
        v_scale,
        compressed_slot,
        main_slot,
        max_query_len=max_query_len,
        token_shard=(shard_index, shard_size),
        dcp=(dcp_rank, dcp_size),
        compressed_dcp=True,
        token_shard_decode=True,
        step_plan=step_plan,
        skip_gate_out=skip_gate_out,
    )
    step_plan.check_all_used()
    return out


def pooled_qsa_row_plain_compressed_dcp_step(
    qgate: jax.Array,
    key: jax.Array,
    value: jax.Array,
    index_qk: jax.Array,
    nq: jax.Array,
    nk: jax.Array,
    niq: jax.Array,
    nik: jax.Array,
    positions: jax.Array,
    trig: jax.Array,
    pool: jax.Array,
    starts: jax.Array,
    context: jax.Array,
    ring_ids: jax.Array,
    main_table: jax.Array,
    compressed_table: jax.Array,
    shard_index: jax.Array,
    dcp_rank: jax.Array,
    compress_ratio: int,
    token_topk: int,
    norm_eps: float,
    rotary_dim: int,
    dcp_size: int = 2,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    compressed_slot: int = 0,
    main_slot: int = -1,
    max_query_len: int = 1,
    skip_gate_out: bool = False,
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
    """``pooled_qsa_compressed_dcp_select_step`` (every row on every rank) for
    the graphs of a row-sharded module that do not take the row shard
    (VLLM_TPU_QSA_COMPRESSED_DCP_ROW_SHARD below its min rows, or steps that
    are not decode-shaped). ``shard_index`` is unused and preserves input
    signature alignment across compile buckets."""
    del shard_index
    return pooled_qsa_compressed_dcp_select_step(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        dcp_rank,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        dcp_size=dcp_size,
        k_scale=k_scale,
        v_scale=v_scale,
        compressed_slot=compressed_slot,
        main_slot=main_slot,
        max_query_len=max_query_len,
        skip_gate_out=skip_gate_out,
    )


def pooled_qsa_compressed_dcp_attend_step(
    q: jax.Array,
    gate: jax.Array,
    lengths: jax.Array,
    req: jax.Array,
    starts: jax.Array,
    main_table: jax.Array,
    context: jax.Array,
    pool: jax.Array,
    vals_pair: jax.Array,
    pos_pair: jax.Array,
    dcp_rank: jax.Array,
    kv_heads: int,
    compress_ratio: int,
    token_topk: int,
    dcp_size: int = 2,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    main_slot: int = -1,
    max_query_len: int = 1,
    dcp_interleave: int = 0,
    local_merge: bool = False,
    need_selected: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Merge the pair's local top-k (``compressed_dcp_blocks``) and attend this
    rank's owned main KV: ``(pool, out, lse, selected)`` for
    ``qsa_rpa.dcp_combine``; ``selected`` is the global selection.
    ``vals_pair`` / ``pos_pair`` are ``[2, T, k]``: per pair rank, every row's
    local list (token shards concatenated in token order).

    ``local_merge`` (VLLM_TPU_QSA_COMPRESSED_DCP_LOCAL_MERGE, page ownership
    only): attend ``compressed_dcp_own_blocks`` instead, the same owned
    groups; ``selected`` then holds this rank's owned winners only."""
    block_topk = token_topk // compress_ratio
    if local_merge:
        assert not dcp_interleave, (
            "the local merge needs page ownership of both key kinds"
        )
        blocks = compressed_dcp_own_blocks(vals_pair, pos_pair, dcp_rank, block_topk)
    else:
        blocks = compressed_dcp_blocks(vals_pair, pos_pair, block_topk)
    return pooled_qsa_compressed_dcp_attend_blocks_step(
        q,
        gate,
        lengths,
        req,
        starts,
        main_table,
        context,
        pool,
        blocks,
        dcp_rank,
        kv_heads=kv_heads,
        compress_ratio=compress_ratio,
        token_topk=token_topk,
        dcp_size=dcp_size,
        k_scale=k_scale,
        v_scale=v_scale,
        main_slot=main_slot,
        max_query_len=max_query_len,
        dcp_interleave=dcp_interleave,
        local_merge=local_merge,
        need_selected=need_selected,
    )


def pooled_qsa_compressed_dcp_attend_rows_step(
    q: jax.Array,
    gate: jax.Array,
    lengths: jax.Array,
    req: jax.Array,
    starts: jax.Array,
    main_table: jax.Array,
    context: jax.Array,
    pool: jax.Array,
    vals_pair: jax.Array,
    pos_pair: jax.Array,
    rows: jax.Array,
    dcp_rank: jax.Array,
    kv_heads: int,
    compress_ratio: int,
    token_topk: int,
    dcp_size: int = 2,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    main_slot: int = -1,
    max_query_len: int = 1,
    dcp_interleave: int = 0,
    local_merge: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """``pooled_qsa_compressed_dcp_attend_step`` restricted to ``rows``."""
    block_topk = token_topk // compress_ratio
    if local_merge:
        assert not dcp_interleave, (
            "the local merge needs page ownership of both key kinds"
        )
        blocks = compressed_dcp_own_blocks(vals_pair, pos_pair, dcp_rank, block_topk)
    else:
        blocks = compressed_dcp_blocks(vals_pair, pos_pair, block_topk)
    return _shard_attend(
        q,
        gate,
        lengths,
        req,
        starts,
        main_table,
        context,
        pool,
        blocks,
        rows,
        kv_heads=kv_heads,
        compress_ratio=compress_ratio,
        token_topk=token_topk,
        k_scale=k_scale,
        v_scale=v_scale,
        main_slot=main_slot,
        max_query_len=max_query_len,
        merged=True,
        dcp=(
            (dcp_rank, dcp_size, dcp_interleave, True)
            if local_merge
            else (dcp_rank, dcp_size, dcp_interleave)
        ),
        union=False,
    )


def pooled_qsa_compressed_dcp_merge_step(
    vals_pair: jax.Array, pos_pair: jax.Array, block_topk: int
) -> jax.Array:
    """``compressed_dcp_blocks`` as a step: row-independent, so a rank may
    merge any subset of rows (VLLM_TPU_QSA_DCP_SHARD_MERGE)."""
    return compressed_dcp_blocks(vals_pair, pos_pair, block_topk)


def pooled_qsa_compressed_dcp_attend_blocks_step(
    q: jax.Array,
    gate: jax.Array,
    lengths: jax.Array,
    req: jax.Array,
    starts: jax.Array,
    main_table: jax.Array,
    context: jax.Array,
    pool: jax.Array,
    blocks: jax.Array,
    dcp_rank: jax.Array,
    kv_heads: int,
    compress_ratio: int,
    token_topk: int,
    dcp_size: int = 2,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    main_slot: int = -1,
    max_query_len: int = 1,
    dcp_interleave: int = 0,
    local_merge: bool = False,
    need_selected: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """``pooled_qsa_compressed_dcp_attend_step`` from the merged global
    selection ``blocks`` [T, token_topk // compress_ratio]."""
    if gate.shape != q.shape:
        gate = jnp.zeros_like(q)
    return _shard_attend(
        q,
        gate,
        lengths,
        req,
        starts,
        main_table,
        context,
        pool,
        blocks,
        None,
        kv_heads=kv_heads,
        compress_ratio=compress_ratio,
        token_topk=token_topk,
        k_scale=k_scale,
        v_scale=v_scale,
        main_slot=main_slot,
        max_query_len=max_query_len,
        merged=True,
        # A fourth element marks the rank-only list for _dcp_page_metadata.
        dcp=(
            (dcp_rank, dcp_size, dcp_interleave, True)
            if local_merge
            else (dcp_rank, dcp_size, dcp_interleave)
        ),
        # The target layers' verify steps, and the MTP draft's fused-loop steps
        # (one row a request) when it runs its own selection: qsa_attention
        # takes the union only when it covers every live request.
        union=True,
        need_selected=need_selected,
    )


def pooled_qsa_shared_step(
    qgate: jax.Array,
    key: jax.Array,
    value: jax.Array,
    index_qk: jax.Array,
    nq: jax.Array,
    nk: jax.Array,
    niq: jax.Array,
    nik: jax.Array,
    positions: jax.Array,
    trig: jax.Array,
    pool: jax.Array,
    starts: jax.Array,
    context: jax.Array,
    ring_ids: jax.Array,
    main_table: jax.Array,
    compressed_table: jax.Array,
    shared: jax.Array,
    compress_ratio: int,
    token_topk: int,
    norm_eps: float,
    rotary_dim: int,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    compressed_slot: int = 0,
    main_slot: int = -1,
    max_query_len: int = 1,
    indexer_writes: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``pooled_qsa_step`` attending ``shared``'s selection (``shared_blocks``)
    instead of scoring its own: caches are written as usual, the indexer's
    scoring and top-k are skipped."""
    return _pooled_qsa(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        k_scale,
        v_scale,
        compressed_slot,
        main_slot,
        max_query_len=max_query_len,
        shared=shared,
        indexer_writes=indexer_writes,
    )


def pooled_qsa_shared_main_kv_step(
    qgate: jax.Array,
    key: jax.Array,
    value: jax.Array,
    index_qk: jax.Array,
    nq: jax.Array,
    nk: jax.Array,
    niq: jax.Array,
    nik: jax.Array,
    positions: jax.Array,
    trig: jax.Array,
    pool: jax.Array,
    starts: jax.Array,
    context: jax.Array,
    ring_ids: jax.Array,
    main_table: jax.Array,
    compressed_table: jax.Array,
    shared: jax.Array,
    compress_ratio: int,
    token_topk: int,
    norm_eps: float,
    rotary_dim: int,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    compressed_slot: int = 0,
    main_slot: int = -1,
    max_query_len: int = 1,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``pooled_qsa_shared_step`` writing main K/V only, not the indexer's ring rows,
    tags and compressed keys: for the MTP draft's loop steps
    (VLLM_TPU_MTP_LOOP_MAIN_KV_ONLY). They attend a carried selection, so no indexer
    reads those within the draft, and each position a loop step writes is a verify
    row of the next step, whose draft step 0 rewrites it before any indexer reads
    it."""
    return _pooled_qsa(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        k_scale,
        v_scale,
        compressed_slot,
        main_slot,
        max_query_len=max_query_len,
        shared=shared,
        write_indexer=False,
    )


def pooled_qsa_shared_rows_step(
    qgate: jax.Array,
    key: jax.Array,
    value: jax.Array,
    index_qk: jax.Array,
    nq: jax.Array,
    nk: jax.Array,
    niq: jax.Array,
    nik: jax.Array,
    positions: jax.Array,
    trig: jax.Array,
    pool: jax.Array,
    starts: jax.Array,
    context: jax.Array,
    ring_ids: jax.Array,
    main_table: jax.Array,
    compressed_table: jax.Array,
    rows: jax.Array,
    shared: jax.Array,
    compress_ratio: int,
    token_topk: int,
    norm_eps: float,
    rotary_dim: int,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    compressed_slot: int = 0,
    main_slot: int = -1,
    max_query_len: int = 1,
    indexer_writes: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``pooled_qsa_rows_step`` with ``pooled_qsa_shared_step``'s selection;
    ``shared`` holds one row per entry of ``rows``."""
    return _pooled_qsa(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        k_scale,
        v_scale,
        compressed_slot,
        main_slot,
        max_query_len=max_query_len,
        rows=rows,
        shared=shared,
        indexer_writes=indexer_writes,
    )


def pooled_qsa_rows_dcp_step(
    qgate: jax.Array,
    key: jax.Array,
    value: jax.Array,
    index_qk: jax.Array,
    nq: jax.Array,
    nk: jax.Array,
    niq: jax.Array,
    nik: jax.Array,
    positions: jax.Array,
    trig: jax.Array,
    pool: jax.Array,
    starts: jax.Array,
    context: jax.Array,
    ring_ids: jax.Array,
    main_table: jax.Array,
    compressed_table: jax.Array,
    rows: jax.Array,
    dcp_rank: jax.Array,
    compress_ratio: int,
    token_topk: int,
    norm_eps: float,
    rotary_dim: int,
    dcp_size: int = 2,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    compressed_slot: int = 0,
    main_slot: int = -1,
    max_query_len: int = 1,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """``pooled_qsa_rows_step`` over this rank's DCP main-KV rows (the MTP
    draft under VLLM_TPU_QSA_MTP_KV_DCP): returns ``(pool, out, lse,
    selected)`` for ``qsa_rpa.dcp_combine``, one row per entry of ``rows``."""
    return _pooled_qsa(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        k_scale,
        v_scale,
        compressed_slot,
        main_slot,
        max_query_len=max_query_len,
        rows=rows,
        dcp=(dcp_rank, dcp_size),
    )


def pooled_qsa_shared_dcp_step(
    qgate: jax.Array,
    key: jax.Array,
    value: jax.Array,
    index_qk: jax.Array,
    nq: jax.Array,
    nk: jax.Array,
    niq: jax.Array,
    nik: jax.Array,
    positions: jax.Array,
    trig: jax.Array,
    pool: jax.Array,
    starts: jax.Array,
    context: jax.Array,
    ring_ids: jax.Array,
    main_table: jax.Array,
    compressed_table: jax.Array,
    shared: jax.Array,
    dcp_rank: jax.Array,
    compress_ratio: int,
    token_topk: int,
    norm_eps: float,
    rotary_dim: int,
    dcp_size: int = 2,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    compressed_slot: int = 0,
    main_slot: int = -1,
    max_query_len: int = 1,
    compressed_dcp: bool = False,
    indexer_writes: bool = True,
    need_selected: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """``pooled_qsa_shared_step`` over this rank's DCP main-KV rows; returns
    ``(pool, out, lse, selected)`` for ``qsa_rpa.dcp_combine``. ``compressed_dcp``:
    compressed keys written on their owner only (VLLM_TPU_QSA_COMPRESSED_DCP)."""
    return _pooled_qsa(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        k_scale,
        v_scale,
        compressed_slot,
        main_slot,
        max_query_len=max_query_len,
        shared=shared,
        dcp=(dcp_rank, dcp_size),
        compressed_dcp=compressed_dcp,
        indexer_writes=indexer_writes,
        need_selected=need_selected,
    )


def pooled_qsa_shared_rows_dcp_step(
    qgate: jax.Array,
    key: jax.Array,
    value: jax.Array,
    index_qk: jax.Array,
    nq: jax.Array,
    nk: jax.Array,
    niq: jax.Array,
    nik: jax.Array,
    positions: jax.Array,
    trig: jax.Array,
    pool: jax.Array,
    starts: jax.Array,
    context: jax.Array,
    ring_ids: jax.Array,
    main_table: jax.Array,
    compressed_table: jax.Array,
    rows: jax.Array,
    shared: jax.Array,
    dcp_rank: jax.Array,
    compress_ratio: int,
    token_topk: int,
    norm_eps: float,
    rotary_dim: int,
    dcp_size: int = 2,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    compressed_slot: int = 0,
    main_slot: int = -1,
    max_query_len: int = 1,
    compressed_dcp: bool = False,
    indexer_writes: bool = True,
    q_already_picked: bool = False,
    need_selected: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """``pooled_qsa_shared_rows_step`` over this rank's DCP main-KV rows;
    returns ``(pool, out, lse, selected)`` for ``qsa_rpa.dcp_combine``.
    ``compressed_dcp``:
    compressed keys written on their owner only (VLLM_TPU_QSA_COMPRESSED_DCP)."""
    return _pooled_qsa(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        k_scale,
        v_scale,
        compressed_slot,
        main_slot,
        max_query_len=max_query_len,
        rows=rows,
        shared=shared,
        dcp=(dcp_rank, dcp_size),
        compressed_dcp=compressed_dcp,
        indexer_writes=indexer_writes,
        q_already_picked=q_already_picked,
        need_selected=need_selected,
    )


def pooled_qsa_shared_noidx_step(
    qgate: jax.Array,
    key: jax.Array,
    value: jax.Array,
    index_qk: jax.Array,
    nq: jax.Array,
    nk: jax.Array,
    niq: jax.Array,
    nik: jax.Array,
    positions: jax.Array,
    trig: jax.Array,
    pool: jax.Array,
    starts: jax.Array,
    context: jax.Array,
    ring_ids: jax.Array,
    main_table: jax.Array,
    compressed_table: jax.Array,
    shared: jax.Array,
    compress_ratio: int,
    token_topk: int,
    norm_eps: float,
    rotary_dim: int,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    compressed_slot: int = 0,
    main_slot: int = -1,
    max_query_len: int = 1,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``pooled_qsa_shared_step`` without indexer state (main K/V write only)."""
    return _pooled_qsa(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        k_scale,
        v_scale,
        compressed_slot,
        main_slot,
        max_query_len=max_query_len,
        shared=shared,
        index_state=False,
    )


def pooled_qsa_shared_rows_noidx_step(
    qgate: jax.Array,
    key: jax.Array,
    value: jax.Array,
    index_qk: jax.Array,
    nq: jax.Array,
    nk: jax.Array,
    niq: jax.Array,
    nik: jax.Array,
    positions: jax.Array,
    trig: jax.Array,
    pool: jax.Array,
    starts: jax.Array,
    context: jax.Array,
    ring_ids: jax.Array,
    main_table: jax.Array,
    compressed_table: jax.Array,
    rows: jax.Array,
    shared: jax.Array,
    compress_ratio: int,
    token_topk: int,
    norm_eps: float,
    rotary_dim: int,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    compressed_slot: int = 0,
    main_slot: int = -1,
    max_query_len: int = 1,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``pooled_qsa_shared_rows_step`` without indexer state (main K/V write only)."""
    return _pooled_qsa(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        k_scale,
        v_scale,
        compressed_slot,
        main_slot,
        max_query_len=max_query_len,
        rows=rows,
        shared=shared,
        index_state=False,
    )


def pooled_qsa_shared_dcp_noidx_step(
    qgate: jax.Array,
    key: jax.Array,
    value: jax.Array,
    index_qk: jax.Array,
    nq: jax.Array,
    nk: jax.Array,
    niq: jax.Array,
    nik: jax.Array,
    positions: jax.Array,
    trig: jax.Array,
    pool: jax.Array,
    starts: jax.Array,
    context: jax.Array,
    ring_ids: jax.Array,
    main_table: jax.Array,
    compressed_table: jax.Array,
    shared: jax.Array,
    dcp_rank: jax.Array,
    compress_ratio: int,
    token_topk: int,
    norm_eps: float,
    rotary_dim: int,
    dcp_size: int = 2,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    compressed_slot: int = 0,
    main_slot: int = -1,
    max_query_len: int = 1,
    compressed_dcp: bool = False,
    need_selected: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """``pooled_qsa_shared_dcp_step`` without indexer state (main K/V only)."""
    return _pooled_qsa(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        k_scale,
        v_scale,
        compressed_slot,
        main_slot,
        max_query_len=max_query_len,
        shared=shared,
        dcp=(dcp_rank, dcp_size),
        compressed_dcp=compressed_dcp,
        index_state=False,
        need_selected=need_selected,
    )


def pooled_qsa_shared_rows_dcp_noidx_step(
    qgate: jax.Array,
    key: jax.Array,
    value: jax.Array,
    index_qk: jax.Array,
    nq: jax.Array,
    nk: jax.Array,
    niq: jax.Array,
    nik: jax.Array,
    positions: jax.Array,
    trig: jax.Array,
    pool: jax.Array,
    starts: jax.Array,
    context: jax.Array,
    ring_ids: jax.Array,
    main_table: jax.Array,
    compressed_table: jax.Array,
    rows: jax.Array,
    shared: jax.Array,
    dcp_rank: jax.Array,
    compress_ratio: int,
    token_topk: int,
    norm_eps: float,
    rotary_dim: int,
    dcp_size: int = 2,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    compressed_slot: int = 0,
    main_slot: int = -1,
    max_query_len: int = 1,
    compressed_dcp: bool = False,
    q_already_picked: bool = False,
    need_selected: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """``pooled_qsa_shared_rows_dcp_step`` without indexer state (main K/V only)."""
    return _pooled_qsa(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        k_scale,
        v_scale,
        compressed_slot,
        main_slot,
        max_query_len=max_query_len,
        rows=rows,
        shared=shared,
        dcp=(dcp_rank, dcp_size),
        compressed_dcp=compressed_dcp,
        index_state=False,
        q_already_picked=q_already_picked,
        need_selected=need_selected,
    )


def pooled_qsa_select_step(
    qgate: jax.Array,
    key: jax.Array,
    value: jax.Array,
    index_qk: jax.Array,
    nq: jax.Array,
    nk: jax.Array,
    niq: jax.Array,
    nik: jax.Array,
    positions: jax.Array,
    trig: jax.Array,
    pool: jax.Array,
    starts: jax.Array,
    context: jax.Array,
    ring_ids: jax.Array,
    main_table: jax.Array,
    compressed_table: jax.Array,
    compress_ratio: int,
    token_topk: int,
    norm_eps: float,
    rotary_dim: int,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    compressed_slot: int = 0,
    main_slot: int = -1,
    max_query_len: int = 1,
) -> tuple[jax.Array, ...]:
    """``pooled_qsa_step`` up to the indexer: ``(pool, q, gate, pages, kv_lens)``.

    One QSA layer over the unified pool.

    ``main_slot`` >= 0 selects this layer's KV head pair in main KV pages
    shared by two layers (``pool_layout.pooled_cache_specs``); the default -1
    keeps the layer's whole-row pages.
    """
    return _pooled_qsa(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        k_scale,
        v_scale,
        compressed_slot,
        main_slot,
        max_query_len=max_query_len,
        select_only=True,
    )


def pooled_qsa_rows_step(
    qgate: jax.Array,
    key: jax.Array,
    value: jax.Array,
    index_qk: jax.Array,
    nq: jax.Array,
    nk: jax.Array,
    niq: jax.Array,
    nik: jax.Array,
    positions: jax.Array,
    trig: jax.Array,
    pool: jax.Array,
    starts: jax.Array,
    context: jax.Array,
    ring_ids: jax.Array,
    main_table: jax.Array,
    compressed_table: jax.Array,
    rows: jax.Array,
    compress_ratio: int,
    token_topk: int,
    norm_eps: float,
    rotary_dim: int,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    compressed_slot: int = 0,
    main_slot: int = -1,
    max_query_len: int = 1,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``pooled_qsa_step`` that attends only token ``rows`` (-1: none).

    Every token's KV, compressed key and ring state is written as in
    ``pooled_qsa_step``; the output and selected tokens cover ``rows`` only.
    An MTP draft's first step needs attention only at each request's last
    token, while later draft steps read the whole step's cache entries.
    """
    return _pooled_qsa(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        k_scale,
        v_scale,
        compressed_slot,
        main_slot,
        max_query_len=max_query_len,
        rows=rows,
    )
