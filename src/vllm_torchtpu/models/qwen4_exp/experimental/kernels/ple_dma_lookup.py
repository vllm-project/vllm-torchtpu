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
"""Owned-only tile-aligned TensorCore HBM->VMEM async DMA PLE raw lookup."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.logger import init_logger

from .. import envs

logger = init_logger(__name__)

RING_SLOTS = 16
MAX_DMA_LOOKUP_TOKENS = 1024
_DMA_LOOKUP_LOGGED: set[tuple[int, int, int]] = set()


def ple_fast_dma_prefetch_enabled() -> bool:
    """Return True when VLLM_TPU_PLE_FAST_DMA_PREFETCH is enabled."""
    return bool(envs.VLLM_TPU_PLE_FAST_DMA_PREFETCH)


def ple_tile_rows_for_itemsize(itemsize: int) -> int:
    """Native TPU HBM 2D row-tile height (8 sublanes * 32-bit packing)."""
    return 8 * (4 // itemsize)


def ple_dma_lookup_supported(
    table: jax.Array, ids: jax.Array, *, head_dim: int
) -> bool:
    """Check whether (table, ids, head_dim) can run on q38_ple_dma_lookup."""
    if table.ndim != 2 or table.shape[-1] != 128 or ids.ndim != 2:
        return False
    token_count, heads = int(ids.shape[0]), int(ids.shape[1])
    if token_count <= 0 or token_count > MAX_DMA_LOOKUP_TOKENS or heads <= 0:
        return False
    itemsize = int(jnp.dtype(table.dtype).itemsize)
    if itemsize not in (1, 2):
        return False
    if head_dim <= 0 or (head_dim * itemsize) % 4 != 0:
        return False
    alignment = math.gcd(head_dim, 128)
    segment_count = math.ceil((head_dim + 128 - alignment) / 128)
    return segment_count in (1, 2)


def _record_dma_lookup(token_count: int, heads: int, head_dim: int) -> None:
    key = (token_count, heads, head_dim)
    if key in _DMA_LOOKUP_LOGGED:
        return
    _DMA_LOOKUP_LOGGED.add(key)
    logger.info(
        "PLE fast DMA lookup traced for %d tokens x %d heads (head_dim=%d, ring=%d)",
        token_count,
        heads,
        head_dim,
        RING_SLOTS,
    )


def _extract_row_u32(tile_ref, row_in_tile: jax.Array, *, packing: int) -> jax.Array:
    """Extract one 128-element segment from a (tile_rows, 128) VMEM tile
    into u32[128]."""
    tile_u32 = pltpu.bitcast(tile_ref[...], jnp.uint32)
    sub8 = row_in_tile // packing
    rem = row_in_tile % packing
    iota8 = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    tile_i32 = jax.lax.bitcast_convert_type(tile_u32, jnp.int32)
    word_i32 = jnp.sum(jnp.where(iota8 == sub8, tile_i32, jnp.int32(0)), axis=0)
    word = jax.lax.bitcast_convert_type(word_i32, jnp.uint32)
    if packing == 4:
        return (word >> (rem.astype(jnp.uint32) * jnp.uint32(8))) & jnp.uint32(0xFF)
    if packing == 2:
        return (word >> (rem.astype(jnp.uint32) * jnp.uint32(16))) & jnp.uint32(0xFFFF)
    return word


def _pack_elements_to_u32(
    v0: jax.Array,
    v1: jax.Array | None,
    offset_elems: jax.Array,
    *,
    head_dim: int,
    itemsize: int,
) -> jax.Array:
    """Slice ``head_dim`` elements starting at ``offset_elems`` and pack into
    u32[128]."""
    alignment = math.gcd(head_dim, 128)
    lanes = jax.lax.broadcasted_iota(jnp.int32, (128,), 0)
    rem_hi = max(0, head_dim - 128)

    def _slice_from_pair(start: int) -> jax.Array:
        if start == 0:
            lo = v0
            hi = v1 if v1 is not None else jnp.zeros_like(v0)
        else:
            lo = jnp.roll(v0, -start)
            if v1 is not None:
                v1_in_lo = jnp.roll(v1, 128 - start)
                lo = jnp.where(lanes < (128 - start), lo, v1_in_lo)
                hi = jnp.roll(v1, -start)
            else:
                lo = jnp.where(lanes < (128 - start), lo, jnp.uint32(0))
                hi = jnp.zeros_like(v0)
        lo = jnp.where(lanes < min(head_dim, 128), lo, jnp.uint32(0))
        hi = jnp.where(lanes < rem_hi, hi, jnp.uint32(0))
        if itemsize == 1:

            def _pack_u8(vec: jax.Array) -> jax.Array:
                r4 = vec.reshape(32, 4)
                w32 = (
                    r4[:, 0]
                    | (r4[:, 1] << jnp.uint32(8))
                    | (r4[:, 2] << jnp.uint32(16))
                    | (r4[:, 3] << jnp.uint32(24))
                )
                return jnp.pad(w32, (0, 96))

            w0 = _pack_u8(lo)
            if rem_hi == 0:
                return w0
            w1 = _pack_u8(hi)
            n1 = (rem_hi + 3) // 4
            return jnp.where(
                lanes < 32,
                w0,
                jnp.where(lanes < 32 + n1, jnp.roll(w1, 32), jnp.uint32(0)),
            )

        def _pack_u16(vec: jax.Array) -> jax.Array:
            r2 = vec.reshape(64, 2)
            w32 = r2[:, 0] | (r2[:, 1] << jnp.uint32(16))
            return jnp.pad(w32, (0, 64))

        w0 = _pack_u16(lo)
        if rem_hi == 0:
            return w0
        w1 = _pack_u16(hi)
        n1 = (rem_hi + 1) // 2
        return jnp.where(
            lanes < 64,
            w0,
            jnp.where(lanes < 64 + n1, jnp.roll(w1, 64), jnp.uint32(0)),
        )

    res = _slice_from_pair(0)
    for start in range(alignment, 128, alignment):
        res = jnp.where(offset_elems == start, _slice_from_pair(start), res)
    return res


def ple_dma_lookup_raw(
    table: jax.Array,
    ids: jax.Array,
    vocab_start: jax.Array | int,
    *,
    local_rows: int,
    head_dim: int,
    interpret: bool = False,
) -> jax.Array:
    """Owner-masked integer bits [T, heads * head_dim] via sliding-ring HBM->VMEM DMA.

    Scans query IDs directly in SMEM with zero external XLA gather/scatter/while ops
    and zero SparseCore offload, issuing 4 KiB tile-aligned async HBM->VMEM copies
    exclusively for rows owned by this TP shard across a 16-slot sliding ring.
    """
    token_count, heads = int(ids.shape[0]), int(ids.shape[1])
    embedding_dim = heads * head_dim
    carrier = jnp.int16 if table.dtype == jnp.int16 else jnp.int8
    if token_count == 0:
        return jnp.zeros((0, embedding_dim), carrier)

    _record_dma_lookup(token_count, heads, head_dim)

    dtype = table.dtype
    itemsize = int(jnp.dtype(dtype).itemsize)
    packing = 4 // itemsize
    tile_rows = 8 * packing
    alignment = math.gcd(head_dim, 128)
    rows_per_group = 128 // alignment
    segments_per_group = head_dim // alignment
    segment_count = math.ceil((head_dim + 128 - alignment) / 128)
    words_per_query = (head_dim * itemsize) // 4

    num_segments = int(table.shape[0])
    rem_seg = (-num_segments) % tile_rows
    if rem_seg:
        table = jnp.pad(table, ((0, rem_seg), (0, 0)))
    num_tiles = int(table.shape[0]) // tile_rows
    table_tiles = table.reshape(num_tiles, tile_rows, 128)

    ids_flat = ids.reshape(-1).astype(jnp.int32)
    q_count = int(ids_flat.shape[0])
    q_pad8 = ((q_count + 7) // 8) * 8
    vstart_1d = jnp.asarray(vocab_start, jnp.int32).reshape(1)

    def _kernel(
        ids_ref,
        vstart_ref,
        tbl_ref,
        out_u32_ref,
        sq_ref,
        sseg_ref,
        soff_ref,
        cnt_ref,
        ring0_ref,
        ring1_ref,
        sem0,
        sem1,
    ):
        iota8 = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)
        col_mask = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 1) < words_per_query

        def _zero_blk(b, _):
            out_u32_ref[pl.ds(pl.multiple_of(b * 8, 8), 8), :] = jnp.zeros(
                (8, 128), jnp.uint32
            )

        jax.lax.fori_loop(0, q_pad8 // 8, _zero_blk, None)
        cnt_ref[0] = jnp.int32(0)
        v_start = vstart_ref[0]

        def _write_packed(q_i: jax.Array, packed: jax.Array) -> None:
            blk8 = (q_i // 8) * 8
            sub_q = q_i % 8
            cur = out_u32_ref[pl.ds(pl.multiple_of(blk8, 8), 8), :]
            out_u32_ref[pl.ds(pl.multiple_of(blk8, 8), 8), :] = jnp.where(
                (iota8 == sub_q) & col_mask,
                jnp.broadcast_to(packed, (8, 128)),
                cur,
            )

        def _drain_slot(s: jax.Array) -> None:
            q_i = sq_ref[s]
            seg0 = sseg_ref[s]
            off_i = soff_ref[s]
            t0 = seg0 // tile_rows
            r0 = seg0 % tile_rows
            if segment_count == 1:
                pltpu.make_async_copy(
                    tbl_ref.at[t0], ring0_ref.at[s], sem0.at[s]
                ).wait()
                v0 = _extract_row_u32(ring0_ref.at[s], r0, packing=packing)
                packed = _pack_elements_to_u32(
                    v0, None, off_i, head_dim=head_dim, itemsize=itemsize
                )
                _write_packed(q_i, packed)
            else:
                t1 = (seg0 + 1) // tile_rows
                r1 = (seg0 + 1) % tile_rows

                @pl.when(t1 == t0)
                def _same():
                    pltpu.make_async_copy(
                        tbl_ref.at[t0], ring0_ref.at[s], sem0.at[s]
                    ).wait()
                    v0 = _extract_row_u32(ring0_ref.at[s], r0, packing=packing)
                    v1 = _extract_row_u32(ring0_ref.at[s], r1, packing=packing)
                    packed = _pack_elements_to_u32(
                        v0, v1, off_i, head_dim=head_dim, itemsize=itemsize
                    )
                    _write_packed(q_i, packed)

                @pl.when(t1 != t0)
                def _cross():
                    pltpu.make_async_copy(
                        tbl_ref.at[t0], ring0_ref.at[s], sem0.at[s]
                    ).wait()
                    pltpu.make_async_copy(
                        tbl_ref.at[t1], ring1_ref.at[s], sem1.at[s]
                    ).wait()
                    v0 = _extract_row_u32(ring0_ref.at[s], r0, packing=packing)
                    v1 = _extract_row_u32(ring1_ref.at[s], r1, packing=packing)
                    packed = _pack_elements_to_u32(
                        v0, v1, off_i, head_dim=head_dim, itemsize=itemsize
                    )
                    _write_packed(q_i, packed)

        def _scan_q(q, _):
            raw_id = ids_ref[q]
            local_id = raw_id - v_start
            is_owned = (raw_id >= v_start) & (local_id < local_rows)

            @pl.when(is_owned)
            def _on_owned():
                k = cnt_ref[0]
                s = k % RING_SLOTS

                @pl.when(k >= RING_SLOTS)
                def _retire():
                    _drain_slot(s)

                in_grp = local_id % rows_per_group
                e_off = in_grp * head_dim
                seg0 = (local_id // rows_per_group) * segments_per_group + (
                    e_off // 128
                )
                off_i = e_off % 128
                sq_ref[s] = q
                sseg_ref[s] = seg0
                soff_ref[s] = off_i
                t0 = seg0 // tile_rows
                pltpu.make_async_copy(
                    tbl_ref.at[t0], ring0_ref.at[s], sem0.at[s]
                ).start()
                if segment_count == 2:
                    t1 = (seg0 + 1) // tile_rows

                    @pl.when(t1 != t0)
                    def _issue1():
                        pltpu.make_async_copy(
                            tbl_ref.at[t1], ring1_ref.at[s], sem1.at[s]
                        ).start()

                cnt_ref[0] = k + jnp.int32(1)

        jax.lax.fori_loop(0, q_count, _scan_q, None)

        tot = cnt_ref[0]
        start_rem = jnp.maximum(jnp.int32(0), tot - jnp.int32(RING_SLOTS))

        def _epilogue(k, _):
            _drain_slot(k % RING_SLOTS)

        jax.lax.fori_loop(start_rem, tot, _epilogue, None)

    out_u32 = pl.pallas_call(
        _kernel,
        name="q38_ple_dma_lookup",
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(),
            in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
            out_specs=pl.BlockSpec(
                (q_pad8, 128), lambda *_: (0, 0), memory_space=pltpu.VMEM
            ),
            scratch_shapes=[
                pltpu.SMEM((RING_SLOTS,), jnp.int32),
                pltpu.SMEM((RING_SLOTS,), jnp.int32),
                pltpu.SMEM((RING_SLOTS,), jnp.int32),
                pltpu.SMEM((1,), jnp.int32),
                pltpu.VMEM((RING_SLOTS, tile_rows, 128), dtype),
                pltpu.VMEM((RING_SLOTS, tile_rows, 128), dtype),
                pltpu.SemaphoreType.DMA((RING_SLOTS,)),
                pltpu.SemaphoreType.DMA((RING_SLOTS,)),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct((q_pad8, 128), jnp.uint32),
        interpret=interpret,
    )(ids_flat, vstart_1d, table_tiles)

    trimmed = out_u32[:q_count, :words_per_query]
    if itemsize == 1:
        b0 = (trimmed & jnp.uint32(0xFF)).astype(jnp.uint8)
        b1 = ((trimmed >> jnp.uint32(8)) & jnp.uint32(0xFF)).astype(jnp.uint8)
        b2 = ((trimmed >> jnp.uint32(16)) & jnp.uint32(0xFF)).astype(jnp.uint8)
        b3 = ((trimmed >> jnp.uint32(24)) & jnp.uint32(0xFF)).astype(jnp.uint8)
        raw = jnp.stack([b0, b1, b2, b3], axis=-1).reshape(token_count, embedding_dim)
    else:
        h0 = (trimmed & jnp.uint32(0xFFFF)).astype(jnp.uint16)
        h1 = ((trimmed >> jnp.uint32(16)) & jnp.uint32(0xFFFF)).astype(jnp.uint16)
        raw = jnp.stack([h0, h1], axis=-1).reshape(token_count, embedding_dim)
    return jax.lax.bitcast_convert_type(raw, carrier)
