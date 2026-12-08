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
"""Left-pack the merged DCP top-k winners that one rank owns, on SparseCore."""

import functools
from collections.abc import Callable
from typing import Any, cast

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

SCAN_UNROLL = 8


def _pack_body(
    merged_hbm,  # i32[padded_b * width]
    out_hbm,  # i32[padded_b * width]
    rowbuf_vmem,  # i32[width + lanes]
    *,
    b: int,
    width: int,
    num_waves: int,
    lanes: int,
    num_cores: int,
    num_subcores: int,
):
    flat = lax.axis_index("core") * num_subcores + lax.axis_index("subcore")
    chunks = width // lanes

    def pipeline_step(merged_vmem, out_vmem):
        row = pl.program_id(0) * (num_cores * num_subcores) + flat

        def fill(i):
            rowbuf_vmem[pl.ds(i * lanes, lanes)] = jnp.full((lanes,), -1, jnp.int32)

        # Pad up front; the scan below only overwrites the owned prefix.
        plsc.parallel_loop(0, chunks, unroll=4)(fill)

        def emit(i, woff):
            g = merged_vmem[pl.ds(i * lanes, lanes)]
            owned = g >= 0
            plsc.store_compressed(rowbuf_vmem.at[pl.ds(woff, lanes)], g, mask=owned)
            return woff + plsc.all_reduce_population_count(owned)[0]

        # `woff` is carried, so this is a sequential scan: winners land in
        # ascending column order and `woff <= width` because at most every
        # entry is owned. That bound is what makes truncation impossible.
        plsc.parallel_loop(
            0,
            jnp.where(row < b, chunks, 0),
            unroll=SCAN_UNROLL,
            carry=jnp.int32(0),
        )(emit)

        def copy_out(i):
            out_vmem[pl.ds(i * lanes, lanes)] = rowbuf_vmem[pl.ds(i * lanes, lanes)]

        plsc.parallel_loop(0, chunks, unroll=4)(copy_out)

    cores_per_chip = num_cores * num_subcores
    buf_count = 1 if num_waves == 1 else 2
    in_specs = (
        pl.BlockSpec(
            (width,),
            lambda w: (w * cores_per_chip + flat,),
            pipeline_mode=pl.Buffered(buf_count),
        ),
    )
    out_specs = pl.BlockSpec(
        (width,),
        lambda w: (w * cores_per_chip + flat,),
        pipeline_mode=pl.Buffered(buf_count),
    )
    pltpu.emit_pipeline(
        pipeline_step, grid=(num_waves,), in_specs=in_specs, out_specs=out_specs
    )(merged_hbm, out_hbm)


def _gather_and_pack_body(
    slots_hbm,  # i32[padded_b * width]
    idxs_hbm,  # i32[padded_b * width]
    rank_hbm,  # i32[padded_b * lanes]
    out_hbm,  # i32[padded_b * width]
    rowbuf_vmem,  # i32[width + lanes]
    *,
    b: int,
    width: int,
    num_waves: int,
    lanes: int,
    num_cores: int,
    num_subcores: int,
):
    flat = lax.axis_index("core") * num_subcores + lax.axis_index("subcore")
    chunks = width // lanes

    def pipeline_step(slots_vmem, idxs_vmem, rank_vmem, out_vmem):
        row = pl.program_id(0) * (num_cores * num_subcores) + flat
        dcp_rank = rank_vmem[pl.ds(0, lanes)][0]
        lo = dcp_rank * width
        hi = lo + width

        def fill(i):
            rowbuf_vmem[pl.ds(i * lanes, lanes)] = jnp.full((lanes,), -1, jnp.int32)

        # Pad up front; the scan below only overwrites the owned prefix.
        plsc.parallel_loop(0, chunks, unroll=4)(fill)

        def emit(i, woff):
            slot_chunk = slots_vmem[pl.ds(i * lanes, lanes)]
            owned = (slot_chunk >= lo) & (slot_chunk < hi)
            local_col = jnp.where(owned, slot_chunk - lo, 0)
            winner_idx = plsc.load_gather(idxs_vmem, [local_col], mask=owned)
            is_valid = owned & (winner_idx >= 0)
            plsc.store_compressed(
                rowbuf_vmem.at[pl.ds(woff, lanes)], winner_idx, mask=is_valid
            )
            return woff + plsc.all_reduce_population_count(is_valid)[0]

        plsc.parallel_loop(
            0,
            jnp.where(row < b, chunks, 0),
            unroll=SCAN_UNROLL,
            carry=jnp.int32(0),
        )(emit)

        def copy_out(i):
            out_vmem[pl.ds(i * lanes, lanes)] = rowbuf_vmem[pl.ds(i * lanes, lanes)]

        plsc.parallel_loop(0, chunks, unroll=4)(copy_out)

    cores_per_chip = num_cores * num_subcores
    buf_count = 1 if num_waves == 1 else 2
    in_specs = (
        pl.BlockSpec(
            (width,),
            lambda w: (w * cores_per_chip + flat,),
            pipeline_mode=pl.Buffered(buf_count),
        ),
        pl.BlockSpec(
            (width,),
            lambda w: (w * cores_per_chip + flat,),
            pipeline_mode=pl.Buffered(buf_count),
        ),
        pl.BlockSpec(
            (lanes,),
            lambda w: (w * cores_per_chip + flat,),
            pipeline_mode=pl.Buffered(buf_count),
        ),
    )
    out_specs = pl.BlockSpec(
        (width,),
        lambda w: (w * cores_per_chip + flat,),
        pipeline_mode=pl.Buffered(buf_count),
    )
    pltpu.emit_pipeline(
        pipeline_step, grid=(num_waves,), in_specs=in_specs, out_specs=out_specs
    )(slots_hbm, idxs_hbm, rank_hbm, out_hbm)


def pack_owned_winners(
    slots: jax.Array,  # i32[num_rows, width] (slots if fused, or merged if legacy)
    idxs: jax.Array | None = None,  # i32[num_rows, width]
    dcp_rank: int | jax.Array | None = None,
) -> jax.Array:
    """Compacts non-negative rank-local winners into a `-1`-padded prefix.

    When `idxs` and `dcp_rank` are provided, performs fused SparseCore gather
    and compaction directly from `slots` and `idxs`, avoiding an intermediate
    XLA gather offload.

    Args:
      slots: i32[num_rows, width] global top-k slots (if idxs provided) or
        rank-local cache indices with `-1` in unowned slots (legacy 1-arg mode).
        `width` must be a multiple of `sc.num_lanes`.
      idxs: optional i32[num_rows, width] local candidate indices.
      dcp_rank: optional rank index along the DCP axis.

    Returns:
      i32[num_rows, width] of rank-local cache indices, prefix-packed.
    """
    b, width = slots.shape
    if slots.dtype != jnp.int32:
        raise ValueError(f"slots must be int32, got {slots.dtype}")
    if idxs is not None and idxs.dtype != jnp.int32:
        raise ValueError(f"idxs must be int32, got {idxs.dtype}")
    sc = pltpu.get_tpu_info().sparse_core
    if sc is None:
        raise NotImplementedError("SparseCore is not available")

    # Geometry off the chip: a row per subcore, a chunk per lane.
    lanes = sc.num_lanes
    rows_per_wave = sc.num_cores * sc.num_subcores
    if width % lanes != 0:
        raise ValueError(f"width ({width}) must be a multiple of {lanes}")

    num_waves = (b + rows_per_wave - 1) // rows_per_wave
    padded_b = num_waves * rows_per_wave
    mesh = plsc.VectorSubcoreMesh(
        num_cores=sc.num_cores,
        num_subcores=sc.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )

    if idxs is None:
        merged = slots
        if padded_b > b:
            # `-1`, not the default 0: 0 is a real local position.
            merged = jnp.pad(merged, ((0, padded_b - b), (0, 0)), constant_values=-1)

        out = pl.kernel(
            functools.partial(
                _pack_body,
                b=b,
                width=width,
                num_waves=num_waves,
                lanes=lanes,
                num_cores=sc.num_cores,
                num_subcores=sc.num_subcores,
            ),
            out_type=jax.ShapeDtypeStruct((padded_b * width,), jnp.int32),
            compiler_params=pltpu.CompilerParams(
                disable_bounds_checks=True, needs_layout_passes=False
            ),
            scratch_types=(pltpu.VMEM((width + lanes,), jnp.int32),),
            mesh=mesh,
            name=f"sc_pack_owned_b{b}_w{width}",
        )(merged.reshape(-1))
        return out.reshape(padded_b, width)[:b]

    if dcp_rank is None:
        raise ValueError("dcp_rank must be provided when idxs is passed")

    if padded_b > b:
        slots = jnp.pad(slots, ((0, padded_b - b), (0, 0)), constant_values=-1)
        idxs = jnp.pad(idxs, ((0, padded_b - b), (0, 0)), constant_values=-1)

    dcp_rank_arr = jnp.asarray(dcp_rank, dtype=jnp.int32).reshape(())
    rank_2d = jnp.broadcast_to(dcp_rank_arr, (padded_b, lanes))

    out = pl.kernel(
        functools.partial(
            _gather_and_pack_body,
            b=b,
            width=width,
            num_waves=num_waves,
            lanes=lanes,
            num_cores=sc.num_cores,
            num_subcores=sc.num_subcores,
        ),
        out_type=jax.ShapeDtypeStruct((padded_b * width,), jnp.int32),
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True, needs_layout_passes=False
        ),
        scratch_types=(pltpu.VMEM((width + lanes,), jnp.int32),),
        mesh=mesh,
        name=f"sc_gather_pack_owned_b{b}_w{width}",
        # pyrefly: ignore[bad-argument-count]
    )(slots.reshape(-1), idxs.reshape(-1), rank_2d.reshape(-1))
    return out.reshape(padded_b, width)[:b]


def _pack_bitmask_body(
    masks_hbm,  # i32[dcp_size * slot_words]
    idxs_hbm,  # i32[b * width]
    out_hbm,  # i32[b * width]
    idxs_buf,  # i32[buf_count * width]
    mask_buf,  # i32[buf_count * mask_words]
    rowbuf_vmem,  # i32[out_buf_count * (width + lanes)]
    sems,  # DMA((buf_count,))
    out_sems=None,  # DMA((out_buf_count,)) when out_async
    *,
    b: int,
    width: int,
    dcp_size: int,
    tokens_per_core: int,
    slot_words: int,
    num_waves: int,
    buf_count: int,
    out_async: bool,
    lanes: int,
    num_cores: int,
    num_subcores: int,
):
    flat = lax.axis_index("core") * num_subcores + lax.axis_index("subcore")
    rows_per_wave = num_cores * num_subcores
    chunks = width // lanes
    out_stride = width + lanes
    mask_words = width // 32
    word_vecs = mask_words // lanes
    tpc_pow2 = (tokens_per_core & (tokens_per_core - 1)) == 0
    tpc_shift = tokens_per_core.bit_length() - 1

    def mask_offset(row):
        if tpc_pow2:
            block_id = jnp.right_shift(row, jnp.int32(tpc_shift))
            local_t = jnp.bitwise_and(row, jnp.int32(tokens_per_core - 1))
        else:
            block_id = jnp.int32(0)
            for r in range(1, dcp_size):
                block_id = block_id + (row >= jnp.int32(r * tokens_per_core)).astype(
                    jnp.int32
                )
            local_t = row - block_id * jnp.int32(tokens_per_core)
        return pl.multiple_of(block_id * slot_words + local_t * mask_words, lanes)

    def fetch_copies(row, slot):
        idx_off = pl.multiple_of(row * width, lanes)
        m_off = mask_offset(row)
        c_idx = pltpu.make_async_copy(
            idxs_hbm.at[pl.ds(idx_off, width)],
            idxs_buf.at[pl.ds(pl.multiple_of(slot * width, lanes), width)],
            sems.at[slot],
        )
        c_mask = pltpu.make_async_copy(
            masks_hbm.at[pl.ds(m_off, mask_words)],
            mask_buf.at[pl.ds(pl.multiple_of(slot * mask_words, lanes), mask_words)],
            sems.at[slot],
        )
        return c_idx, c_mask

    def start_fetch(wave, slot):
        row = wave * rows_per_wave + flat

        @pl.when(row < b)
        def _():
            c_idx, c_mask = fetch_copies(row, slot)
            c_idx.start()
            c_mask.start()

    if out_async and num_waves > 1:
        assert out_sems is not None

        def out_copy(oslot, r):
            rb_off = pl.multiple_of(oslot * out_stride, lanes)
            dst_off = pl.multiple_of(r * width, lanes)
            return pltpu.make_async_copy(
                rowbuf_vmem.at[pl.ds(rb_off, width)],
                out_hbm.at[pl.ds(dst_off, width)],
                out_sems.at[oslot],
            )

        def init_fill(i):
            rowbuf_vmem[pl.ds(i * lanes, lanes)] = jnp.full((lanes,), -1, jnp.int32)

        start_fetch(jnp.int32(0), jnp.int32(0))
        plsc.parallel_loop(0, (2 * out_stride) // lanes, unroll=4)(init_fill)

        def wave_body_async(wave, carry):
            pend_r0, pend_w0, pend_r1, pend_w1 = carry
            slot = jnp.bitwise_and(wave, jnp.int32(1))
            next_slot = jnp.int32(1) - slot

            @pl.when(wave + 1 < num_waves)
            def _():
                start_fetch(wave + 1, next_slot)

            row = wave * rows_per_wave + flat
            active = row < b
            pend_r = jnp.where(slot == 0, pend_r0, pend_r1)
            pend_w = jnp.where(slot == 0, pend_w0, pend_w1)
            rb_base = pl.multiple_of(slot * out_stride, lanes)

            @pl.when(active & (pend_r >= 0))
            def _():
                out_copy(slot, pend_r).wait()
                dirty_chunks = jnp.minimum(
                    chunks + 1, (pend_w + 2 * lanes - 1) // lanes
                )

                def refill(i):
                    rowbuf_vmem[pl.ds(rb_base + i * lanes, lanes)] = jnp.full(
                        (lanes,), -1, jnp.int32
                    )

                plsc.parallel_loop(0, dirty_chunks, unroll=4)(refill)

            idx_base = pl.multiple_of(slot * width, lanes)
            m_base = pl.multiple_of(slot * mask_words, lanes)

            @pl.when(active)
            def _():
                c_idx, c_mask = fetch_copies(row, slot)
                c_idx.wait()
                c_mask.wait()

            # Typed so the carrying `parallel_loop` overload is picked:
            # jnp.int32(0) is untyped in the stubs.
            woff: jax.Array = jnp.int32(0)
            scan_bound = jnp.where(active, 32, 0)
            for v in range(word_vecs):
                word_vec = mask_buf[pl.ds(m_base + v * lanes, lanes)]
                chunk_base = v * 32

                def emit_bit(bit, cur_woff, wv=word_vec, cb=chunk_base):
                    idx_vec = idxs_buf[pl.ds(idx_base + (cb + bit) * lanes, lanes)]
                    bit_set = (
                        jnp.bitwise_and(jnp.right_shift(wv, bit), jnp.int32(1)) != 0
                    )
                    valid = bit_set & (idx_vec >= 0)
                    plsc.store_compressed(
                        rowbuf_vmem.at[pl.ds(rb_base + cur_woff, lanes)],
                        idx_vec,
                        mask=valid,
                    )
                    return cur_woff + plsc.all_reduce_population_count(valid)[0]

                woff = plsc.parallel_loop(
                    0, scan_bound, unroll=SCAN_UNROLL, carry=woff
                )(emit_bit)

            @pl.when(active)
            def _():
                out_copy(slot, row).start()

            new_r = jnp.where(active, row, pend_r)
            new_w = jnp.where(active, woff, pend_w)
            return (
                jnp.where(slot == 0, new_r, pend_r0),
                jnp.where(slot == 0, new_w, pend_w0),
                jnp.where(slot == 1, new_r, pend_r1),
                jnp.where(slot == 1, new_w, pend_w1),
            )

        pend_r0, _, pend_r1, _ = lax.fori_loop(
            0,
            num_waves,
            wave_body_async,
            (jnp.int32(-1), jnp.int32(0), jnp.int32(-1), jnp.int32(0)),
        )

        @pl.when(pend_r0 >= 0)
        def _():
            out_copy(jnp.int32(0), pend_r0).wait()

        @pl.when(pend_r1 >= 0)
        def _():
            out_copy(jnp.int32(1), pend_r1).wait()

        return

    def wave_body(wave, _):
        slot = jnp.bitwise_and(wave, jnp.int32(1)) if buf_count == 2 else jnp.int32(0)
        if buf_count == 2:
            next_slot = jnp.int32(1) - slot

            @pl.when(wave + 1 < num_waves)
            def _():
                start_fetch(wave + 1, next_slot)

        row = wave * rows_per_wave + flat

        @pl.when(row < b)
        def _():
            c_idx, c_mask = fetch_copies(row, slot)
            c_idx.wait()
            c_mask.wait()

            def fill(i):
                rowbuf_vmem[pl.ds(i * lanes, lanes)] = jnp.full((lanes,), -1, jnp.int32)

            plsc.parallel_loop(0, chunks, unroll=4)(fill)

            idx_base = pl.multiple_of(slot * width, lanes)
            m_base = pl.multiple_of(slot * mask_words, lanes)
            # Typed so the carrying `parallel_loop` overload is picked.
            woff: jax.Array = jnp.int32(0)
            for v in range(word_vecs):
                word_vec = mask_buf[pl.ds(m_base + v * lanes, lanes)]
                chunk_base = v * 32

                def emit_bit(bit, cur_woff, wv=word_vec, cb=chunk_base):
                    idx_vec = idxs_buf[pl.ds(idx_base + (cb + bit) * lanes, lanes)]
                    bit_set = (
                        jnp.bitwise_and(jnp.right_shift(wv, bit), jnp.int32(1)) != 0
                    )
                    valid = bit_set & (idx_vec >= 0)
                    plsc.store_compressed(
                        rowbuf_vmem.at[pl.ds(cur_woff, lanes)],
                        idx_vec,
                        mask=valid,
                    )
                    return cur_woff + plsc.all_reduce_population_count(valid)[0]

                woff = plsc.parallel_loop(0, 32, unroll=SCAN_UNROLL, carry=woff)(
                    emit_bit
                )

            out_off = pl.multiple_of(row * width, lanes)
            pltpu.sync_copy(
                rowbuf_vmem.at[pl.ds(0, width)],
                out_hbm.at[pl.ds(out_off, width)],
            )

        return None

    start_fetch(jnp.int32(0), jnp.int32(0))
    lax.fori_loop(0, num_waves, wave_body, None)


def pack_owned_winners_bitmask(
    masks_1d: jax.Array,  # i32[dcp_size * slot_words]
    idxs: jax.Array,  # i32[T, width]
    *,
    dcp_size: int,
    tokens_per_core: int,
    slot_words: int,
) -> jax.Array:  # i32[T, width]
    """Compacts owned rank-local winners using lane-packed bitmasks sequentially.

    `masks_1d` holds `dcp_size` blocks of `slot_words` int32 words; block `d`
    holds `tokens_per_core` rows of `width // 32` words for global tokens
    `[d * tokens_per_core, (d + 1) * tokens_per_core)`. Bit `b` of lane `l` in
    word vector `v` marks whether local candidate `(v * 32 + b) * 16 + l` won
    the global top-k. Winners are emitted in strictly ascending local slot
    order, `-1` suffix-padded, bitwise identical to `pack_owned_winners`.
    """
    b, width = idxs.shape
    if masks_1d.dtype != jnp.int32 or idxs.dtype != jnp.int32:
        raise ValueError(
            f"masks_1d and idxs must be int32, got {masks_1d.dtype} and {idxs.dtype}"
        )
    if b != dcp_size * tokens_per_core:
        raise ValueError(f"Expected idxs rows {dcp_size * tokens_per_core}, got {b}")
    sc = pltpu.get_tpu_info().sparse_core
    if sc is None:
        raise NotImplementedError("SparseCore is not available")
    lanes = sc.num_lanes
    if width % (32 * lanes) != 0:
        raise ValueError(f"width ({width}) must be a multiple of {32 * lanes}")
    mask_words = width // 32
    if slot_words < tokens_per_core * mask_words or slot_words % lanes != 0:
        raise ValueError(
            f"Invalid slot_words={slot_words} for "
            f"tokens_per_core={tokens_per_core}, mask_words={mask_words}"
        )
    if masks_1d.shape != (dcp_size * slot_words,):
        raise ValueError(
            f"Expected masks_1d shape {(dcp_size * slot_words,)}, got {masks_1d.shape}"
        )

    rows_per_wave = sc.num_cores * sc.num_subcores
    num_waves = (b + rows_per_wave - 1) // rows_per_wave
    buf_count = 1 if num_waves == 1 else 2
    out_async = num_waves > 1
    out_buf_count = 2 if out_async else 1
    mesh = plsc.VectorSubcoreMesh(
        num_cores=sc.num_cores,
        num_subcores=sc.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )
    scratch_types: tuple[Any, ...] = (
        pltpu.VMEM((buf_count * width,), jnp.int32),
        pltpu.VMEM((buf_count * mask_words,), jnp.int32),
        pltpu.VMEM((out_buf_count * (width + lanes),), jnp.int32),
        pltpu.SemaphoreType.DMA((buf_count,)),
    )
    if out_async:
        scratch_types = scratch_types + (pltpu.SemaphoreType.DMA((2,)),)
    # pl.kernel is unannotated and its inferred return includes the one-argument
    # decorator-mode lambda; with `body` given it returns the kernel callable.
    kernel = cast(
        Callable[..., jax.Array],
        pl.kernel(
            functools.partial(
                _pack_bitmask_body,
                b=b,
                width=width,
                dcp_size=dcp_size,
                tokens_per_core=tokens_per_core,
                slot_words=slot_words,
                num_waves=num_waves,
                buf_count=buf_count,
                out_async=out_async,
                lanes=lanes,
                num_cores=sc.num_cores,
                num_subcores=sc.num_subcores,
            ),
            out_type=jax.ShapeDtypeStruct((b * width,), jnp.int32),
            compiler_params=pltpu.CompilerParams(
                disable_bounds_checks=True, needs_layout_passes=False
            ),
            scratch_types=scratch_types,
            mesh=mesh,
            name=f"sc_pack_bitmask_b{b}_w{width}",
        ),
    )
    out = kernel(masks_1d, idxs.reshape(-1))
    return out.reshape(b, width)
