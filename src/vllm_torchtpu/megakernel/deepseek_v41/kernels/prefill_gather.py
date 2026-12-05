# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The selected records of one rank's own rows, gathered once per index group
for the prefill attention core (its ``words`` / ``scales`` operands).

Each own row selected up to 512 logical record ids of its piece, ascending
(``sel`` [rows, 512] int32, ``count`` valid, the first ``split`` of them
below the piece's first window id ``lo_k``): pool ids come from the record
pool (page table entry ``i // P``, column ``i % P``), window ids from the
window's records in slot order (``win_rec[s]`` row ``i - shift_k``, its
scale ``win_rec_scale[s]`` flat element ``i - shift_k``). One SparseCore
gather moves them
(the stock ``gather_csa2_kv_sc`` with the window records as one more bank
after the pool's banks), entries past the count zero, so the row's records
are those the stock gather gives after the window's records were published.
:func:`gather_logical` translates the ids inside that gather;
:func:`physical_ids` + :func:`gather` are its reference.
"""

from __future__ import annotations

from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

TOPK = 512


def physical_ids(
    sel, count, split, piece, tables, shift, *, page: int, pool_records: int
):
    """[rows, 512] int32 ids into the concatenated banks (pool records, then
    window slots), -1 past the count. ``piece`` [rows] the row's piece (-1:
    padding), ``tables`` [pieces, columns] the pieces' record page tables
    (pool page of logical page ``c``; records per page ``page``), ``shift``
    [pieces] the pieces' slot shift (window slot of id ``i`` is ``i -
    shift``)."""
    j = jnp.arange(TOPK, dtype=jnp.int32)[None, :]
    k = jnp.maximum(piece, 0)[:, None]
    ids = jnp.maximum(sel, 0)
    columns = tables.shape[1]
    column = jnp.minimum(ids // page, columns - 1)
    # The row's page table, then a compare-select per column: XLA lowers a
    # scalar-indexed gather of [rows, 512] entries one index at a time.
    row_table = tables[k[:, 0]]

    def pick(c, acc):
        return acc + jnp.where(
            column == c, lax.dynamic_slice_in_dim(row_table, c, 1, 1), 0
        )

    pool_page = lax.fori_loop(0, columns, pick, jnp.zeros_like(column))
    pool = pool_page * page + ids % page
    window = pool_records + ids - shift[k]
    out = jnp.where(j < split[:, None], pool, window)
    valid = (j < count[:, None]) & (piece[:, None] >= 0)
    return jnp.where(valid, out, -1).astype(jnp.int32)


def gather(word_banks, scale_banks, ids):
    """``(words [rows, 512, 128] int32, scales [rows, 512] FP32)`` of
    ``ids`` [rows, 512] into the concatenated banks (``word_banks`` int32
    [n_k, 128], ``scale_banks`` FP32 [n_k]); -1 gives zeros. The stock
    SparseCore gather, generalized to any number of banks."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.experimental.pallas import tpu_sc as plsc

    words, scales = tuple(word_banks), tuple(scale_banks)
    info = pltpu.get_tpu_info().sparse_core
    assert info is not None
    lanes = info.num_lanes
    cores = info.num_cores * info.num_subcores
    streams, subchunks = (4 if len(words) == 1 else 2), TOPK // lanes
    block = cores * lanes * subchunks
    count = ids.size
    padding = -count % block
    indices = jnp.pad(ids.reshape(-1), (0, padding), constant_values=-1)
    bounds = np.cumsum([0] + [w.shape[0] for w in words]).tolist()
    mesh = plsc.VectorSubcoreMesh(
        num_cores=info.num_cores,
        num_subcores=info.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )

    def kernel(
        word_refs,
        scale_refs,
        ids_ref,
        word_out,
        scale_out,
        word_buf,
        scale_buf,
        read_sem,
        write_sem,
    ):
        core = jax.lax.axis_index((mesh.core_axis_name, mesh.subcore_axis_name))
        steps = subchunks // streams

        def outer(ids_block):
            base = (pl.program_id(0) * cores + core) * subchunks * lanes

            def fetch(step, wait=False):
                slot = step % 2
                for stream in range(streams):
                    selected = ids_block[
                        pl.ds((step * streams + stream) * lanes, lanes)
                    ]
                    if not wait:
                        word_buf[slot, stream] = jnp.zeros((lanes, 128), jnp.int32)
                        scale_buf[slot, stream] = jnp.zeros((lanes,), jnp.float32)
                    for bank in range(len(words)):
                        own = (selected >= bounds[bank]) & (selected < bounds[bank + 1])
                        local = selected - bounds[bank]
                        indexed = plsc.Indices(
                            jnp.where(own, local, -1), ignored_value=-1
                        )
                        for kind, (src, dst) in enumerate(
                            ((word_refs[bank], word_buf), (scale_refs[bank], scale_buf))
                        ):
                            copy = pltpu.make_async_copy(
                                src.at[indexed],
                                dst.at[slot, stream],
                                read_sem.at[slot, bank, stream, kind],
                            )
                            if wait:
                                copy.wait()
                            else:
                                copy.start()

            def step(index, _):
                slot = index % 2
                fetch(index, wait=True)

                @pl.when(index + 1 < steps)
                def _():
                    fetch(index + 1)

                copies = []
                for stream in range(streams):
                    offset = base + (index * streams + stream) * lanes
                    for kind, (src, dst) in enumerate(
                        ((word_buf, word_out), (scale_buf, scale_out))
                    ):
                        copy = pltpu.make_async_copy(
                            src.at[slot, stream],
                            dst.at[pl.ds(offset, lanes)],
                            write_sem.at[stream, kind],
                        )
                        copy.start()
                        copies.append(copy)
                for copy in copies:
                    copy.wait()

            fetch(jnp.int32(0))
            jax.lax.fori_loop(0, steps, step, None)

        pltpu.emit_pipeline(
            outer,
            grid=((count + padding) // block,),
            in_specs=(
                pl.BlockSpec((lanes * subchunks,), lambda b: (b * cores + core,)),
            ),
        )(ids_ref)

    out, scale_out = cast(
        tuple[jax.Array, jax.Array],
        pl.kernel(
            kernel,
            out_type=(
                jax.ShapeDtypeStruct((count + padding, 128), jnp.int32),
                jax.ShapeDtypeStruct((count + padding,), jnp.float32),
            ),
            scratch_types=(
                pltpu.VMEM((2, streams, lanes, 128), jnp.int32),
                pltpu.VMEM((2, streams, lanes), jnp.float32),
                pltpu.SemaphoreType.DMA((2, len(words), streams, 2)),
                pltpu.SemaphoreType.DMA((streams, 2)),
            ),
            compiler_params=pltpu.CompilerParams(
                use_tc_tiling_on_sc=False,
                needs_layout_passes=True,
                disable_bounds_checks=True,
            ),
            mesh=mesh,
            name="dsv41_prefill_record_gather",
        )(
            words,
            # pyrefly: ignore[bad-argument-count]
            scales,
            indices,
        ),
    )
    return (
        out[:count].reshape(*ids.shape, 128),
        scale_out[:count].reshape(ids.shape),
    )


def gather_logical(
    word_banks,
    scale_banks,
    sel,
    count,
    split,
    piece,
    tables,
    shift,
    *,
    page: int,
    pool_records: int,
    depth: int = 8,
    streams: int = 2,
    rotate: bool = True,
    skip: bool = True,
    stage: bool = True,
    return_ids: bool = False,
):
    """:func:`gather` of :func:`physical_ids` (same arguments, same results)
    in one SparseCore pass, the page lookup an indexed load from the row's
    page table in the vector subcore's memory. The last bank holds the
    window records, the others the pool (``pool_records`` rows).

    ``stage``: each SparseCore first copies the window records into its
    shared memory (when they fit beside the subcores' own buffers) and
    gathers window ids from there: every row of a piece reads the piece's
    window records, and reads of one HBM block serialize. Each vector
    subcore then takes rows ``core, core + cores, ...``. It loads the rows'
    ``count`` / ``split`` / ``piece`` and the pieces' ``shift`` once, then
    per row, one row ahead of the gather: the selection, the piece's page
    table row (``tables`` [pieces, columns], loaded when the piece changes)
    and the 512 translated ids. The gather is one pipeline over all of the
    subcore's rows, ``depth`` steps of ``streams`` x 16 ids in flight, one
    DMA semaphore per step and source (HBM, shared memory). ``skip`` issues
    a bank's copies only for the 16 ids that hold some of its rows, zeroes
    only partial steps and writes a zero block for steps past the count.
    Scales land in a row buffer written once per row; each row's count and
    split sit in the subcore's scalar memory. ``rotate`` starts each
    subcore's rows at a different step, so subcores whose rows select the
    same ids read different records at a time. ``return_ids`` also returns
    the translated ids [rows, 512] (gates)."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.experimental.pallas import tpu_sc as plsc

    if page & (page - 1):
        raise ValueError("page must be a power of two")
    words, scales = tuple(word_banks), tuple(scale_banks)
    banks = len(words)
    bounds = np.cumsum([0] + [w.shape[0] for w in words]).tolist()
    if banks < 2 or bounds[-2] != pool_records:
        raise ValueError("banks: the pool's, then the window's")
    info = pltpu.get_tpu_info().sparse_core
    assert info is not None
    lanes = info.num_lanes
    cores = info.num_cores * info.num_subcores
    rows = sel.shape[0]
    pieces, columns = tables.shape
    chunks = TOPK // lanes
    steps = chunks // streams
    if steps * streams != chunks or steps & (steps - 1) or not 1 <= depth - 1 < steps:
        raise ValueError(
            f"streams must divide {chunks}, depth in [2, {chunks // streams}]"
        )
    subcores = info.num_subcores
    window_rows = words[-1].shape[0]
    stage_rows = window_rows // subcores
    page_bits = page.bit_length() - 1
    step_bits = steps.bit_length() - 1
    width = streams * lanes
    # Small operands DMA in whole 32-byte granules.
    row_pad = -(-rows // 8) * 8
    piece_pad = -(-pieces // lanes) * lanes
    col_pad = -(-columns // 8) * 8
    i32 = jnp.int32
    # A SparseCore's shared memory also holds its vector subcores' own
    # memories: staging N bytes of window records leaves each N / 16 less.
    own_bytes = 4 * (
        4 * TOPK
        + 3 * row_pad
        + piece_pad
        + col_pad
        + lanes
        + (depth + 1) * width * 128
        + 3 * TOPK
    )
    stage = (
        stage
        and window_rows % (subcores * 8) == 0
        and window_rows * 516 // subcores + own_bytes
        <= info.vmem_capacity_bytes - (32 << 10)
    )

    def padded(a, n):
        a = a.astype(i32)
        if a.shape[-1] == n:
            return a
        return jnp.pad(a, [(0, 0)] * (a.ndim - 1) + [(0, n - a.shape[-1])])

    mesh = plsc.VectorSubcoreMesh(
        num_cores=info.num_cores,
        num_subcores=info.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )

    def kernel(
        word_refs,
        scale_refs,
        sel_hbm,
        count_hbm,
        split_hbm,
        piece_hbm,
        tables_hbm,
        shift_hbm,
        *refs,
    ):
        if return_ids:
            word_out, scale_out, ids_out, *scratch = refs
        else:
            (word_out, scale_out, *scratch), ids_out = refs, None
        (sel_buf, count_buf, split_buf, piece_buf, shift_buf, table_buf, held, phys,
         limits, word_buf, zero_rows, row_scale, field_sem, sel_sem, table_sem,
         read_sem, write_sem, scale_sem, *staged) = scratch  # fmt: skip
        window = (word_refs[-1], scale_refs[-1])
        staging = []
        if stage:
            window_words, window_scales, stage_sem = staged
            part = pl.ds(
                lax.axis_index(mesh.subcore_axis_name) * stage_rows, stage_rows
            )
            staging = [
                pltpu.make_async_copy(src.at[part], dst.at[part], stage_sem)
                for src, dst in (
                    (word_refs[-1], window_words),
                    (scale_refs[-1], window_scales),
                )
            ]
            for copy in staging:
                copy.start()
            window = (window_words, window_scales)
        core = lax.axis_index((mesh.core_axis_name, mesh.subcore_axis_name))
        n = (rows - core + cores - 1) // cores
        total = n * steps
        rot = core % steps if rotate else 0
        lane = lax.broadcasted_iota(i32, (lanes,), 0)

        def row_of(i):
            return core + i * cores

        def sel_copy(i):
            return pltpu.make_async_copy(
                sel_hbm.at[pl.ds(row_of(i) * TOPK, TOPK)],
                sel_buf.at[i & 1],
                sel_sem.at[i & 1],
            )

        def scale_copy(i):
            return pltpu.make_async_copy(
                row_scale.at[i % 3],
                scale_out.at[pl.ds(row_of(i) * TOPK, TOPK)],
                scale_sem.at[i % 3],
            )

        fields = [
            pltpu.make_async_copy(src, dst, field_sem)
            for src, dst in (
                (count_hbm, count_buf),
                (split_hbm, split_buf),
                (piece_hbm, piece_buf),
                (shift_hbm, shift_buf.at[pl.ds(0, shift_hbm.shape[0])]),
            )
        ]

        def field(buf, r):
            return plsc.load_gather(buf, [jnp.full((lanes,), r, i32)])

        def translate(i):
            r = row_of(i)
            slot = i & 1
            k_row = field(piece_buf, r)
            k_vec = jnp.maximum(k_row, 0)
            k = k_vec[0]

            @pl.when(held[...][0] != k)
            def _():
                copy = pltpu.make_async_copy(tables_hbm.at[k], table_buf, table_sem)
                copy.start()
                copy.wait()
                held[...] = k_vec

            sh = plsc.load_gather(shift_buf, [k_vec])
            valid = jnp.where(k_row >= 0, field(count_buf, r), 0)
            spl = jnp.minimum(field(split_buf, r), valid)
            limits[2 * slot] = valid[0]
            limits[2 * slot + 1] = spl[0]

            @pl.when(i >= 3)
            def _():
                scale_copy(i - 3).wait()

            for q in range(chunks):
                ids = sel_buf[slot, pl.ds(q * lanes, lanes)]
                j = lane + q * lanes
                pos = jnp.maximum(ids, 0)
                col = jnp.minimum(pos >> page_bits, columns - 1)
                pool = plsc.load_gather(table_buf, [col]) * page + (pos & (page - 1))
                out = jnp.where(j < spl, pool, pool_records + pos - sh)
                phys[slot, pl.ds(q * lanes, lanes)] = jnp.where(j < valid, out, -1)
                row_scale[i % 3, pl.ds(q * lanes, lanes)] = jnp.zeros(
                    (lanes,), jnp.float32
                )
            if ids_out is not None:
                copy = pltpu.make_async_copy(
                    phys.at[slot], ids_out.at[pl.ds(r * TOPK, TOPK)], table_sem
                )
                copy.start()
                copy.wait()

        def place(g):
            """(row index, first id of the step, buffer slot)."""
            i = g >> step_bits
            s = ((g & (steps - 1)) + rot) & (steps - 1)
            return i, s * width, g % depth

        def fetch(g, wait):
            i, first, d = place(g)
            valid = limits[2 * (i & 1)]
            spl = limits[2 * (i & 1) + 1]
            for stream in range(streams):
                start = first + stream * lanes
                end = start + lanes
                rows_dst = word_buf.at[d, pl.ds(stream * lanes, lanes)]
                if wait:
                    selected = lane
                else:
                    selected = phys[i & 1, pl.ds(start, lanes)]
                    if skip:

                        @pl.when((first < valid) & (end > valid))
                        def _(stream=stream):
                            word_buf[d, pl.ds(stream * lanes, lanes)] = jnp.zeros(
                                (lanes, 128), i32
                            )
                    else:
                        word_buf[d, pl.ds(stream * lanes, lanes)] = jnp.zeros(
                            (lanes, 128), i32
                        )
                for bank in range(banks):
                    if wait:
                        local = selected
                    else:
                        own = (selected >= bounds[bank]) & (selected < bounds[bank + 1])
                        local = jnp.where(own, selected - bounds[bank], -1)
                    indexed = plsc.Indices(local, ignored_value=-1)
                    copies = [
                        pltpu.make_async_copy(
                            src.at[indexed],
                            dst,
                            read_sem.at[d, int(stage and bank == banks - 1)],
                        )
                        for kind, (src, dst) in enumerate(
                            (
                                (
                                    word_refs[bank] if bank < banks - 1 else window[0],
                                    rows_dst,
                                ),
                                (
                                    scale_refs[bank] if bank < banks - 1 else window[1],
                                    row_scale.at[i % 3, pl.ds(start, lanes)],
                                ),
                            )
                        )
                    ]

                    def issue(copies=copies):
                        for copy in copies:
                            if wait:
                                copy.wait()
                            else:
                                copy.start()

                    if not skip:
                        issue()
                    elif bank < banks - 1:
                        pl.when(start < spl)(issue)
                    else:
                        pl.when(jnp.maximum(start, spl) < jnp.minimum(end, valid))(
                            issue
                        )

        def write_copy(g, src=None):
            i, first, d = place(g)
            return pltpu.make_async_copy(
                word_buf.at[d] if src is None else src,
                word_out.at[pl.ds(row_of(i) * TOPK + first, width)],
                write_sem.at[d],
            )

        def write_start(g):
            if not skip:
                write_copy(g).start()
                return
            # A step past the row's count writes the zero block (its slot was
            # neither filled nor zeroed).
            i, first, _ = place(g)
            empty = first >= limits[2 * (i & 1)]
            pl.when(empty)(lambda: write_copy(g, zero_rows).start())
            pl.when(jnp.logical_not(empty))(lambda: write_copy(g).start())

        @pl.when(n > 0)
        def _():
            sel_copy(0).start()
            for copy in fields:
                copy.start()
            held[...] = jnp.full((lanes,), -1, i32)
            if skip:
                for q in range(streams):
                    zero_rows[pl.ds(q * lanes, lanes)] = jnp.zeros((lanes, 128), i32)
            for copy in fields:
                copy.wait()
            sel_copy(0).wait()
            translate(0)

            @pl.when(n > 1)
            def _():
                sel_copy(1).start()

        if stage:
            for copy in staging:
                copy.wait()
            plsc.subcore_barrier()

        @pl.when(n > 0)
        def _():
            for p in range(depth - 1):

                @pl.when(p < total)
                def _(p=p):
                    fetch(p, wait=False)

            def body(g, carry):
                i = g >> step_bits
                fetch(g, wait=True)

                @pl.when((g & (steps - 1)) == steps - 1)
                def _():
                    scale_copy(i).start()

                @pl.when(g >= 1)
                def _():
                    write_copy(g - 1).wait()

                @pl.when(g + depth - 1 < total)
                def _():
                    fetch(g + depth - 1, wait=False)

                @pl.when(((g & (steps - 1)) == 0) & (i + 1 < n))
                def _():
                    sel_copy(i + 1).wait()
                    translate(i + 1)

                    @pl.when(i + 2 < n)
                    def _():
                        sel_copy(i + 2).start()

                write_start(g)
                return carry

            lax.fori_loop(0, total, body, None)
            write_copy(total - 1).wait()
            for back in range(3):

                @pl.when(n - 1 - back >= jnp.maximum(n - 3, 0))
                def _(back=back):
                    scale_copy(n - 1 - back).wait()

    out_type = [
        jax.ShapeDtypeStruct((rows * TOPK, 128), i32),
        jax.ShapeDtypeStruct((rows * TOPK,), jnp.float32),
    ]
    if return_ids:
        out_type.append(jax.ShapeDtypeStruct((rows * TOPK,), i32))
    outs = cast(
        tuple[jax.Array, ...],
        pl.kernel(
            kernel,
            out_type=tuple(out_type),
            scratch_types=(
                pltpu.VMEM((2, TOPK), i32),
                pltpu.VMEM((row_pad,), i32),
                pltpu.VMEM((row_pad,), i32),
                pltpu.VMEM((row_pad,), i32),
                pltpu.VMEM((piece_pad,), i32),
                pltpu.VMEM((col_pad,), i32),
                pltpu.VMEM((lanes,), i32),
                pltpu.VMEM((2, TOPK), i32),
                pltpu.SMEM((4,), i32),
                pltpu.VMEM((depth, width, 128), i32),
                pltpu.VMEM((width, 128), i32),
                pltpu.VMEM((3, TOPK), jnp.float32),
                pltpu.SemaphoreType.DMA(()),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA(()),
                pltpu.SemaphoreType.DMA((depth, 2)),
                pltpu.SemaphoreType.DMA((depth,)),
                pltpu.SemaphoreType.DMA((3,)),
                *(
                    (
                        pltpu.VMEM_SHARED((window_rows, 128), i32),
                        pltpu.VMEM_SHARED((window_rows,), jnp.float32),
                        pltpu.SemaphoreType.DMA(()),
                    )
                    if stage
                    else ()
                ),
            ),
            compiler_params=pltpu.CompilerParams(
                use_tc_tiling_on_sc=False,
                needs_layout_passes=True,
                disable_bounds_checks=True,
            ),
            mesh=mesh,
            name="dsv41_prefill_record_gather_logical",
        )(
            words,
            # pyrefly: ignore[bad-argument-count]
            scales,
            sel.reshape(-1).astype(i32),
            padded(count, row_pad),
            padded(split, row_pad),
            padded(piece, row_pad),
            padded(tables, col_pad),
            padded(shift, -(-pieces // 8) * 8),
        ),
    )
    result = (outs[0].reshape(rows, TOPK, 128), outs[1].reshape(rows, TOPK))
    if return_ids:
        result += (outs[2].reshape(rows, TOPK),)
    return result
