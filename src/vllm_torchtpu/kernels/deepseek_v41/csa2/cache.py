# SPDX-License-Identifier: Apache-2.0
"""CSA2 cache encoding, publication, gathering and address preparation.

This is a distinct quantization policy from the epic NoPE/FP32-scale-periodic
plus BF16 RoPE cache. Callers must opt into that policy, not reinterpret an
existing native cache as these words.
"""

import functools
from typing import cast

import jax
import jax.numpy as jnp

MIN_KV_AMAX = 1e-4


@jax.jit
def encode_csa2_kv(latent: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Post-RoPE BF16 [N,512] -> INT32 [N,128], FP32 [N] scales.

    Byte g of word lane encodes feature g*128+lane. Quantize the unique
    compressed records once, before publishing them, not after query gather.
    """
    if latent.ndim != 2 or latent.shape[1] != 512 or latent.dtype != jnp.bfloat16:
        raise ValueError("CSA2 latents must be BF16 [N,512]")
    values = latent.astype(jnp.float32)
    fp8_max = float(jnp.finfo(jnp.float8_e4m3fn).max)
    scales = jnp.maximum(jnp.abs(values).max(axis=1), MIN_KV_AMAX) / fp8_max
    quantized = (values / scales[:, None]).astype(jnp.float8_e4m3fn)
    planes = jax.lax.bitcast_convert_type(quantized, jnp.uint8).reshape(-1, 4, 128)
    planes = planes.astype(jnp.uint32)
    words = (
        planes[:, 0] | (planes[:, 1] << 8) | (planes[:, 2] << 16) | (planes[:, 3] << 24)
    )
    return jax.lax.bitcast_convert_type(words, jnp.int32), scales


@functools.partial(jax.jit, static_argnames=("deep", "row"))
def gather_csa2_kv_sc(
    words: jax.Array | tuple[jax.Array, jax.Array],
    scales: jax.Array | tuple[jax.Array, jax.Array],
    records: jax.Array,
    *,
    deep: bool = False,
    into: tuple[jax.Array, jax.Array] | None = None,
    row: int = 0,
    starts: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """SparseCore producer; invalid rows are zeroed once before any reuse.

    ``deep`` keeps three staging slots in flight and zeroes invalid rows with
    a masked DMA instead of clearing every slot with vector stores.
    ``into``: [R,512,128] words and [R,512] scales whose rows from ``row``
    the deep gather writes in place, returning them whole.
    ``starts``: INT32 [B + 1] request boundaries of the rows; rows from
    ``starts[B]`` on are output padding that no reader attends, and a deep
    gather of a decode bucket may leave their words and scales unspecified.
    """
    banks = words if isinstance(words, tuple) else (words,)
    scale_banks = scales if isinstance(scales, tuple) else (scales,)
    if len(banks) not in (1, 2) or len(banks) != len(scale_banks):
        raise ValueError("CSA2 requires matching one or two word/scale banks")
    for bank, scale in zip(banks, scale_banks, strict=True):
        if bank.ndim != 2 or bank.shape[1] != 128 or bank.dtype != jnp.int32:
            raise ValueError("CSA2 word banks must be INT32 [records,128]")
        if (
            not bank.shape[0]
            or scale.shape != bank.shape[:1]
            or scale.dtype != jnp.float32
        ):
            raise ValueError("CSA2 scale banks must be nonempty FP32 [records]")
    if records.ndim != 2 or records.shape[1] != 512 or records.dtype != jnp.int32:
        raise ValueError("CSA2 selection IDs must be INT32 [T,512]")
    if into is not None and (
        not deep
        or into[0].ndim != 3
        or into[0].shape[1:] != (512, 128)
        or into[1].shape != into[0].shape[:2]
        or not 0 <= row <= into[0].shape[0] - records.shape[0]
    ):
        raise ValueError("CSA2 gathers into [R,512,128] words and [R,512] scales")
    if not records.size:
        if into is not None:
            return into
        return jnp.zeros((*records.shape, 128), jnp.int32), jnp.zeros(
            records.shape, jnp.float32
        )
    if deep:
        if into is None and starts is not None and _rows_gather_fits(records):
            return _gather_sc_banked_rows(banks, scale_banks, records, starts)
        return _gather_sc_banked_deep(banks, scale_banks, records, into, row)
    return _gather_sc_banked(banks, scale_banks, records)


def _subchunks(count: int, cores: int, lanes: int, streams: int, min_steps: int) -> int:
    """Lane-wide id groups per subcore and grid step: 512 ids, halved while
    that leaves ``count`` padded and each stream at least ``min_steps`` steps.

    Padding ids are written as zero rows and sliced off the output, which
    copies the whole output (a 4 MiB slice for a 16-token gather).
    """
    subchunks = 512 // lanes
    while (
        count % (cores * lanes * subchunks)
        and subchunks // 2 % streams == 0
        and subchunks // 2 // streams >= min_steps
    ):
        subchunks //= 2
    return subchunks if not count % (cores * lanes * subchunks) else 512 // lanes


def _gather_sc_banked(words, scales, records):
    """Masked DMA into shared VMEM; no concatenated HBM cache.

    Two streams follow the latest epic banked gather's v7x DMA concurrency
    bound. Complementary bank masks fill disjoint rows of each staging slot.
    """
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.experimental.pallas import tpu_sc as plsc

    info = pltpu.get_tpu_info().sparse_core
    assert info is not None
    lanes = info.num_lanes
    cores = info.num_cores * info.num_subcores
    streams = 4 if len(words) == 1 else 2
    count = records.size
    subchunks = _subchunks(count, cores, lanes, streams, min_steps=1)
    block = cores * lanes * subchunks
    padding = -count % block
    indices = jnp.pad(records.reshape(-1), (0, padding), constant_values=-1)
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
        split = word_refs[0].shape[0]
        steps = subchunks // streams

        def outer(ids):
            base = (pl.program_id(0) * cores + core) * subchunks * lanes

            def gather(step, wait=False):
                slot = step % 2
                for stream in range(streams):
                    selected = ids[pl.ds((step * streams + stream) * lanes, lanes)]
                    if not wait:
                        word_buf[slot, stream] = jnp.zeros((lanes, 128), jnp.int32)
                        scale_buf[slot, stream] = jnp.zeros((lanes,), jnp.float32)
                    for bank in range(len(words)):
                        own = (selected >= 0) & (
                            selected >= split if bank else selected < split
                        )
                        local = selected - split if bank else selected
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
                gather(index, wait=True)

                @pl.when(index + 1 < steps)
                def prefetch():
                    gather(index + 1)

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

            gather(jnp.int32(0))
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
            name="csa2_banked_word_scale_gather",
        )(
            words,
            # pyrefly: ignore[bad-argument-count]
            scales,
            indices,
        ),
    )
    return out[:count].reshape(*records.shape, 128), scale_out[:count].reshape(
        records.shape
    )


_ROWS_GATHER_STREAMS = 4


def _rows_gather_fits(records: jax.Array) -> bool:
    """Decode buckets whose rows split into one 16-id group per subcore."""
    from jax.experimental.pallas import tpu as pltpu

    info = pltpu.get_tpu_info().sparse_core
    if info is None:
        return False
    rows, width = records.shape
    return (
        width == info.num_lanes * info.num_cores * info.num_subcores
        and rows % info.num_lanes == 0
        and rows % _ROWS_GATHER_STREAMS == 0
        and rows <= 64
    )


def _gather_sc_banked_rows(words, scales, records, starts):
    """``_gather_sc_banked_deep`` for a decode bucket's few live rows.

    The deep gather gives each subcore a contiguous run of ids, so the live
    rows of a decode bucket (6 of 16 for one request) sit on a third of the
    subcores while the others write the padding rows. Here every subcore
    takes one 16-id group of every row, four rows (one per stream) a step,
    and rows from ``starts[B]`` on are never written (their ids, all invalid,
    read nothing). Within a step the four rows' groups are a quarter of a row
    apart, so the subcore does not read one record several times at once
    (neighbouring draft rows select mostly the same records). Invalid ids of
    live rows are zeroed as in the deep gather.
    """
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.experimental.pallas import tpu_sc as plsc

    info = pltpu.get_tpu_info().sparse_core
    assert info is not None
    lanes = info.num_lanes
    cores = info.num_cores * info.num_subcores
    streams, slots = _ROWS_GATHER_STREAMS, 3
    rows, width = records.shape
    count = records.size
    # A stream's group is `stride` groups after the previous stream's.
    stride = cores // streams
    # Zero rows for the invalid ids of live rows (a short context's tail),
    # read-only and shared by the subcores: one per lane of a step, for two
    # steps, so consecutive gathers in flight read different rows.
    zero_rows = 2 * streams * lanes
    zero_words = jnp.zeros((zero_rows, 128), jnp.int32)
    zero_scales = jnp.zeros((zero_rows,), jnp.float32)
    mesh = plsc.VectorSubcoreMesh(
        num_cores=info.num_cores,
        num_subcores=info.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )

    def kernel(
        word_refs,
        scale_refs,
        zero_word_ref,
        zero_scale_ref,
        ids_ref,
        starts_ref,
        word_out,
        scale_out,
        ids,
        control,
        word_buf,
        scale_buf,
        control_sem,
        read_sem,
        write_sem,
    ):
        core = jax.lax.axis_index((mesh.core_axis_name, mesh.subcore_axis_name))
        split = word_refs[0].shape[0]

        def group(stream):
            # Row r's group is the same for every row of its stream.
            return (core + stream * stride) % cores

        # This subcore's group of every row, one indexed copy per lane-wide
        # run of rows.
        lane = jax.lax.broadcasted_iota(jnp.int32, (lanes,), 0)
        copies = []
        for first_row in range(0, rows, lanes):
            row_ids = first_row + lane
            index = row_ids * cores + group(row_ids % streams)
            copy = pltpu.make_async_copy(
                ids_ref.at[plsc.Indices(index)],
                ids.at[pl.ds(first_row, lanes)],
                control_sem.at[1],
            )
            copy.start()
            copies.append(copy)
        # starts[B] into lane 0, read here: a scalar from the TensorCore costs
        # it an op. An indexed copy, as a plain one-word copy at an unaligned
        # offset is refused.
        last = jnp.where(lane == 0, starts_ref.shape[0] - 1, -1)
        pltpu.async_copy(
            starts_ref.at[plsc.Indices(last, ignored_value=-1)],
            control,
            control_sem.at[0],
        ).wait()
        for copy in copies:
            copy.wait()
        live = jnp.minimum(jnp.maximum(control[...][0], 0), rows)
        steps = pl.cdiv(live, streams)

        def gather(step, wait=False):
            slot = step % slots
            for stream in range(streams):
                row = step * streams + stream
                selected = ids[row]
                targets = []
                for bank in range(len(words)):
                    own = (selected >= 0) & (
                        selected >= split if bank else selected < split
                    )
                    local = selected - split if bank else selected
                    targets.append(
                        (word_refs[bank], scale_refs[bank], jnp.where(own, local, -1))
                    )
                first_zero = (step % 2 * streams + stream) * lanes
                # A padding row's ids are all invalid: it reads nothing.
                zero = (selected < 0) & (row < live)
                targets.append(
                    (
                        zero_word_ref,
                        zero_scale_ref,
                        jnp.where(zero, first_zero + lane, -1),
                    )
                )
                for word_src, scale_src, source_rows in targets:
                    indexed = plsc.Indices(source_rows, ignored_value=-1)
                    for src, dst in ((word_src, word_buf), (scale_src, scale_buf)):
                        copy = pltpu.make_async_copy(
                            src.at[indexed],
                            dst.at[slot, stream],
                            read_sem.at[slot, stream],
                        )
                        (copy.wait if wait else copy.start)()

        def write(step, wait=False):
            slot = step % slots
            for stream in range(streams):
                row = step * streams + stream
                offset = row * width + group(stream) * lanes
                for src, dst in ((word_buf, word_out), (scale_buf, scale_out)):
                    copy = pltpu.make_async_copy(
                        src.at[slot, stream],
                        dst.at[pl.ds(offset, lanes)],
                        write_sem.at[slot, stream],
                    )
                    pl.when(row < live)(copy.wait if wait else copy.start)

        def step(index, _):
            gather(index, wait=True)

            # Slot (index + 2) % 3 last held step index - 1, whose writes
            # were waited at the end of that step.
            @pl.when(index + 2 < steps)
            def prefetch():
                gather(index + 2)

            write(index)
            write(index, wait=True)

        pl.when(steps > 0)(lambda: gather(jnp.int32(0)))
        pl.when(steps > 1)(lambda: gather(jnp.int32(1)))
        jax.lax.fori_loop(0, steps, step, None)

    call = pl.kernel(
        kernel,
        out_type=(
            jax.ShapeDtypeStruct((count, 128), jnp.int32),
            jax.ShapeDtypeStruct((count,), jnp.float32),
        ),
        scratch_types=(
            pltpu.VMEM((rows, lanes), jnp.int32),
            pltpu.VMEM((lanes,), jnp.int32),
            pltpu.VMEM((slots, streams, lanes, 128), jnp.int32),
            pltpu.VMEM((slots, streams, lanes), jnp.float32),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((slots, streams)),
            pltpu.SemaphoreType.DMA((slots, streams)),
        ),
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=False,
            needs_layout_passes=False,
            disable_bounds_checks=True,
        ),
        mesh=mesh,
        name="csa2_banked_word_scale_gather",
    )
    out, scale_out = cast(
        tuple[jax.Array, jax.Array],
        call(
            words,
            scales,
            zero_words,
            zero_scales,
            records.reshape(-1, lanes),
            starts.astype(jnp.int32),
        ),
    )
    return out.reshape(*records.shape, 128), scale_out.reshape(records.shape)


def _gather_sc_banked_deep(words, scales, records, into=None, row=0):
    """``_gather_sc_banked`` with three slots and DMA-zeroed invalid rows.

    The gather for step i + 2 is issued while step i's rows are written, so
    two gathers are in flight instead of one. Each 16-id stream is filled by
    one masked gather per bank plus a masked gather of zero rows for negative
    ids, so every staged row has exactly one writer and no slot is cleared.
    Each negative id in flight reads its own zero row (per gather in flight,
    core, stream and lane): reads that all hit one row queue behind each other.
    Copies of one slot and stream share a semaphore; with one semaphore per
    source, kind and slot, three- and four-slot versions hung on v7x.
    Four streams with either bank count: two streams on a split pool took
    41.3 us against 33.5 us for 128 prefill rows (65,536 ids) on v7x; eight
    streams with four slots hung.

    Neighbouring prefill rows select mostly the same records, and concurrent
    reads of one record queue behind each other. So each subcore gathers a
    contiguous run of units (rows), which keeps the rows gathered at once far
    apart, and starts each unit at its own step, so that subcores holding
    alike rows read different records at a time. Neither changes what is
    written where.

    A unit of invalid ids only (the padding rows of a decode bucket or of a
    final prefill chunk) reads nothing: its rows are written from a VMEM tile
    of zero rows. Reading a zero row per invalid id cost more than reading
    real rows.
    """
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.experimental.pallas import tpu_sc as plsc

    info = pltpu.get_tpu_info().sparse_core
    assert info is not None
    lanes = info.num_lanes
    cores = info.num_cores * info.num_subcores
    streams, slots = 4, 3
    count = records.size
    subchunks = _subchunks(count, cores, lanes, streams, min_steps=2)
    block = cores * lanes * subchunks
    padding = -count % block
    if into is not None and padding:
        raise ValueError("In-place CSA2 gathers need whole SparseCore blocks")
    units = (count + padding) // block  # per subcore
    first = row * records.shape[1]
    indices = jnp.pad(records.reshape(-1), (0, padding), constant_values=-1)
    zero_rows = 2 * cores * streams * lanes
    zero_rows_tile = 4 * lanes
    zero_words = jnp.zeros((zero_rows, 128), jnp.int32)
    zero_scales = jnp.zeros((zero_rows,), jnp.float32)
    mesh = plsc.VectorSubcoreMesh(
        num_cores=info.num_cores,
        num_subcores=info.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )

    def kernel(
        word_refs,
        scale_refs,
        zero_word_ref,
        zero_scale_ref,
        ids_ref,
        word_out,
        scale_out,
        word_buf,
        scale_buf,
        read_sem,
        write_sem,
        zero_word_tile,
        zero_scale_tile,
        tile_cleared,
    ):
        core = jax.lax.axis_index((mesh.core_axis_name, mesh.subcore_axis_name))
        split = word_refs[0].shape[0]
        steps = subchunks // streams
        # Each vector subcore has its own SMEM flag and VMEM zero tile.
        tile_cleared[0] = 0

        def outer(ids):
            base = (core * units + pl.program_id(0)) * subchunks * lanes

            def place(step):
                # Id group of the unit this step gathers and writes; slots follow
                # the step.
                return (step + core) % steps

            def gather(step, wait=False):
                slot = step % slots
                for stream in range(streams):
                    selected = ids[
                        pl.ds((place(step) * streams + stream) * lanes, lanes)
                    ]
                    targets = []
                    for bank in range(len(words)):
                        own = (selected >= 0) & (
                            selected >= split if bank else selected < split
                        )
                        local = selected - split if bank else selected
                        targets.append(
                            (
                                word_refs[bank],
                                scale_refs[bank],
                                jnp.where(own, local, -1),
                            )
                        )
                    first_zero = ((step % 2 * cores + core) * streams + stream) * lanes
                    zero_ids = first_zero + jax.lax.broadcasted_iota(
                        jnp.int32, (lanes,), 0
                    )
                    targets.append(
                        (
                            zero_word_ref,
                            zero_scale_ref,
                            jnp.where(selected < 0, zero_ids, -1),
                        )
                    )
                    for word_src, scale_src, rows in targets:
                        indexed = plsc.Indices(rows, ignored_value=-1)
                        for kind, (src, dst) in enumerate(
                            ((word_src, word_buf), (scale_src, scale_buf))
                        ):
                            copy = pltpu.make_async_copy(
                                src.at[indexed],
                                dst.at[slot, stream],
                                read_sem.at[slot, stream],
                            )
                            if wait:
                                copy.wait()
                            else:
                                copy.start()

            def write(step, wait=False):
                slot = step % slots
                for stream in range(streams):
                    offset = first + base + (place(step) * streams + stream) * lanes
                    for kind, (src, dst) in enumerate(
                        ((word_buf, word_out), (scale_buf, scale_out))
                    ):
                        copy = pltpu.make_async_copy(
                            src.at[slot, stream],
                            dst.at[pl.ds(offset, lanes)],
                            write_sem.at[slot, stream],
                        )
                        if wait:
                            copy.wait()
                        else:
                            copy.start()

            def step(index, _):
                gather(index, wait=True)

                # Slot (index + 2) % 3 last held step index - 1, whose writes
                # were waited at the end of that step.
                @pl.when(index + 2 < steps)
                def prefetch():
                    gather(index + 2)

                write(index)
                write(index, wait=True)

            tops = [ids[pl.ds(group * lanes, lanes)] for group in range(subchunks)]
            while len(tops) > 1:
                tops = [jnp.maximum(a, b) for a, b in zip(tops[::2], tops[1::2])]
            empty = plsc.all_reduce_population_count(tops[0] >= 0)[0] == 0

            @pl.when(jnp.logical_not(empty))
            def gather_unit():
                gather(jnp.int32(0))
                gather(jnp.int32(1))
                jax.lax.fori_loop(0, steps, step, None)

            @pl.when(empty)
            def zero_unit():
                # Zero rows come from a VMEM tile, cleared at the call's first
                # padding unit: SparseCore HBM->HBM copies are slow, and clearing
                # it up front would delay every call.
                @pl.when(tile_cleared[0] == 0)
                def clear_tile():
                    @pl.loop(0, zero_rows_tile)
                    def _(r):
                        for c in range(0, 128, lanes):
                            zero_word_tile[r, pl.ds(c, lanes)] = jnp.zeros(
                                (lanes,), jnp.int32
                            )

                    for r in range(0, zero_rows_tile, lanes):
                        zero_scale_tile[pl.ds(r, lanes)] = jnp.zeros(
                            (lanes,), jnp.float32
                        )
                    tile_cleared[0] = 1

                def write_zeros(offset, wait):
                    for kind, (src, dst) in enumerate(
                        ((zero_word_tile, word_out), (zero_scale_tile, scale_out))
                    ):
                        copy = pltpu.make_async_copy(
                            src,
                            dst.at[pl.ds(first + base + offset, zero_rows_tile)],
                            write_sem.at[0, kind],
                        )
                        if wait:
                            copy.wait()
                        else:
                            copy.start()

                for wait in (False, True):
                    pl.loop(0, subchunks * lanes, step=zero_rows_tile)(
                        functools.partial(write_zeros, wait=wait)
                    )

        pltpu.emit_pipeline(
            outer,
            grid=(units,),
            in_specs=(
                pl.BlockSpec((lanes * subchunks,), lambda b: (core * units + b,)),
            ),
        )(ids_ref)

    call = pl.kernel(
        kernel,
        out_type=(
            ()
            if into is not None
            else (
                jax.ShapeDtypeStruct((count + padding, 128), jnp.int32),
                jax.ShapeDtypeStruct((count + padding,), jnp.float32),
            )
        ),
        scratch_types=(
            pltpu.VMEM((slots, streams, lanes, 128), jnp.int32),
            pltpu.VMEM((slots, streams, lanes), jnp.float32),
            pltpu.SemaphoreType.DMA((slots, streams)),
            pltpu.SemaphoreType.DMA((slots, streams)),
            pltpu.VMEM((zero_rows_tile, 128), jnp.int32),
            pltpu.VMEM((zero_rows_tile,), jnp.float32),
            pltpu.SMEM((1,), jnp.int32),
        ),
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=False,
            # The unit's lane reduction lowers only without the layout passes.
            needs_layout_passes=False,
            disable_bounds_checks=True,
        ),
        mesh=mesh,
        name="csa2_banked_word_scale_gather",
    )
    inputs = (words, scales, zero_words, zero_scales, indices)
    if into is not None:
        # The owners' flat views are passed as refs the kernel writes into.
        refs = (
            jax.new_ref(into[0].reshape(-1, 128)),
            jax.new_ref(into[1].reshape(-1)),
        )
        call(*inputs, *refs)
        return refs[0][...].reshape(into[0].shape), refs[1][...].reshape(into[1].shape)
    out, scale_out = cast(tuple[jax.Array, jax.Array], call(*inputs))
    return out[:count].reshape(*records.shape, 128), scale_out[:count].reshape(
        records.shape
    )


@functools.partial(jax.jit, donate_argnums=(0, 1))
def publish_csa2_kv(
    words: jax.Array | tuple[jax.Array, jax.Array],
    scales: jax.Array | tuple[jax.Array, jax.Array],
    records: jax.Array,
    encoded_words: jax.Array,
    encoded_scales: jax.Array,
) -> tuple[
    jax.Array | tuple[jax.Array, jax.Array], jax.Array | tuple[jax.Array, jax.Array]
]:
    """Publish ``encode_csa2_kv``-format words plus scalar scales per record.

    The fused compressor encodes each new record once, in its kernel. A pair
    of banks has concatenated record addressing. Negative records skip both
    stores. Valid record IDs must be unique and in range. Arrays retain their
    shared owner's physical row geometry; no full-cache concatenation or
    intermediate expanded KV is produced.
    """
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.experimental.pallas import tpu_sc as plsc

    banked = isinstance(words, tuple)
    banks = words if banked else (words,)
    scale_banks = scales if isinstance(scales, tuple) else (scales,)
    if len(banks) not in (1, 2) or len(banks) != len(scale_banks):
        raise ValueError("Publication requires matching one or two banks")
    for bank, scale_bank in zip(banks, scale_banks, strict=True):
        if bank.ndim != 2 or bank.shape[1] != 128 or bank.dtype != jnp.int32:
            raise ValueError("Publication words must be INT32 [records,128]")
        if scale_bank.shape != bank.shape[:1] or scale_bank.dtype != jnp.float32:
            raise ValueError("Publication scales must be FP32 [records]")
    if (
        records.ndim != 1
        or records.dtype != jnp.int32
        or encoded_words.ndim != 2
        or encoded_words.shape != (records.shape[0], 128)
        or encoded_words.dtype != jnp.int32
        or encoded_scales.shape not in ((records.shape[0],), (records.shape[0], 1))
        or encoded_scales.dtype != jnp.float32
    ):
        raise ValueError("Encoded publication has incompatible shapes")
    if not records.size:
        return words, scales
    info = pltpu.get_tpu_info().sparse_core
    assert info is not None
    lanes, cores = info.num_lanes, info.num_cores * info.num_subcores
    count = records.size
    # A decode bucket's records fill at most one lane group per subcore: those
    # subcores read their group in place, rather than every subcore reading a
    # group of the inputs padded to all of them (XLA pads on the TensorCore).
    direct = count <= lanes * cores and count % lanes == 0
    ids, values, value_scales = records, encoded_words, encoded_scales.reshape(-1)
    if not direct:
        padding = -count % (lanes * cores)
        ids = jnp.pad(ids, (0, padding), constant_values=-1)
        values = jnp.pad(values, ((0, padding), (0, 0)))
        value_scales = jnp.pad(value_scales, (0, padding))
    mesh = plsc.VectorSubcoreMesh(
        num_cores=info.num_cores,
        num_subcores=info.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )
    word_refs = tuple(jax.new_ref(b) for b in banks)
    scale_refs = tuple(jax.new_ref(b) for b in scale_banks)

    def kernel(ids_ref, values_ref, scales_ref, out_words, out_scales, sem, *buffers):
        core = jax.lax.axis_index((mesh.core_axis_name, mesh.subcore_axis_name))

        def store(selected, word, scale):
            copies = []
            base = 0
            for bank in range(len(banks)):
                valid = (selected[...] >= base) & (
                    selected[...] < base + banks[bank].shape[0]
                )
                indices = plsc.Indices(
                    jnp.where(valid, selected[...] - base, -1), ignored_value=-1
                )
                for kind, (src, dst) in enumerate(
                    ((word, out_words[bank]), (scale, out_scales[bank]))
                ):
                    copy = pltpu.make_async_copy(
                        src, dst.at[indices], sem.at[bank, kind]
                    )
                    copy.start()
                    copies.append(copy)
                base += banks[bank].shape[0]
            for copy in copies:
                copy.wait()

        if not direct:
            pltpu.emit_pipeline(
                store,
                grid=(ids.size // (lanes * cores),),
                in_specs=(
                    pl.BlockSpec((lanes,), lambda b: (b * cores + core,)),
                    pl.BlockSpec((lanes, 128), lambda b: (b * cores + core, 0)),
                    pl.BlockSpec((lanes,), lambda b: (b * cores + core,)),
                ),
            )(ids_ref, values_ref, scales_ref)
            return
        *staged, load_sem = buffers

        @pl.when(core * lanes < count)
        def group():
            rows = pl.ds(core * lanes, lanes)
            loads = [
                pltpu.make_async_copy(src.at[rows], dst, load_sem.at[i])
                for i, (src, dst) in enumerate(
                    zip((ids_ref, values_ref, scales_ref), staged, strict=True)
                )
            ]
            for load in loads:
                load.start()
            for load in loads:
                load.wait()
            store(*staged)

    staging = (
        (
            pltpu.VMEM((lanes,), jnp.int32),
            pltpu.VMEM((lanes, 128), jnp.int32),
            pltpu.VMEM((lanes,), jnp.float32),
            pltpu.SemaphoreType.DMA((3,)),
        )
        if direct
        else ()
    )
    pl.kernel(
        kernel,
        mesh=mesh,
        scratch_types=(pltpu.SemaphoreType.DMA((len(banks), 2)), *staging),
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=False,
            needs_layout_passes=True,
            disable_bounds_checks=True,
        ),
        name="csa2_publish_words_scales",
    )(
        ids,
        values,
        value_scales,
        word_refs,
        scale_refs,
    )
    out_words, out_scales = (
        tuple(r[...] for r in word_refs),
        tuple(r[...] for r in scale_refs),
    )
    return (out_words, out_scales) if banked else (out_words[0], out_scales[0])


def _requests(starts: jax.Array, tokens: int, *, onehot: bool) -> jax.Array:
    """Request of each of ``tokens`` rows under contiguous ``starts`` [R + 1],
    padded with the last request past ``starts[-1]`` as ``jnp.repeat`` pads.

    ``onehot`` compares every row against all request ends in one vector op;
    the repeat lowers to a gather from a short table, which XLA:TPU expands
    into a select chain over scalar operands.
    """
    requests = starts.shape[0] - 1
    if not onehot:
        return jnp.repeat(
            jnp.arange(requests, dtype=jnp.int32),
            starts[1:] - starts[:-1],
            total_repeat_length=tokens,
        )
    ends = starts[1:] - starts[0]
    rows = jnp.arange(tokens, dtype=ends.dtype)
    count = jnp.sum(ends[None, :] <= rows[:, None], axis=1, dtype=jnp.int32)
    return jnp.minimum(count, requests - 1)


def check_swa_metadata_args(
    block_table: jax.Array,
    starts: jax.Array,
    positions: jax.Array,
    minimum_visible: jax.Array,
    page_size: int,
    page_stride: int,
    row_offset: int,
) -> int:
    """`prepare_swa_metadata`'s shape and page checks; the table's row width."""
    requests = starts.shape[0] - 1
    width = block_table.size // max(requests, 1)
    if (
        block_table.ndim not in (1, 2)
        or block_table.ndim == 2
        and block_table.shape[0] != requests
        or requests < 1
        or width < 1
        or block_table.size != requests * width
        or starts.shape != (requests + 1,)
        or minimum_visible.shape != (requests,)
        or not positions.shape[0]
        or page_size not in (8, 16, 32, 64)
        and (page_size < 128 or page_size % 128)
        or page_stride % page_size
        or row_offset % page_size
    ):
        raise ValueError("CSA2 requires nonempty, whole-page aligned SWA metadata")
    return width


@functools.partial(
    jax.jit,
    static_argnames=(
        "page_size",
        "page_stride",
        "row_offset",
        "non_causal",
        "onehot_requests",
    ),
)
def prepare_swa_metadata(
    block_table: jax.Array,
    starts: jax.Array,
    positions: jax.Array,
    minimum_visible: jax.Array,
    *,
    page_size: int,
    page_stride: int,
    row_offset: int,
    non_causal: bool = False,
    onehot_requests: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return request page metadata, explicit bounds, and physical write records.

    Block table entries are allocator block IDs, as [R, W] or as the flat
    [R * W] table the runner uploads. Pass a flat table flat: an [R, W] view
    of it is relaid out before every call, which at decode sizes costs more
    than the lookups. Stride/offset are in BF16 512-feature record units and
    must preserve whole BF16 pages. Starts and positions obey csa2's
    contiguous-request contract; noncausal requests have at most 64 queries.
    Minimum visibility carries replay/window-start state. Bounds are passed
    to csa2 ONLY for noncausal calls; causal visibility stays query-dependent.
    Padding records are -1. Empty requests have empty bounds.
    """
    tokens = positions.shape[0]
    requests = starts.shape[0] - 1
    width = check_swa_metadata_args(
        block_table,
        starts,
        positions,
        minimum_visible,
        page_size,
        page_stride,
        row_offset,
    )
    first = positions[jnp.minimum(starts[:-1], tokens - 1)]
    count = starts[1:] - starts[:-1]
    left = jnp.maximum(first - (128 if non_causal else 127), 0)
    right = first + count
    left = jnp.where(count > 0, left, 0)
    right = jnp.where(count > 0, right, 0)
    first_page = left // page_size
    # An unaligned first page can add one page to ceil((queries+history)/S).
    columns = (tokens + 128 + page_size - 1) // page_size + 1
    logical_pages = first_page[:, None] + jnp.arange(columns, dtype=jnp.int32)
    req = _requests(starts, tokens, onehot=onehot_requests)
    # One gather for the window pages and every token's current page: with
    # two, XLA keeps the [R, W] table live between them (an HBM eviction and
    # prefetch of the whole table) for a few hundred entries.
    rows = jnp.concatenate(
        (jnp.repeat(jnp.arange(requests, dtype=jnp.int32), columns), req)
    )
    pages = jnp.concatenate(
        (
            jnp.minimum(logical_pages, width - 1).reshape(-1),
            jnp.minimum(positions // page_size, width - 1),
        )
    )
    if block_table.ndim == 1:
        looked_up = block_table[rows * width + pages]
    else:
        looked_up = block_table[rows, pages]
    blocks = looked_up[: requests * columns].reshape(requests, columns)
    current_blocks = looked_up[requests * columns :]
    physical = blocks * (page_stride // page_size) + row_offset // page_size
    visible = (
        (count[:, None] > 0)
        & (logical_pages < width)
        & (logical_pages * page_size < right[:, None])
    )
    metadata = jnp.concatenate(
        (
            (first_page * page_size)[:, None],
            minimum_visible[:, None],
            jnp.where(visible, physical, 0),
        ),
        axis=1,
    ).astype(jnp.int32)
    records = row_offset + current_blocks * page_stride + positions % page_size
    records = jnp.where(jnp.arange(tokens) < starts[-1], records, -1)
    return metadata, jnp.stack((left, right), axis=1), records.astype(jnp.int32)


@functools.partial(jax.jit, static_argnames=("page_size", "onehot_requests"))
def prepare_main_records(
    selected: jax.Array,
    physical_pages: jax.Array,
    starts: jax.Array,
    *,
    page_size: int,
    onehot_requests: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Resolve already-compacted logical selections; preserve stage gather reuse.

    Page IDs address contiguous records in concatenated physical banks. Caller
    guarantees all nonnegative selections are in range and form a valid prefix.
    Returns fixed [T,512] physical IDs and authoritative [T] valid-prefix counts.
    This operation belongs to the first gather for a source/index group only.
    """
    if selected.ndim != 2 or selected.shape[1] > 512 or page_size < 1:
        raise ValueError("CSA2 main selection width must be at most 512")
    from vllm_torchtpu.kernels.experimental import decode_preparation as prep

    if prep.admit(
        "main_records",
        prep.first_problem(
            (selected.shape[1] == 512, f"selection width {selected.shape[1]}"),
            (
                physical_pages.ndim == 2
                and physical_pages.shape[1] <= prep.MAIN_RECORD_MAX_COLUMNS,
                f"page table {list(physical_pages.shape)} exceeds "
                f"{prep.MAIN_RECORD_MAX_COLUMNS} columns",
            ),
        ),
        tokens=(selected.shape[0], physical_pages.shape[0]),
        buckets=prep.MAIN_RECORD_BATCHES,
    ):
        inputs = (selected, physical_pages, starts)
        return prep.main_records_call(inputs, page_size=page_size)(*inputs)
    return resolve_main_records(
        selected,
        physical_pages,
        *record_rows(starts, selected.shape[0], onehot=onehot_requests),
        page_size=page_size,
    )


def record_rows(
    starts: jax.Array, tokens: int, *, onehot: bool
) -> tuple[jax.Array, jax.Array]:
    """Each of ``tokens`` rows' request and liveness under ``starts`` [R + 1],
    as `resolve_main_records` takes them."""
    return _requests(starts, tokens, onehot=onehot), jnp.arange(tokens) < starts[-1]


def resolve_main_records(
    selected: jax.Array,
    physical_pages: jax.Array,
    requests: jax.Array,
    live: jax.Array,
    *,
    page_size: int,
    bounded_lookup: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """`prepare_main_records` of rows whose [T] request and liveness are given,
    so any row range of a batch resolves on its own. ``bounded_lookup`` (prefill
    score tiles) scans the page table only up to each block's largest page
    (`records.lookup_main_records`), and needs ``requests`` non-decreasing;
    decode buckets keep the window gather (their step programs measured slower
    with the kernel)."""
    width = selected.shape[1]
    valid = (selected >= 0) & live[:, None]
    counts = jnp.sum(valid, axis=1, dtype=jnp.int32)
    if bounded_lookup and jax.default_backend() == "tpu":
        from vllm_torchtpu.kernels.deepseek_v41.csa2 import records as main_records

        if main_records.supported(physical_pages, page_size):
            records = main_records.lookup_main_records(
                jnp.where(valid, selected, -1),
                physical_pages,
                requests,
                page_size=page_size,
            )
            return records, counts
    logical = jnp.maximum(selected, 0)
    if jax.default_backend() == "tpu":
        from vllm_torchtpu.kernels.deepseek_v4.core_attention import sparse_mla

        # Preserve the epic optimized page lookup. Ordinary JAX indexing is
        # especially expensive for single-request, long-context prefill.
        padded = jnp.pad(logical, ((0, 0), (0, 512 - width)))
        pages = sparse_mla.gather_page_ids(
            physical_pages.reshape(-1),
            padded // page_size,
            requests,
            physical_pages.shape[0],
        )[:, :width]
    else:
        pages = physical_pages[requests[:, None], logical // page_size]
    records = jnp.where(valid, pages * page_size + logical % page_size, -1)
    records = jnp.pad(records, ((0, 0), (0, 512 - width)), constant_values=-1)
    return records.astype(jnp.int32), counts
