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
# Zero rows that invalid IDs read in the three-slot gather. Gathers whose IDs
# share one row serialize on v7x: a 160-row prefill tail padded to 2,048 rows
# spent 2.6 ms per 65,536-ID gather reading row 0, against 0.1 ms for valid
# IDs. Each invalid ID reads the row of its own position modulo this power
# of two.
_ZERO_ROWS = 4096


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


@functools.partial(jax.jit, static_argnames=("deep", "rows", "row_offset"))
def gather_csa2_kv_sc(
    words: jax.Array | tuple[jax.Array, jax.Array],
    scales: jax.Array | tuple[jax.Array, jax.Array],
    records: jax.Array,
    owners: tuple[jax.Array, jax.Array] | None = None,
    *,
    deep: bool = False,
    rows: int | None = None,
    row_offset: int = 0,
) -> tuple[jax.Array, jax.Array]:
    """SparseCore producer; invalid rows are zeroed once before any reuse.

    ``deep`` keeps three staging slots in flight and zeroes invalid rows with
    a masked DMA instead of clearing every slot with vector stores.
    With deep ``owners`` (words [N,128], scales [N]) or ``rows`` (N, to
    allocate them), the T x 512 gathered rows are written from ``row_offset``
    of flat owners, which are returned: a chunked caller then needs no copy
    into whole-T owners.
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
    into = owners if owners is not None else rows
    if into is not None:
        total = rows if owners is None else owners[0].shape[0]
        if not deep or not records.size or row_offset + records.size > total:
            raise ValueError("CSA2 owner gathers are deep, nonempty and in bounds")
        return _gather_sc_banked_deep(banks, scale_banks, records, into, row_offset)
    if not records.size:
        return jnp.zeros((*records.shape, 128), jnp.int32), jnp.zeros(
            records.shape, jnp.float32
        )
    if deep:
        return _gather_sc_banked_deep(banks, scale_banks, records)
    return _gather_sc_banked(banks, scale_banks, records)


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
    streams, subchunks = (4 if len(words) == 1 else 2), 512 // lanes
    block = cores * lanes * subchunks
    count = records.size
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


def _gather_sc_banked_deep(words, scales, records, into=None, row_offset=0):
    """``_gather_sc_banked`` with three slots and DMA-zeroed invalid rows.

    ``into`` writes the gathered rows from ``row_offset`` of [N,128] word and
    [N] scale owners and returns them: owners to update in place, or N to
    allocate new ones (only these rows are written).

    The gather for step i + 2 is issued while step i's rows are written, so
    two gathers are in flight instead of one. Each 16-id stream is filled by
    one masked gather per bank plus a masked gather of a zero row for negative
    ids, so every staged row has exactly one writer and no slot is cleared.
    Negative ids read distinct zero rows (see ``_ZERO_ROWS``).
    Copies of one slot and stream share a semaphore; with one semaphore per
    source, kind and slot, three- and four-slot versions hung on v7x.
    """
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.experimental.pallas import tpu_sc as plsc

    info = pltpu.get_tpu_info().sparse_core
    assert info is not None
    lanes = info.num_lanes
    cores = info.num_cores * info.num_subcores
    streams, slots = (4 if len(words) == 1 else 2), 3
    count = records.size
    # Padding ids gather zero rows like -1 ids, so blocks of at most 512 ids
    # per subcore are balanced instead of padding the last one: T=72 decode
    # (36,864 ids) runs three 12,288-id blocks, not 16,384 + 16,384 + 4,096
    # on all 32 subcores. Two steps per block fill the pipeline.
    blocks = pl.cdiv(count, cores * 512)
    steps = max(2, pl.cdiv(count, blocks * cores * lanes * streams))
    subchunks = steps * streams
    block = cores * lanes * subchunks
    padding = -count % block
    indices = jnp.pad(records.reshape(-1), (0, padding), constant_values=-1)
    zero_words = jnp.zeros((_ZERO_ROWS, 128), jnp.int32)
    zero_scales = jnp.zeros((_ZERO_ROWS,), jnp.float32)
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
    ):
        core = jax.lax.axis_index((mesh.core_axis_name, mesh.subcore_axis_name))
        split = word_refs[0].shape[0]
        lane = jnp.arange(lanes, dtype=jnp.int32)

        def outer(ids):
            base = (pl.program_id(0) * cores + core) * subchunks * lanes

            def gather(step, wait=False):
                slot = step % slots
                for stream in range(streams):
                    selected = ids[pl.ds((step * streams + stream) * lanes, lanes)]
                    position = base + (step * streams + stream) * lanes + lane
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
                    targets.append(
                        (
                            zero_word_ref,
                            zero_scale_ref,
                            jnp.where(selected < 0, position & (_ZERO_ROWS - 1), -1),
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
                    offset = base + (step * streams + stream) * lanes

                    # Rows past the real ids are padding: not stored, so the
                    # output is exactly count rows and needs no slice copy.
                    @pl.when(offset < count)
                    def _(offset=offset, stream=stream):
                        for src, dst in ((word_buf, word_out), (scale_buf, scale_out)):
                            copy = pltpu.make_async_copy(
                                src.at[slot, stream],
                                dst.at[pl.ds(row_offset + offset, lanes)],
                                write_sem.at[slot, stream],
                            )
                            if wait:
                                copy.wait()
                            else:
                                copy.start()

            gather(jnp.int32(0))
            gather(jnp.int32(1))

            def step(index, _):
                gather(index, wait=True)

                # Slot (index + 2) % 3 last held step index - 1, whose writes
                # were waited at the end of that step.
                @pl.when(index + 2 < steps)
                def prefetch():
                    gather(index + 2)

                write(index)
                write(index, wait=True)

            jax.lax.fori_loop(0, steps, step, None)

        pltpu.emit_pipeline(
            outer,
            grid=((count + padding) // block,),
            in_specs=(
                pl.BlockSpec((lanes * subchunks,), lambda b: (b * cores + core,)),
            ),
        )(ids_ref)

    call = functools.partial(
        pl.kernel,
        kernel,
        scratch_types=(
            pltpu.VMEM((slots, streams, lanes, 128), jnp.int32),
            pltpu.VMEM((slots, streams, lanes), jnp.float32),
            pltpu.SemaphoreType.DMA((slots, streams)),
            pltpu.SemaphoreType.DMA((slots, streams)),
        ),
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=False,
            needs_layout_passes=True,
            disable_bounds_checks=True,
        ),
        mesh=mesh,
        name="csa2_banked_word_scale_gather",
    )
    inputs = (words, scales, zero_words, zero_scales, indices)
    if isinstance(into, tuple):
        owners = tuple(jax.new_ref(owner) for owner in into)
        call()(*inputs, *owners)
        return tuple(owner[...] for owner in owners)
    rows = count if into is None else into
    out, scale_out = cast(
        tuple[jax.Array, jax.Array],
        call(
            out_type=(
                jax.ShapeDtypeStruct((rows, 128), jnp.int32),
                jax.ShapeDtypeStruct((rows,), jnp.float32),
            )
        )(*inputs),
    )
    if into is not None:
        return out, scale_out
    return out.reshape(*records.shape, 128), scale_out.reshape(records.shape)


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
    padding = -records.size % (lanes * cores)
    ids = jnp.pad(records, (0, padding), constant_values=-1)
    values = jnp.pad(encoded_words, ((0, padding), (0, 0)))
    value_scales = jnp.pad(encoded_scales.reshape(-1), (0, padding))
    mesh = plsc.VectorSubcoreMesh(
        num_cores=info.num_cores,
        num_subcores=info.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )
    word_refs = tuple(jax.new_ref(b) for b in banks)
    scale_refs = tuple(jax.new_ref(b) for b in scale_banks)

    def kernel(ids_ref, values_ref, scales_ref, out_words, out_scales, sem):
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

        pltpu.emit_pipeline(
            store,
            grid=(ids.size // (lanes * cores),),
            in_specs=(
                pl.BlockSpec((lanes,), lambda b: (b * cores + core,)),
                pl.BlockSpec((lanes, 128), lambda b: (b * cores + core, 0)),
                pl.BlockSpec((lanes,), lambda b: (b * cores + core,)),
            ),
        )(ids_ref, values_ref, scales_ref)

    pl.kernel(
        kernel,
        mesh=mesh,
        scratch_types=(pltpu.SemaphoreType.DMA((len(banks), 2)),),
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

    Block table entries are allocator block IDs. Stride/offset are in BF16
    512-feature record units and must preserve whole BF16 pages. Starts and
    positions obey csa2's contiguous-request contract; noncausal requests have
    at most 64 queries. Minimum visibility carries replay/window-start state.
    Bounds are passed to csa2 ONLY for noncausal calls; causal visibility stays
    query-dependent. Padding records are -1. Empty requests have empty bounds.
    A [G,R,W] table gives [G,...] metadata and records with shared bounds; its
    lookups index the [G*R,W] row view, since a batched gather makes XLA
    relayout the whole table first (29 of 72 us at G=6, R=8, W=16384).
    """
    tokens = positions.shape[0]
    groups = block_table.shape[0] if block_table.ndim == 3 else 1
    requests, width = block_table.shape[-2:]
    if (
        block_table.ndim not in (2, 3)
        or width < 1
        or starts.shape != (requests + 1,)
        or minimum_visible.shape != (requests,)
        or not tokens
        or page_size not in (8, 16, 32, 64)
        and (page_size < 128 or page_size % 128)
        or page_stride % page_size
        or row_offset % page_size
    ):
        raise ValueError("CSA2 requires nonempty, whole-page aligned SWA metadata")
    rows = block_table.reshape(groups * requests, width)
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
    blocks = jnp.take_along_axis(
        rows, jnp.tile(jnp.minimum(logical_pages, width - 1), (groups, 1)), axis=1
    ).reshape(groups, requests, columns)
    physical = blocks * (page_stride // page_size) + row_offset // page_size
    visible = (
        (count[:, None] > 0)
        & (logical_pages < width)
        & (logical_pages * page_size < right[:, None])
    )
    shared = (groups, requests, 1)
    metadata = jnp.concatenate(
        (
            jnp.broadcast_to((first_page * page_size)[:, None], shared),
            jnp.broadcast_to(minimum_visible[:, None], shared),
            jnp.where(visible, physical, 0),
        ),
        axis=2,
    ).astype(jnp.int32)
    req = _requests(starts, tokens, onehot=onehot_requests)
    row = jnp.arange(groups, dtype=req.dtype)[:, None] * requests + req
    current_blocks = rows[row, jnp.minimum(positions // page_size, width - 1)]
    records = row_offset + current_blocks * page_stride + positions % page_size
    records = jnp.where(jnp.arange(tokens) < starts[-1], records, -1)
    if block_table.ndim == 2:
        metadata, records = metadata[0], records[0]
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
    tokens, width = selected.shape
    req = _requests(starts, tokens, onehot=onehot_requests)
    valid = (selected >= 0) & (jnp.arange(tokens)[:, None] < starts[-1])
    logical = jnp.maximum(selected, 0)
    if jax.default_backend() == "tpu":
        from vllm_torchtpu.kernels.deepseek_v4.core_attention import sparse_mla

        # Preserve the epic optimized page lookup. Ordinary JAX indexing is
        # especially expensive for single-request, long-context prefill.
        padded = jnp.pad(logical, ((0, 0), (0, 512 - width)))
        pages = sparse_mla.gather_page_ids(
            physical_pages.reshape(-1),
            padded // page_size,
            req,
            physical_pages.shape[0],
        )[:, :width]
    else:
        pages = physical_pages[req[:, None], logical // page_size]
    records = jnp.where(valid, pages * page_size + logical % page_size, -1)
    records = jnp.pad(records, ((0, 0), (0, 512 - width)), constant_values=-1)
    return records.astype(jnp.int32), jnp.sum(valid, axis=1, dtype=jnp.int32)
