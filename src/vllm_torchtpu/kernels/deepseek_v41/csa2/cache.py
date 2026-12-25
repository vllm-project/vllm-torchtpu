# SPDX-License-Identifier: Apache-2.0
"""CSA2 cache encoding, publication, gathering and address preparation.

This is a distinct quantization policy from the epic NoPE/FP32-scale-periodic
plus BF16 RoPE cache. Callers must opt into that policy, not reinterpret an
existing native cache as these words.
"""

import functools
import math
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


@functools.partial(jax.jit, static_argnames=("deep",))
def gather_csa2_kv_sc(
    words: jax.Array | tuple[jax.Array, jax.Array],
    scales: jax.Array | tuple[jax.Array, jax.Array],
    records: jax.Array,
    *,
    deep: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """SparseCore producer; invalid rows are zeroed once before any reuse.

    ``deep`` keeps three staging slots in flight and zeroes invalid rows with
    a masked DMA instead of clearing every slot with vector stores.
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
    if not records.size:
        return jnp.zeros((*records.shape, 128), jnp.int32), jnp.zeros(
            records.shape, jnp.float32
        )
    if deep:
        return _gather_sc_banked_deep(banks, scale_banks, records)
    return _gather_sc_banked(banks, scale_banks, records)


def _worker_block(core, step, steps: int):
    """Block of selections a gather worker reads at pipeline ``step``: each
    worker takes one contiguous run of ``steps`` blocks.

    Adjacent queries select largely the same rows. Workers running at once on
    adjacent queries read the same rows at the same time and those reads queue;
    with one run per worker, concurrent reads come from distant queries.
    """
    return core * steps + step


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
    steps_total = (count + padding) // block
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
            base = (
                _worker_block(core, pl.program_id(0), steps_total) * subchunks * lanes
            )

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
            grid=(steps_total,),
            in_specs=(
                pl.BlockSpec(
                    (lanes * subchunks,),
                    lambda b: (_worker_block(core, b, steps_total),),
                ),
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


def _deep_subchunks(count: int, cores: int, lanes: int, streams: int) -> int:
    """Lane groups per worker block of the deep gather: the most, up to 512
    ids a block, whose blocks tile ``count`` exactly, so no worker gathers
    padding and no output rows are sliced off (48 tokens: 24 groups, where 32
    left 8 of 32 workers gathering zero rows and cost an output copy).

    A block stays whole 128-id tiles and whole ``streams`` groups, with at
    least two pipeline steps; 32 groups when nothing divides.
    """
    largest, step = 512 // lanes, math.lcm(streams, 128 // lanes)
    if count % (cores * lanes) == 0:
        per_worker = count // (cores * lanes)
        for subchunks in range(largest, 2 * streams - 1, -step):
            if per_worker % subchunks == 0:
                return subchunks
    return largest


def _gather_sc_banked_deep(words, scales, records):
    """``_gather_sc_banked`` with three slots and DMA-zeroed invalid rows.

    The gather for step i + 2 is issued while step i's rows are written, so
    two gathers are in flight instead of one. Each 16-id stream is filled by
    one masked gather per bank plus a masked gather of zero rows for negative
    ids, so every staged row has exactly one writer and no slot is cleared.
    Each negative id in flight reads its own zero row (per gather in flight,
    core, stream and lane): reads that all hit one row queue behind each other.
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
    subchunks = _deep_subchunks(count, cores, lanes, streams)
    block = cores * lanes * subchunks
    padding = -count % block
    steps_total = (count + padding) // block
    indices = jnp.pad(records.reshape(-1), (0, padding), constant_values=-1)
    zero_rows = 2 * cores * streams * lanes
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
    ):
        core = jax.lax.axis_index((mesh.core_axis_name, mesh.subcore_axis_name))
        split = word_refs[0].shape[0]
        steps = subchunks // streams

        def outer(ids):
            base = (
                _worker_block(core, pl.program_id(0), steps_total) * subchunks * lanes
            )

            def gather(step, wait=False):
                slot = step % slots
                for stream in range(streams):
                    selected = ids[pl.ds((step * streams + stream) * lanes, lanes)]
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
                    offset = base + (step * streams + stream) * lanes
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
            grid=(steps_total,),
            in_specs=(
                pl.BlockSpec(
                    (lanes * subchunks,),
                    lambda b: (_worker_block(core, b, steps_total),),
                ),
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
        )(
            words,
            # pyrefly: ignore[bad-argument-count]
            scales,
            zero_words,
            zero_scales,
            indices,
        ),
    )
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
    """
    tokens = positions.shape[0]
    requests = block_table.shape[0]
    if (
        block_table.ndim != 2
        or block_table.shape[1] < 1
        or starts.shape != (requests + 1,)
        or minimum_visible.shape != (requests,)
        or not tokens
        or page_size not in (8, 16, 32, 64)
        and (page_size < 128 or page_size % 128)
        or page_stride % page_size
        or row_offset % page_size
    ):
        raise ValueError("CSA2 requires nonempty, whole-page aligned SWA metadata")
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
        block_table, jnp.minimum(logical_pages, block_table.shape[1] - 1), axis=1
    )
    physical = blocks * (page_stride // page_size) + row_offset // page_size
    visible = (
        (count[:, None] > 0)
        & (logical_pages < block_table.shape[1])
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
    req = _requests(starts, tokens, onehot=onehot_requests)
    current_blocks = block_table[
        req, jnp.minimum(positions // page_size, block_table.shape[1] - 1)
    ]
    records = row_offset + current_blocks * page_stride + positions % page_size
    records = jnp.where(jnp.arange(tokens) < starts[-1], records, -1)
    return metadata, jnp.stack((left, right), axis=1), records.astype(jnp.int32)


SWA_TABLE_LANES = 128
# Block-table entries each request's DMA brings in: two lane-aligned rows of
# 128, so the first SWA page and the C - 1 after it fit wherever it starts.
_SWA_WINDOW = 2 * SWA_TABLE_LANES


@functools.partial(
    jax.jit,
    static_argnames=("page_size", "page_stride", "non_causal", "onehot_requests"),
)
def prepare_swa_metadata_tables(
    tables: tuple[jax.Array, ...],
    starts: jax.Array,
    positions: jax.Array,
    minimum: jax.Array,
    *,
    page_size: int,
    page_stride: int,
    non_causal: bool = False,
    onehot_requests: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``prepare_swa_metadata`` at row offset 0 for G [R, W] block tables, flat
    or not: [G, R, 2 + C] metadata, the shared [R, 2] bounds and [G, T]
    records.

    The tables stay separate inputs: stacking them would copy every table.
    """
    from vllm_torchtpu.kernels.experimental import decode_preparation as prep

    requests, tokens = minimum.shape[0], positions.shape[0]
    width = tables[0].size // requests
    if (
        minimum.ndim != 1
        or starts.shape != (requests + 1,)
        or any(table.size != requests * width for table in tables)
        or not width
        or not tokens
        or page_size not in (8, 16, 32, 64)
        and (page_size < 128 or page_size % 128)
        or page_stride % page_size
    ):
        raise ValueError("CSA2 requires nonempty, whole-page aligned SWA metadata")
    columns = (tokens + 128 + page_size - 1) // page_size + 1
    if prep.admit(
        "swa_metadata",
        prep.first_problem(
            (requests <= SWA_TABLE_LANES, f"{requests} requests"),
            (2 + columns <= SWA_TABLE_LANES, f"{columns} page columns"),
            (
                width % SWA_TABLE_LANES == 0 and width >= _SWA_WINDOW,
                f"block table width {width}",
            ),
            (page_size & (page_size - 1) == 0, f"page size {page_size}"),
        ),
        tokens=tokens,
        buckets=prep.SWA_METADATA_TOKENS,
    ):
        return _swa_metadata_tables(
            tuple(table.reshape(-1) for table in tables),
            starts,
            positions,
            minimum,
            page_size=page_size,
            page_stride=page_stride,
            non_causal=non_causal,
        )
    results = [
        prepare_swa_metadata(
            table.reshape(requests, width),
            starts,
            positions,
            minimum,
            page_size=page_size,
            page_stride=page_stride,
            row_offset=0,
            non_causal=non_causal,
            onehot_requests=onehot_requests,
        )
        for table in tables
    ]
    metadata = jnp.stack([result[0] for result in results])
    records = jnp.stack([result[2] for result in results])
    return metadata, results[0][1], records


def _swa_metadata_tables(
    tables, starts, positions, minimum, *, page_size, page_stride, non_causal
):
    """One TensorCore call for ``prepare_swa_metadata_tables``.

    Each real request's block-table window is DMAed from every table; padded
    requests move nothing. Requests sit on sublanes, so each request's window
    and metadata row share a vector row. Records read the window too, which
    relies on csa2's contract that a request's positions are contiguous.
    """
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.kernels.experimental.decode_preparation import take_along

    groups, tokens, requests = len(tables), positions.shape[0], minimum.shape[0]
    width = tables[0].shape[0] // requests
    columns = (tokens + 128 + page_size - 1) // page_size + 1
    back = 128 if non_causal else 127
    shift = page_size.bit_length() - 1
    lanes = SWA_TABLE_LANES
    padded = -(-tokens // lanes) * lanes

    def window_start(page):
        return jnp.minimum(page & -lanes, width - _SWA_WINDOW)

    def kernel(starts_s, positions_s, starts_v, positions_v, minimum_v, *refs):
        table_refs = refs[:groups]
        meta_ref, bounds_ref, records_ref, windows, sem = refs[groups:]

        def each_real_request(fn):
            def body(r, carry):
                begin = starts_s[r]
                first = positions_s[jnp.minimum(begin, tokens - 1)]
                offset = r * width + window_start(jnp.maximum(first - back, 0) >> shift)

                def copies(_, c):
                    for g in range(groups):
                        fn(
                            pltpu.make_async_copy(
                                table_refs[g].at[
                                    pl.ds(pl.multiple_of(offset, lanes), _SWA_WINDOW)
                                ],
                                windows.at[g, r, 0],
                                sem,
                            )
                        )
                    return c

                # A 0/1-trip loop branches; pl.when would predicate the DMAs.
                real = (starts_s[r + 1] > begin).astype(jnp.int32)
                return jax.lax.fori_loop(0, real, copies, carry)

            jax.lax.fori_loop(0, requests, body, 0)

        each_real_request(lambda copy: copy.start())
        each_real_request(lambda copy: copy.wait())

        # Per-request scalars as [R, 1] columns: one transpose of their rows.
        row = ((0, 0), (0, lanes - requests))
        stacked = jnp.concatenate(
            [
                jnp.pad(starts_v[:, :requests], row),
                jnp.pad(starts_v[:, 1:], row),
                jnp.pad(minimum_v[...], row),
                jnp.zeros((5, lanes), jnp.int32),
            ]
        ).T[:requests]
        lo, hi, visible_minimum = stacked[:, 0:1], stacked[:, 1:2], stacked[:, 2:3]
        pos = jnp.pad(positions_v[...], ((0, 0), (0, padded - tokens)))
        token = jax.lax.broadcasted_iota(jnp.int32, (requests, padded), 1)
        first = jnp.sum(
            jnp.where(token == jnp.minimum(lo, tokens - 1), pos, 0),
            axis=1,
            keepdims=True,
        )
        real = hi > lo
        left = jnp.where(real, jnp.maximum(first - back, 0), 0)
        right = jnp.where(real, first + hi - lo, 0)
        first_page = left >> shift
        start = window_start(first_page)

        def pick(window, index):
            low = take_along(window[:, :lanes], index & (lanes - 1), 1)
            high = take_along(window[:, lanes:], index & (lanes - 1), 1)
            return jnp.where(index < lanes, low, high)

        column = jax.lax.broadcasted_iota(jnp.int32, (requests, lanes), 1)
        logical = first_page + column
        visible = real & (logical < width) & (logical * page_size < right)
        page_index = jnp.minimum(logical, width - 1) - start
        bounds_ref[...] = jnp.where(column == 0, left, right)[:, :2]
        for g in range(groups):
            window = windows[g, :, 0, :]
            pages = jnp.where(
                visible, pick(window, page_index) * (page_stride // page_size), 0
            )
            metadata = jnp.where(
                column == 0,
                first_page * page_size,
                jnp.where(column == 1, visible_minimum, pltpu.roll(pages, 2, 1)),
            )
            meta_ref[g] = metadata[:, : 2 + columns]
            for chunk in range(0, padded, lanes):
                chunk_pos = pos[:, chunk : chunk + lanes]
                chunk_token = token[:, chunk : chunk + lanes]
                owner = (chunk_token >= lo) & (chunk_token < hi)
                current = pick(
                    window, jnp.minimum(chunk_pos >> shift, width - 1) - start
                )
                block = jnp.sum(jnp.where(owner, current, 0), axis=0, keepdims=True)
                records = block * page_stride + (chunk_pos & (page_size - 1))
                records = jnp.where(chunk_token[:1] < starts_s[requests], records, -1)
                size = min(lanes, tokens - chunk)
                records_ref[pl.ds(g, 1), pl.ds(chunk, size)] = records[:, :size]

    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    return pl.pallas_call(
        kernel,
        in_specs=[smem, smem, vmem, vmem, vmem] + [hbm] * groups,
        out_specs=(vmem, vmem, vmem),
        out_shape=(
            jax.ShapeDtypeStruct((groups, requests, 2 + columns), jnp.int32),
            jax.ShapeDtypeStruct((requests, 2), jnp.int32),
            jax.ShapeDtypeStruct((groups, tokens), jnp.int32),
        ),
        # [G, R, 1, window]: each request's window owns a tile, so the DMA's
        # request index is on a major dim.
        scratch_shapes=[
            pltpu.VMEM((groups, requests, 1, _SWA_WINDOW), jnp.int32),
            pltpu.SemaphoreType.DMA,
        ],
        name="csa2_swa_metadata_tables",
    )(
        starts,
        positions,
        starts.reshape(1, -1),
        positions.reshape(1, -1),
        minimum.reshape(1, -1),
        *(pltpu.with_memory_space_constraint(t, pltpu.HBM) for t in tables),
    )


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
