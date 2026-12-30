# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact SparseCore top-k that scans only the highest-maximum key blocks.

Block maxima, reduced on SparseCore, rank the blocks first. Every key scoring
above the `blocks`-th largest block maximum lies in the top `blocks` blocks,
and each of those blocks holds a key at or above it (publication forces one
to +inf). With `blocks > k` their keys therefore contain a valid top-k, so
only they are gathered and radix-selected instead of the whole score row.

Rows that fit SparseCore VMEM stay resident. Wider rows (1M-token contexts)
stream: maxima come from chunked score reads, and only the chosen blocks are
fetched from HBM.
"""

import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental import xla_metadata
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from vllm_torchtpu.kernels.deepseek_v41.index_selection.publication import Radix
from vllm_torchtpu.kernels.deepseek_v41.index_selection.streaming_topk import (
    RADIX_BUCKETS,
    _ordered_bits,
)


def default_blocks(k: int, lanes: int, forced: bool = True) -> int:
    """Lane-aligned blocks whose maxima give k true keys; a forced block adds one."""
    return pl.cdiv(k + forced, lanes) * lanes


def _length_words(rows: int) -> int:
    """One-dimensional lengths, padded to whole lane-aligned HBM rows."""
    lanes = pltpu.get_tpu_info().num_lanes
    return pl.cdiv(rows, lanes) * lanes


def _chunk(width: int) -> int:
    """Score keys per streamed read when the row is not resident."""
    return math.gcd(width, 8192)


def _vmem_words(rows, width, block_width, k, blocks, block_size, buffers, resident):
    # Resident rows keep whole score rows; streamed rows keep two chunks and
    # the chosen blocks' fetched keys.
    rows_words = (
        buffers * width if resident else 2 * _chunk(width) + blocks * block_size
    )
    keys = blocks * block_size + plsc.get_sparse_core_info().num_lanes
    return (
        rows_words
        # Block maxima, later the kept keys' bits.
        + max(buffers * block_width, keys)
        + RADIX_BUCKETS
        + blocks
        # Kept key IDs, and published IDs (at most as many).
        + 2 * keys
        + k
        + _length_words(rows)
    )


def _plan(rows, width, block_width, k, blocks, block_size, allow_resident=True):
    """(resident, buffers): resident rows when they fit, double-buffered if room."""
    capacity = plsc.get_sparse_core_info().vmem_capacity_bytes
    sizes = (rows, width, block_width, k, blocks, block_size)
    for resident in (True, False)[not allow_resident :]:
        for buffers in (2, 1):
            if 4 * _vmem_words(*sizes, buffers, resident) <= capacity:
                return resident, buffers
    return None


def is_supported(
    rows: int, width: int, k: int, block_size: int, given_maxima: bool = False
) -> bool:
    """Lane-aligned shapes whose block maxima fit SparseCore VMEM.

    `given_maxima`: the caller supplies the maxima, which streams the rows.
    """
    if jax.default_backend() != "tpu":
        return False
    info = pltpu.get_tpu_info()
    sc = info.sparse_core
    if sc is None or rows < 1 or block_size < 1 or sc.num_lanes % block_size:
        return False
    if given_maxima and block_size < 2:
        return False
    alignment = info.num_lanes
    if width % alignment or k % alignment or not 0 < k < width:
        return False
    blocks = default_blocks(k, sc.num_lanes)
    block_width = pl.cdiv(pl.cdiv(width, block_size), alignment) * alignment
    plan = _plan(rows, width, block_width, k, blocks, block_size, not given_maxima)
    # Streamed rows fetch whole vectors of blocks in tile-aligned spans.
    span = sc.num_lanes * block_size
    streamable = _chunk(width) % span == 0 and span % alignment == 0
    return blocks * block_size < width and plan is not None and (plan[0] or streamable)


def _row_plan(rows, width, k, block_size, publish, allow_resident=True):
    """block_topk's (resident, buffers) for a supported shape."""
    lanes = plsc.get_sparse_core_info().num_lanes
    alignment = pltpu.get_tpu_info().num_lanes
    blocks = default_blocks(k, lanes, forced=bool(publish))
    block_width = pl.cdiv(pl.cdiv(width, block_size), alignment) * alignment
    return _plan(rows, width, block_width, k, blocks, block_size, allow_resident)


# Not jitted: an inner jit boundary would drop the scheduling-group metadata.
def block_topk(
    scores: jax.Array,
    lengths: jax.Array,
    *,
    k: int,
    block_size: int,
    publish: int = 0,
    maxima: jax.Array | None = None,
    scheduling_group_id: int | None = None,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Return ascending top-k key IDs per row, padded with -1.

    Args:
        scores: FP32 [rows, width]; keys at or past a row's length are -inf.
        lengths: Int32 [rows] visible keys, clipped to [0, width].
        k: Selected keys per row. Negative infinity is never selected.
        block_size: Keys per block maximum.
        publish: Also return the IDs of the `publish` highest block maxima,
            the newest visible block forced first; ascending, -1 padded, and
            ties keep the lowest IDs.
        maxima: Optional FP32 [rows, cdiv(width, block_size) or more] maxima
            of each row's `block_size`-key blocks, as `scores` holds them (so
            -inf from a row's length to the end of its last block); past it
            they may hold anything, and are masked. Given, the kernel reads
            them instead of reducing the scores, and fetches only the chosen
            blocks' keys.
        scheduling_group_id: Optional XLA scheduling-group ID.
    """
    rows, width = scores.shape
    sc = plsc.get_sparse_core_info()
    lanes, alignment = sc.num_lanes, pltpu.get_tpu_info().num_lanes
    if (
        scores.dtype != jnp.float32
        or lengths.shape != (rows,)
        or not is_supported(rows, width, k, block_size, maxima is not None)
        or publish % lanes
    ):
        raise ValueError("Unsupported block top-k shapes or dtypes")
    blocks = default_blocks(k, lanes, forced=bool(publish))
    candidates = blocks * block_size
    block_width = pl.cdiv(pl.cdiv(width, block_size), alignment) * alignment
    given = maxima is not None
    if given and (
        maxima.dtype != jnp.float32
        or maxima.shape[0] != rows
        or maxima.shape[1] < pl.cdiv(width, block_size)
    ):
        raise ValueError("Block maxima must be FP32 [rows, blocks] or wider")
    lengths = jnp.clip(lengths.astype(jnp.int32), 0, width)
    # 1-D: a [rows, lanes] buffer pads each row to 128 lanes in VMEM.
    token_lengths = jnp.pad(lengths, (0, _length_words(rows) - rows))
    plan = _row_plan(rows, width, k, block_size, publish, allow_resident=not given)
    assert plan is not None
    resident, buffers = plan
    chunk = _chunk(width)
    # Given maxima are read in whole chunks of their row.
    maxima_chunk = math.gcd(block_width, 8192)
    inputs = (scores, token_lengths)
    if given:
        columns = min(maxima.shape[1], block_width)
        maxima = jnp.pad(maxima[:, :columns], ((0, 0), (0, block_width - columns)))
        inputs += (maxima,)
    # Streamed rows read scores in two alternating chunks.
    score_words = buffers * width if resident else lanes if given else 2 * chunk
    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core",
        subcore_axis_name="subcore",
        num_cores=min(sc.num_cores, pl.cdiv(rows, sc.num_subcores)),
    )
    out_types = (jax.ShapeDtypeStruct((rows, k), jnp.int32),)
    if publish:
        out_types += (jax.ShapeDtypeStruct((rows, publish), jnp.int32),)

    @pl.kernel(
        out_type=out_types,
        mesh=mesh,
        scratch_types=dict(
            score_buffers=pltpu.VMEM((score_words,), jnp.float32),
            # Block maxima, then the kept keys' bits.
            maxima=pltpu.VMEM((max(block_width, candidates + lanes),), jnp.float32),
            histogram=pltpu.VMEM((RADIX_BUCKETS,), jnp.int32),
            # The chosen block IDs, then the selected key IDs.
            selected=pltpu.VMEM((blocks + k,), jnp.int32),
            published=pltpu.VMEM((max(publish, lanes),), jnp.int32),
            key_ids=pltpu.VMEM((candidates + lanes,), jnp.int32),
            limits=pltpu.VMEM((_length_words(rows),), jnp.int32),
            # Streamed rows: the chosen blocks' keys, fetched from HBM.
            fetched=pltpu.VMEM((lanes if resident else candidates,), jnp.float32),
            score_sems=pltpu.SemaphoreType.DMA((2,)),
            maxima_sem=pltpu.SemaphoreType.DMA,
            output_sem=pltpu.SemaphoreType.DMA,
            length_sem=pltpu.SemaphoreType.DMA,
            publish_sem=pltpu.SemaphoreType.DMA,
            fetch_sem=pltpu.SemaphoreType.DMA,
        ),
        compiler_params=pltpu.CompilerParams(needs_layout_passes=False),
        name="block_topk",
    )
    def kernel(
        score_ref,
        length_ref,
        *refs,
        score_buffers,
        maxima,
        histogram,
        selected,
        published,
        key_ids,
        limits,
        fetched,
        score_sems,
        maxima_sem,
        output_sem,
        length_sem,
        publish_sem,
        fetch_sem,
    ):
        maxima_ref, (out_ref, *publish_refs) = (
            (refs[0], refs[1:]) if given else (None, refs)
        )
        radix = Radix(histogram, lanes)
        block_ids = selected.at[pl.ds(0, blocks)]
        output = selected.at[pl.ds(blocks, k)]
        strided = [radix.lane_ids * block_size + j for j in range(block_size)]
        first = jax.lax.axis_index("core") * mesh.num_subcores
        first += jax.lax.axis_index("subcore")
        stride = mesh.num_cores * mesh.num_subcores

        span = lanes * block_size

        def block_max(window):
            """Lane j reduces block j of a `span`-key window. The stride-
            `block_size` offsets are constant; SC loads reject strided slices."""
            values = plsc.load_gather(window, [strided[0]])
            for offset in strided[1:]:
                values = jnp.maximum(values, plsc.load_gather(window, [offset]))
            return values

        def row_copy(row_id, slot):
            """The copy of a resident row's scores into its buffer slot."""
            return pltpu.make_async_copy(
                score_ref.at[row_id],
                score_buffers.at[pl.ds(slot * width, width)],
                score_sems.at[slot],
            )

        def start_row(row_id, slot):
            if resident:
                row_copy(row_id, slot).start()

        def stream_maxima(row_id, tokens):
            """Reduce the visible chunks' block maxima, reading two chunks ahead."""
            reads = pl.cdiv(tokens, chunk)

            def read(c, s):
                return pltpu.make_async_copy(
                    score_ref.at[row_id, pl.ds(c * chunk, chunk)],
                    score_buffers.at[pl.ds(s * chunk, chunk)],
                    score_sems.at[s],
                )

            pl.when(reads > 0)(lambda: read(0, 0).start())

            @pl.loop(0, reads)
            def reduce_chunk(c):
                s = c % 2
                read(c, s).wait()
                pl.when(c + 1 < reads)(lambda: read(c + 1, 1 - s).start())

                @plsc.parallel_loop(0, chunk // span, unroll=8)
                def reduce(i):
                    window = score_buffers.at[pl.ds(s * chunk + i * span, span)]
                    start = c * (chunk // block_size) + i * lanes
                    maxima[pl.ds(start, lanes)] = block_max(window)

        def read_maxima(row_id, live_blocks):
            """Copy the chunks of given maxima that hold the visible blocks."""

            def copy(c):
                window = pl.ds(c * maxima_chunk, maxima_chunk)
                return pltpu.make_async_copy(
                    maxima_ref.at[row_id, window], maxima.at[window], maxima_sem
                )

            reads = pl.cdiv(live_blocks, maxima_chunk)
            pl.loop(0, reads)(lambda c: copy(c).start())
            pl.loop(0, reads)(lambda c: copy(0).wait())

        def fetch_blocks(row_id, count):
            """DMA the keys of the first `count` chosen blocks into `fetched`.

            Whole vectors of block IDs are read, so lane extraction stays off
            each copy; blocks past `count` (-1) fetch block 0 unread.
            """
            vectors = pl.cdiv(count, lanes)

            @pl.loop(0, vectors)
            def start(v):
                ids = block_ids[pl.ds(v * lanes, lanes)]
                columns = jnp.maximum(ids, 0) * block_size
                for j in range(lanes):
                    column = pl.multiple_of(columns[j], block_size)
                    pltpu.make_async_copy(
                        score_ref.at[row_id, pl.ds(column, block_size)],
                        fetched.at[pl.ds((v * lanes + j) * block_size, block_size)],
                        fetch_sem,
                    ).start()

            # One wait for every copy: a descriptor of their total size, of the
            # same HBM-to-VMEM kind so the semaphore counts the same units.
            words = pl.ds(0, pl.multiple_of(vectors * span, span))

            @pl.when(vectors > 0)
            def _():
                pltpu.make_async_copy(
                    score_ref.at[row_id, words], fetched.at[words], fetch_sem
                ).wait()

        length_copy = pltpu.async_copy(length_ref, limits, length_sem)
        pl.when(first < rows)(lambda: start_row(first, 0))
        length_copy.wait()

        @pl.loop(first, rows, step=stride)
        def row(row_id):
            slot = ((row_id - first) // stride) % buffers
            if resident:
                row_copy(row_id, slot).wait()
            if buffers == 2:
                pl.when(row_id + stride < rows)(
                    lambda: start_row(row_id + stride, 1 - slot)
                )
            tokens = plsc.load_gather(limits, [jnp.full(lanes, row_id, jnp.int32)])[0]

            # Stage 1: the top `blocks` blocks by maximum, in block order.
            live_blocks = pl.cdiv(tokens, block_size)
            block_chunks = pl.cdiv(live_blocks, lanes)
            base = slot * width
            if given:
                read_maxima(row_id, live_blocks)
            elif not resident:
                stream_maxima(row_id, tokens)
            radix.clear()

            def block_values(i):
                if not resident:
                    return maxima[pl.ds(i * lanes, lanes)]
                # Blocks past the length read in-row keys; the caller masks them.
                return block_max(score_buffers.at[pl.ds(base + i * span, span)])

            @plsc.parallel_loop(0, block_chunks, unroll=8)
            def prepare_blocks(i):
                positions = radix.positions(i)
                values = block_values(i)
                if publish:
                    # Publication rule: the newest visible block always wins.
                    values = jnp.where(positions == live_blocks - 1, jnp.inf, values)
                live = positions < live_blocks
                bits = _ordered_bits(jnp.where(live, values, -jnp.inf))
                maxima[pl.ds(i * lanes, lanes)] = bits.view(jnp.float32)
                radix.add(bits)

            publish_copy = None
            if publish:
                (publish_ref,) = publish_refs
                top = radix.threshold(maxima, block_chunks, publish)
                radix.emit(maxima, block_chunks, publish, top, published)
                publish_copy = pltpu.async_copy(
                    published, publish_ref.at[row_id], publish_sem
                )
                # The selection consumed the histogram; refill its top byte.
                radix.clear()

                @plsc.parallel_loop(0, block_chunks, unroll=8)
                def refill(i):
                    radix.add(maxima[pl.ds(i * lanes, lanes)].view(jnp.uint32))

            # Stage 1 selects blocks, stage 2 their keys, through one copy of
            # the selection: the SparseCore loads the program on every call.
            def select(stage, chunks):
                keys = stage == 1
                quota = jnp.where(keys, k, blocks)
                selection = radix.threshold(maxima, chunks, quota)

                @pl.when(keys & (row_id > first))
                def wait_previous_output():
                    pltpu.make_async_copy(
                        output, out_ref.at[row_id - stride], output_sem
                    ).wait()

                def ids(i):
                    kept = key_ids[pl.ds(jnp.where(keys, i * lanes, 0), lanes)]
                    return jnp.where(keys, kept, radix.positions(i))

                offset = jnp.where(keys, blocks, 0)
                radix.emit(maxima, chunks, quota, selection, selected, ids, offset)

                # After stage 1: the chosen blocks' keys, from the resident row
                # or HBM, replace the block maxima.
                total, _, gate, _, _ = selection
                chosen_blocks = jnp.where(keys, 0, jnp.minimum(total, blocks))
                key_chunks = pl.cdiv(chosen_blocks * block_size, lanes)
                if not resident:
                    fetch_blocks(row_id, chosen_blocks)
                radix.clear()

                # Each chosen block holds a key at or above the blocks' gate, so
                # the k-th largest key does too: keep only such keys, in order.
                @plsc.parallel_loop(
                    0, key_chunks, carry=jnp.zeros(lanes, jnp.int32), unroll=4
                )
                def gather_keys(i, kept):
                    candidate = radix.positions(i)
                    owner = plsc.load_gather(block_ids, [candidate // block_size])
                    owned = owner * block_size + candidate % block_size
                    valid = (owner >= 0) & (owned < tokens)
                    if resident:
                        index = base + jnp.where(valid, owned, 0)
                        values = plsc.load_gather(score_buffers, [index])
                    else:
                        values = fetched[pl.ds(i * lanes, lanes)]
                    bits = _ordered_bits(jnp.where(valid, values, -jnp.inf))
                    above = bits >= gate
                    slots = kept + plsc.cumsum(above.astype(jnp.int32)) - 1
                    plsc.store_scatter(
                        maxima, [slots], bits.view(jnp.float32), mask=above
                    )
                    plsc.store_scatter(key_ids, [slots], owned, mask=above)
                    radix.add(jnp.where(above, bits, jnp.uint32(0)))
                    return kept + plsc.all_reduce_population_count(above)

                # Zero bits pad the last vector below every selected key.
                plsc.store_scatter(
                    maxima,
                    [gather_keys + radix.lane_ids],
                    jnp.zeros(lanes, jnp.float32),
                )
                return jnp.where(keys, chunks, pl.cdiv(gather_keys[0], lanes))

            jax.lax.fori_loop(0, 2, select, block_chunks)
            if publish_copy is not None:
                publish_copy.wait()
            pltpu.async_copy(output, out_ref.at[row_id], output_sem)
            if buffers == 1:
                pl.when(row_id + stride < rows)(lambda: start_row(row_id + stride, 0))

        @pl.when(first < rows)
        def drain():
            last_row = first + ((rows - 1 - first) // stride) * stride
            pltpu.make_async_copy(output, out_ref.at[last_row], output_sem).wait()

    result = kernel(*inputs)
    if scheduling_group_id is not None:
        result = jax.tree.map(
            lambda x: xla_metadata.set_xla_metadata(
                x, _scheduling_group_id=scheduling_group_id
            ),
            result,
        )
    return result if publish else result[0]
