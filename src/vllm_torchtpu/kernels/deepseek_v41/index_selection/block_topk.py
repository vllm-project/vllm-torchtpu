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
)


def default_blocks(k: int, lanes: int, forced: bool = True) -> int:
    """Lane-aligned blocks whose maxima give k true keys; a forced block adds one."""
    return pl.cdiv(k + forced, lanes) * lanes


def _length_words(rows: int) -> int:
    """One-dimensional lengths, padded to whole lane-aligned HBM rows."""
    lanes = pltpu.get_tpu_info().num_lanes
    return pl.cdiv(rows, lanes) * lanes


def _chunk_size(width: int) -> int:
    """Elements per DMA when streaming a score or maxima row."""
    return math.gcd(width, 8192)


def is_supported(
    rows: int,
    width: int,
    k: int,
    block_size: int,
    given_maxima: bool = False,
    maxima_block: int | None = None,
    publish_maxima: int = 0,
) -> bool:
    """Lane-aligned shapes whose block maxima fit SparseCore VMEM.

    `given_maxima`: the caller supplies the maxima, which streams the rows;
    `maxima_block` keys each (default `block_size`), folded into blocks.
    """
    given = (maxima_block or block_size) if given_maxima else None
    return (
        _selection_plan(rows, width, k, block_size, given, publish_maxima) is not None
    )


def _selection_plan(
    rows, width, k, block_size, maxima_block, publish_fine, forced=True
):
    if jax.default_backend() != "tpu":
        return None
    info = pltpu.get_tpu_info()
    sc = info.sparse_core
    if sc is None or rows < 1 or block_size < 1 or sc.num_lanes % block_size:
        return None
    alignment = info.num_lanes
    if (
        width % alignment
        or k % alignment
        or not 0 < k < width
        or publish_fine % sc.num_lanes
    ):
        return None
    block_width = pl.cdiv(pl.cdiv(width, block_size), alignment) * alignment
    fetch_limit = default_blocks(k, sc.num_lanes, forced)
    blocks, fetch_block = fetch_limit, block_size
    chunk = _chunk_size(width)
    if maxima_block is not None:
        fold = block_size // maxima_block
        if block_size % maxima_block or fold & (fold - 1):
            return None
        if fold > 1:
            if fold * _chunk_size(block_width) > 2 * chunk:
                return None
            if publish_fine:
                if publish_fine <= k or fold > maxima_block:
                    return None
                blocks, fetch_block = publish_fine, maxima_block
    if blocks * fetch_block >= width:
        return None
    candidates = fetch_limit * fetch_block
    # Fine selection stages all children of the winning parents, then reuses
    # that buffer for the scores of the shortlisted children.
    fetched = max(candidates, blocks * (block_size // fetch_block))
    fixed_words = (
        RADIX_BUCKETS + blocks + max(blocks, candidates) + k + _length_words(rows)
    )
    for resident in (True, False) if maxima_block is None else (False,):
        if not resident and chunk % (sc.num_lanes * block_size):
            continue
        for buffers in (2, 1):
            score_words = buffers * width if resident else 2 * chunk + fetched
            words = fixed_words + buffers * block_width + score_words
            if 4 * words <= sc.vmem_capacity_bytes:
                return block_width, blocks, fetch_limit, fetch_block, resident, buffers
    return None


# Not jitted: an inner jit boundary would drop the scheduling-group metadata.
def block_topk(
    scores: jax.Array,
    lengths: jax.Array,
    *,
    k: int,
    block_size: int,
    publish: int = 0,
    maxima: jax.Array | None = None,
    maxima_block: int | None = None,
    publish_maxima: bool = False,
    scheduling_group_id: int | None = None,
    live_rows: jax.Array | None = None,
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
        maxima: Optional FP32 [rows, cdiv(width, maxima_block) or more] maxima
            of each row's `maxima_block`-key blocks, as `scores` holds them;
            blocks past a row's length are never read. Given, the kernel
            reads them instead of reducing the scores, and fetches only the
            chosen blocks' keys.
        maxima_block: Keys per given maximum, a power-of-two divisor of
            `block_size` (default `block_size`); finer maxima are folded as
            they are read, for blocks whose maxima would not fit VMEM.
        publish_maxima: Publish IDs at the supplied maxima granularity.
        live_rows: Runtime upper bound on rows processed by each subcore.
        scheduling_group_id: Optional XLA scheduling-group ID.
    """
    rows, width = scores.shape
    sc = plsc.get_sparse_core_info()
    lanes = sc.num_lanes
    given = maxima is not None
    maxima_block = maxima_block or block_size
    dynamic_rows = live_rows is not None
    plan = _selection_plan(
        rows + int(dynamic_rows),
        width,
        k,
        block_size,
        maxima_block if given else None,
        publish if publish_maxima else 0,
        forced=bool(publish),
    )
    if (
        plan is None
        or scores.dtype != jnp.float32
        or lengths.shape != (rows,)
        or publish % lanes
    ):
        raise ValueError("Unsupported block top-k shapes or dtypes")
    block_width, blocks, fetch_limit, fetch_block, resident, buffers = plan
    fold = block_size // maxima_block
    fine = fetch_block != block_size
    candidates = fetch_limit * fetch_block
    if given and (
        maxima.dtype != jnp.float32
        or maxima.shape[0] != rows
        or maxima.shape[1] < pl.cdiv(width, maxima_block)
    ):
        raise ValueError(
            "Block maxima must be FP32 [rows, cdiv(width, maxima_block)] or wider"
        )
    lengths = jnp.clip(lengths.astype(jnp.int32), 0, width)
    # 1-D: a [rows, lanes] buffer pads each row to 128 lanes in VMEM.
    limit_words = _length_words(rows + int(dynamic_rows))
    token_lengths = jnp.pad(lengths, (0, limit_words - rows))
    if dynamic_rows:
        token_lengths = token_lengths.at[rows].set(live_rows)
    chunk = _chunk_size(width)
    # Given maxima are read in whole chunks of their row; folded ones are
    # staged in the score buffer, which streamed rows size for two chunks.
    maxima_chunk = _chunk_size(block_width)
    staged = fold * maxima_chunk if fold > 1 else lanes
    inputs = (scores, token_lengths)
    if maxima is not None:
        columns = min(maxima.shape[1], fold * block_width)
        maxima = jnp.pad(
            maxima[:, :columns], ((0, 0), (0, fold * block_width - columns))
        )
        inputs += (maxima,)
    # Streamed rows read scores in two alternating chunks.
    score_words = buffers * width if resident else staged if given else 2 * chunk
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
            maxima=pltpu.VMEM((block_width,), jnp.float32),
            histogram=pltpu.VMEM((RADIX_BUCKETS,), jnp.int32),
            block_ids=pltpu.VMEM((blocks,), jnp.int32),
            # Ordered key bits; first holds the published block IDs.
            keys=pltpu.VMEM((max(candidates, publish),), jnp.int32),
            output=pltpu.VMEM((k,), jnp.int32),
            limits=pltpu.VMEM((limit_words,), jnp.int32),
            # Streamed rows: the chosen blocks' keys, fetched from HBM.
            fetched=pltpu.VMEM(
                (lanes if resident else max(candidates, blocks * fold),),
                jnp.float32,
            ),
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
        block_ids,
        keys,
        output,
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
        first = jax.lax.axis_index("core") * mesh.num_subcores
        first += jax.lax.axis_index("subcore")
        stride = mesh.num_cores * mesh.num_subcores

        span = lanes * block_size

        def block_max(window, size):
            offsets = radix.lane_ids * size
            values = plsc.load_gather(window, [offsets])
            for j in range(1, size):
                values = jnp.maximum(values, plsc.load_gather(window, [offsets + j]))
            return values

        def scalar(ref, index):
            return plsc.load_gather(ref, [jnp.full(lanes, index, jnp.int32)])[0]

        def read_blocks(src, row, dst, count, size, sem, ids=None):
            """Issue all block DMAs before waiting on their shared semaphore."""

            def copy(slot, block):
                source = pl.ds(block * size, size)
                target = source if ids is None else pl.ds(slot * size, size)
                return pltpu.make_async_copy(src.at[row, source], dst.at[target], sem)

            @pl.loop(0, count)
            def issue(slot):
                block = slot if ids is None else scalar(ids, slot)
                copy(slot, block).start()

            pl.loop(0, count)(lambda _: copy(0, 0).wait())

        def expand_block_ids(parents, size, i):
            positions = radix.positions(i)
            parent = plsc.load_gather(parents, [positions // size])
            return parent, parent * size + positions % size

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
                    maxima[pl.ds(start, lanes)] = block_max(window, block_size)

        def read_maxima(row_id, live_blocks):
            """Copy the chunks of given maxima that hold the visible blocks."""
            assert maxima_ref is not None
            reads = pl.cdiv(live_blocks, maxima_chunk)
            if fold == 1:
                read_blocks(maxima_ref, row_id, maxima, reads, maxima_chunk, maxima_sem)
                return

            @pl.loop(0, reads)
            def fold_chunk(c):
                pltpu.async_copy(
                    maxima_ref.at[row_id, pl.ds(c * staged, staged)],
                    score_buffers.at[pl.ds(0, staged)],
                    maxima_sem,
                ).wait()

                @plsc.parallel_loop(0, maxima_chunk // lanes, unroll=8)
                def reduce(i):
                    window = score_buffers.at[pl.ds(i * lanes * fold, lanes * fold)]
                    maxima[pl.ds(c * maxima_chunk + i * lanes, lanes)] = block_max(
                        window, fold
                    )

        def select_and_publish_fine(row_id, tokens, parents, count):
            """Refine the best coarse blocks using their original fine maxima."""
            assert maxima_ref is not None
            # Each winning child has a winning parent, including at tied cutoffs.
            live = pl.cdiv(tokens, maxima_block)
            child_chunks = pl.cdiv(count * fold, lanes)

            def child_ids(i):
                return expand_block_ids(parents, fold, i)[1]

            @pl.loop(0, pl.cdiv(live, block_width))
            def read_slice(c):
                start = c * block_width
                pltpu.async_copy(
                    maxima_ref.at[row_id, pl.ds(start, block_width)],
                    maxima,
                    maxima_sem,
                ).wait()

                @plsc.parallel_loop(0, child_chunks, unroll=4)
                def gather(i):
                    ids = child_ids(i)
                    offset = ids - start
                    values = plsc.load_gather(
                        maxima, [jnp.clip(offset, 0, block_width - 1)]
                    )
                    valid = (offset >= 0) & (offset < block_width) & (ids < live)
                    values = jnp.where(ids == live - 1, jnp.inf, values)
                    window = pl.ds(i * lanes, lanes)
                    previous = jnp.where(c == 0, -jnp.inf, fetched[window])
                    fetched[window] = jnp.where(valid, values, previous)

            radix.prepare(
                fetched, child_chunks, lambda i: fetched[pl.ds(i * lanes, lanes)]
            )
            count = radix.select(
                fetched,
                child_chunks,
                block_ids,
                child_ids,
                preserve_histogram=fetch_limit < publish,
            )
            (publish_ref,) = publish_refs
            pltpu.async_copy(block_ids, publish_ref.at[row_id], publish_sem).wait()
            if fetch_limit < publish:
                # One winner may be forced. The other blocks each contribute
                # a true maximum, so these winners contain the exact token top-k.
                @pl.when(count > fetch_limit)
                def prune_fetches():
                    radix.select(
                        fetched,
                        child_chunks,
                        block_ids.at[pl.ds(0, fetch_limit)],
                        child_ids,
                    )

            return jnp.minimum(count, fetch_limit)

        length_copy = pltpu.async_copy(length_ref, limits, length_sem)
        if dynamic_rows:
            length_copy.wait()
            active = scalar(limits, rows)
            pl.when(first < active)(lambda: start_row(first, 0))
        else:
            active = rows
            pl.when(first < rows)(lambda: start_row(first, 0))
            length_copy.wait()

        @pl.loop(first, active, step=stride)
        def row(row_id):
            slot = ((row_id - first) // stride) % buffers
            if resident:
                row_copy(row_id, slot).wait()
            if buffers == 2:
                pl.when(row_id + stride < active)(
                    lambda: start_row(row_id + stride, 1 - slot)
                )
            tokens = scalar(limits, row_id)

            # Stage 1: the top `blocks` blocks by maximum, in block order.
            live_blocks = pl.cdiv(tokens, block_size)
            block_chunks = pl.cdiv(live_blocks, lanes)
            base = slot * width
            if given:
                read_maxima(row_id, live_blocks)
            elif not resident:
                stream_maxima(row_id, tokens)

            def block_values(i):
                positions = radix.positions(i)
                values = (
                    block_max(
                        score_buffers.at[pl.ds(base + i * span, span)], block_size
                    )
                    if resident
                    else maxima[pl.ds(i * lanes, lanes)]
                )
                if publish:
                    values = jnp.where(positions == live_blocks - 1, jnp.inf, values)
                return jnp.where(positions < live_blocks, values, -jnp.inf)

            radix.prepare(maxima, block_chunks, block_values, unroll=8)
            publish_copy = None
            if publish and not fine:
                (publish_ref,) = publish_refs
                # Staged in `keys`, which stage 2 overwrites after the copy.
                published = keys.at[pl.ds(0, publish)]
                radix.select(maxima, block_chunks, published, preserve_histogram=True)
                publish_copy = pltpu.async_copy(
                    published, publish_ref.at[row_id], publish_sem
                )

            parents = keys.at[pl.ds(0, blocks)] if fine else block_ids
            chosen_blocks = radix.select(maxima, block_chunks, parents)
            if fine:
                chosen_blocks = select_and_publish_fine(
                    row_id, tokens, parents, chosen_blocks
                )

            # Stage 2: the chosen blocks' keys, from the resident row or HBM.
            def owners(i):
                return expand_block_ids(block_ids, fetch_block, i)

            if publish_copy is not None:
                publish_copy.wait()
            key_chunks = pl.cdiv(chosen_blocks * fetch_block, lanes)
            if not resident:
                read_blocks(
                    score_ref,
                    row_id,
                    fetched,
                    chosen_blocks,
                    fetch_block,
                    fetch_sem,
                    block_ids,
                )

            def key_values(i):
                owner, ids = owners(i)
                valid = (owner >= 0) & (ids < tokens)
                if resident:
                    index = base + jnp.where(valid, ids, 0)
                    values = plsc.load_gather(score_buffers, [index])
                else:
                    values = fetched[pl.ds(i * lanes, lanes)]
                return jnp.where(valid, values, -jnp.inf)

            radix.prepare(keys, key_chunks, key_values)
            selection = radix.threshold(keys, key_chunks, k)

            @pl.when(row_id > first)
            def wait_previous_output():
                pltpu.make_async_copy(
                    output, out_ref.at[row_id - stride], output_sem
                ).wait()

            radix.emit(keys, key_chunks, k, selection, output, lambda i: owners(i)[1])
            pltpu.async_copy(output, out_ref.at[row_id], output_sem)
            if buffers == 1:
                pl.when(row_id + stride < active)(lambda: start_row(row_id + stride, 0))

        @pl.when(first < active)
        def drain():
            last_row = first + ((active - 1 - first) // stride) * stride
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
