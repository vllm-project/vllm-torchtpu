# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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

from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk.streaming_topk import (
    ORDERED_NEG_INF,
    _ordered_bits,
)
from vllm_torchtpu.kernels.deepseek_v41.index_selection.publication import (
    BLOCK_RADIX_BUCKETS,
    Radix,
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
    *,
    publish: int = 0,
    resident_only: bool = False,
    return_scores: bool = False,
) -> bool:
    """Lane-aligned shapes whose block maxima fit SparseCore VMEM.

    `given_maxima`: the caller supplies the maxima, which streams the rows;
    `maxima_block` keys each (default `block_size`), folded into blocks.
    """
    given = (maxima_block or block_size) if given_maxima else None
    plan = _selection_plan(
        rows,
        width,
        k,
        block_size,
        given,
        publish_maxima,
        forced=bool(publish),
        publish=publish,
        return_scores=return_scores,
    )
    return plan is not None and (not resident_only or plan[-2])


def _selection_plan(
    rows,
    width,
    k,
    block_size,
    maxima_block,
    publish_fine,
    forced=True,
    publish=0,
    return_scores=False,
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
        or publish % sc.num_lanes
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
        BLOCK_RADIX_BUCKETS
        + blocks
        + max(blocks, candidates, publish)
        + k
        + (k if return_scores else sc.num_lanes)
        + _length_words(rows)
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
    return_scores: bool = False,
    scheduling_group_id: int | None = None,
) -> jax.Array | tuple[jax.Array, ...]:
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
        scheduling_group_id: Optional XLA scheduling-group ID.
    """
    rows, width = scores.shape
    sc = plsc.get_sparse_core_info()
    lanes = sc.num_lanes
    given = maxima is not None
    maxima_block = maxima_block or block_size
    plan = _selection_plan(
        rows,
        width,
        k,
        block_size,
        maxima_block if given else None,
        publish if publish_maxima else 0,
        forced=bool(publish),
        publish=publish,
        return_scores=return_scores,
    )
    if plan is None or scores.dtype != jnp.float32 or lengths.shape != (rows,):
        raise ValueError("Unsupported block top-k shapes or dtypes")
    block_width, blocks, fetch_limit, fetch_block, resident, buffers = plan
    fold = block_size // maxima_block
    fine = fetch_block != block_size
    # A short row can stage its visible scores alongside the supplied maxima.
    # This replaces one scattered DMA per selected block with a single row read.
    cache_live_scores = fine or (given and fold == 1 and not publish)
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
    limit_words = _length_words(rows)
    token_lengths = jnp.pad(lengths, (0, limit_words - rows))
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
    # Short rows share a resident score and fine-maxima buffer. Long rows
    # reuse its prefix for coarse maxima and staged folds.
    alignment = pltpu.get_tpu_info().num_lanes
    fixed = (
        BLOCK_RADIX_BUCKETS
        + blocks
        + max(candidates, publish)
        + k
        + (k if return_scores else lanes)
        + limit_words
        + max(candidates, blocks * fold)
    )
    available = sc.vmem_capacity_bytes // 4 - fixed - alignment * lanes
    units = min(
        width // alignment, available // (alignment + alignment // maxima_block)
    )
    capacity = (
        max(0, units // maxima_block) * maxima_block * alignment
        if cache_live_scores
        else 0
    )
    fine_slots = pl.cdiv(capacity, maxima_block)
    # Use full-size ping-pong DMAs when the shared row arena already fits both.
    fold_chunk = staged // 2
    if fine and capacity + fine_slots >= block_width + 2 * staged:
        fold_chunk = staged
        score_words = 2 * staged
    compact = False
    if cache_live_scores:
        # Reserve the same spill allowance as the SparseCore radix window.
        arena_size = max(block_width + score_words, capacity + fine_slots)
        storage = dict(arena=pltpu.VMEM((arena_size,), jnp.float32))
        # After block selection the arena can hold streamed scores, freeing
        # fetched for compacted IDs. A forced block would invalidate the bound.
        compact = (
            return_scores
            and not publish
            and not fine
            and block_size > 1
            and arena_size >= candidates
        )
    else:
        storage = dict(
            score_buffers=pltpu.VMEM((score_words,), jnp.float32),
            maxima=pltpu.VMEM((block_width,), jnp.float32),
        )
    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core",
        subcore_axis_name="subcore",
        num_cores=min(sc.num_cores, pl.cdiv(rows, sc.num_subcores)),
    )
    out_types = (jax.ShapeDtypeStruct((rows, k), jnp.int32),)
    if publish:
        out_types += (jax.ShapeDtypeStruct((rows, publish), jnp.int32),)
    if return_scores:
        out_types += (jax.ShapeDtypeStruct((rows, k), jnp.int32),)

    @pl.kernel(
        out_type=out_types,
        mesh=mesh,
        scratch_types=dict(
            **storage,
            histogram=pltpu.VMEM((BLOCK_RADIX_BUCKETS,), jnp.int32),
            block_ids=pltpu.VMEM((blocks,), jnp.int32),
            # Ordered key bits; first holds the published block IDs.
            keys=pltpu.VMEM((max(candidates, publish),), jnp.int32),
            output=pltpu.VMEM((k,), jnp.int32),
            output_scores=pltpu.VMEM((k if return_scores else lanes,), jnp.int32),
            limits=pltpu.VMEM((limit_words,), jnp.int32),
            # Streamed rows: the chosen blocks' keys, fetched from HBM.
            fetched=pltpu.VMEM(
                (lanes if resident else max(candidates, blocks * fold),),
                jnp.float32,
            ),
            score_sems=pltpu.SemaphoreType.DMA((2,)),
            maxima_sem=pltpu.SemaphoreType.DMA,
            output_sem=pltpu.SemaphoreType.DMA,
            output_score_sem=pltpu.SemaphoreType.DMA,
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
        histogram,
        block_ids,
        keys,
        output,
        output_scores,
        limits,
        fetched,
        score_sems,
        maxima_sem,
        output_sem,
        output_score_sem,
        length_sem,
        publish_sem,
        fetch_sem,
        arena=None,
        score_buffers=None,
        maxima=None,
    ):
        maxima_ref, out_refs = (refs[0], refs[1:]) if given else (None, refs)
        out_ref = out_refs[0]
        idx = 1
        publish_ref = out_refs[idx] if publish else None
        if publish:
            idx += 1
        score_out_ref = out_refs[idx] if return_scores else None
        if cache_live_scores:
            assert arena is not None
            maxima = arena.at[pl.ds(0, block_width)]
            score_buffers = arena.at[pl.ds(block_width, score_words)]
        assert maxima is not None and score_buffers is not None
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

        def stream_maxima(src, row_id, elements, size, factor):
            """Overlap the next DMA with the reduction of the current chunk."""
            reads = pl.cdiv(elements, size)

            def read(c, slot):
                return pltpu.make_async_copy(
                    src.at[row_id, pl.ds(c * size, size)],
                    score_buffers.at[pl.ds(slot * size, size)],
                    score_sems.at[slot],
                )

            pl.when(reads > 0)(lambda: read(0, 0).start())

            @pl.loop(0, reads)
            def reduce_chunk(c):
                slot = c % 2
                read(c, slot).wait()
                pl.when(c + 1 < reads)(lambda: read(c + 1, 1 - slot).start())
                span = lanes * factor

                @plsc.parallel_loop(0, size // span, unroll=8)
                def reduce(i):
                    window = score_buffers.at[pl.ds(slot * size + i * span, span)]
                    maxima[pl.ds(c * (size // factor) + i * lanes, lanes)] = block_max(
                        window, factor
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
                size = (
                    pl.cdiv(jnp.minimum(live - start, block_width), alignment)
                    * alignment
                )
                pltpu.async_copy(
                    maxima_ref.at[row_id, pl.ds(start, size)],
                    maxima.at[pl.ds(0, size)],
                    maxima_sem,
                ).wait()

                @plsc.parallel_loop(0, child_chunks, unroll=4)
                def gather(i):
                    ids = child_ids(i)
                    offset = ids - start
                    values = plsc.load_gather(maxima, [jnp.clip(offset, 0, size - 1)])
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
            assert publish_ref is not None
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

        def publish_ids(values, chunks, row_id):
            assert publish_ref is not None
            published = keys.at[pl.ds(0, publish)]
            radix.select(values, chunks, published, preserve_histogram=True)
            return pltpu.async_copy(published, publish_ref.at[row_id], publish_sem)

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
            tokens = scalar(limits, row_id)

            base = slot * width

            def shortlist_blocks():
                # Stage 1: the top `blocks` blocks by maximum, in block order.
                live_blocks = pl.cdiv(tokens, block_size)
                block_chunks = pl.cdiv(live_blocks, lanes)
                if given and fold == 1:
                    reads = pl.cdiv(live_blocks, maxima_chunk)
                    read_blocks(
                        maxima_ref, row_id, maxima, reads, maxima_chunk, maxima_sem
                    )
                elif given:
                    stream_maxima(
                        maxima_ref,
                        row_id,
                        pl.cdiv(tokens, maxima_block),
                        fold_chunk,
                        fold,
                    )
                elif not resident:
                    stream_maxima(score_ref, row_id, tokens, chunk, block_size)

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
                        values = jnp.where(
                            positions == live_blocks - 1, jnp.inf, values
                        )
                    return jnp.where(positions < live_blocks, values, -jnp.inf)

                radix.prepare(maxima, block_chunks, block_values, unroll=8)
                publish_copy = None
                if publish and not fine:
                    publish_copy = publish_ids(maxima, block_chunks, row_id)

                parents = keys.at[pl.ds(0, blocks)] if fine else block_ids
                if compact:
                    cutoff = radix.threshold(maxima, block_chunks, blocks)
                    radix.emit(maxima, block_chunks, blocks, cutoff, block_ids)
                    total, _, threshold, _, _ = cutoff
                    return jnp.minimum(total, blocks), threshold
                chosen_blocks = radix.select(maxima, block_chunks, parents)
                if fine:
                    chosen_blocks = select_and_publish_fine(
                        row_id, tokens, parents, chosen_blocks
                    )

                if publish_copy is not None:
                    publish_copy.wait()
                return chosen_blocks

            def shortlist_resident():
                assert maxima_ref is not None and arena is not None
                live_blocks = pl.cdiv(tokens, maxima_block)
                chunks = pl.cdiv(live_blocks, lanes)
                scores_size = pl.cdiv(tokens, alignment) * alignment
                maxima_size = pl.cdiv(live_blocks, alignment) * alignment
                read = pltpu.make_async_copy(
                    score_ref.at[row_id, pl.ds(0, scores_size)],
                    arena.at[pl.ds(fine_slots, scores_size)],
                    score_sems.at[0],
                )

                @pl.when(tokens > 0)
                def preload():
                    read.start()
                    pltpu.async_copy(
                        maxima_ref.at[row_id, pl.ds(0, maxima_size)],
                        arena.at[pl.ds(0, maxima_size)],
                        maxima_sem,
                    ).wait()

                def block_values(i):
                    ids = radix.positions(i)
                    vals = arena[pl.ds(i * lanes, lanes)]
                    vals = jnp.where(ids < live_blocks, vals, -jnp.inf)
                    if publish:
                        vals = jnp.where(ids == live_blocks - 1, jnp.inf, vals)
                    return vals

                staged_max = arena.at[pl.ds(0, fine_slots)]
                radix.prepare(staged_max, chunks, block_values, unroll=8)
                publish_copy = (
                    publish_ids(staged_max, chunks, row_id) if publish else None
                )
                destination = block_ids.at[pl.ds(0, fetch_limit)]
                if compact:
                    cutoff = radix.threshold(staged_max, chunks, fetch_limit)
                    radix.emit(staged_max, chunks, fetch_limit, cutoff, destination)
                    total, _, threshold, _, _ = cutoff
                    chosen = (jnp.minimum(total, fetch_limit), threshold)
                else:
                    chosen = radix.select(staged_max, chunks, destination)
                if publish_copy is not None:
                    publish_copy.wait()
                pl.when(tokens > 0)(read.wait)
                return chosen

            fits = tokens <= capacity
            if compact:
                chosen_blocks, gate = jax.lax.cond(
                    fits,
                    shortlist_resident,
                    shortlist_blocks,
                )
            elif cache_live_scores:
                chosen_blocks = jax.lax.cond(fits, shortlist_resident, shortlist_blocks)
            else:
                chosen_blocks = shortlist_blocks()

            # Stage 2: the chosen blocks' keys, from the resident row or HBM.
            def owners(i):
                return expand_block_ids(block_ids, fetch_block, i)

            key_chunks = pl.cdiv(chosen_blocks * fetch_block, lanes)

            def fetch_selected():
                read_blocks(
                    score_ref,
                    row_id,
                    arena if compact else fetched,
                    chosen_blocks,
                    fetch_block,
                    fetch_sem,
                    block_ids,
                )

            if cache_live_scores:
                pl.when(~fits)(fetch_selected)
            elif not resident:
                fetch_selected()

            def key_values(i):
                owner, ids = owners(i)
                valid = (owner >= 0) & (ids < tokens)
                if resident:
                    index = base + jnp.where(valid, ids, 0)
                    values = plsc.load_gather(score_buffers, [index])
                else:
                    values = fetched[pl.ds(i * lanes, lanes)]
                return jnp.where(valid, values, -jnp.inf)

            def resident_values(i):
                assert arena is not None
                owner, ids = owners(i)
                valid = (owner >= 0) & (ids < tokens)
                vals = plsc.load_gather(arena, [fine_slots + jnp.where(valid, ids, 0)])
                return jnp.where(valid, vals, -jnp.inf)

            def candidate_ids(i):
                if compact:
                    return fetched[pl.ds(i * lanes, lanes)].view(jnp.int32)
                return owners(i)[1]

            if compact:
                # Each retained block has a key >= gate. With fewer than k
                # blocks, gate admits every finite key.
                # Preserve original order and every tie for the final radix.
                assert arena is not None
                radix.clear()

                @plsc.parallel_loop(0, key_chunks, carry=jnp.int32(0), unroll=4)
                def compact_keys(i, offset):
                    owner, ids = owners(i)
                    valid = (owner >= 0) & (ids < tokens)
                    index = jnp.where(
                        fits, fine_slots + jnp.where(valid, ids, 0), radix.positions(i)
                    )
                    bits = _ordered_bits(plsc.load_gather(arena, [index]))
                    match = valid & (bits >= gate)
                    window = pl.ds(offset, lanes)
                    plsc.store_compressed(
                        keys.at[window], bits.view(jnp.int32), mask=match
                    )
                    plsc.store_compressed(
                        fetched.at[window], ids.view(jnp.float32), mask=match
                    )
                    radix.add(jnp.where(match, bits, jnp.uint32(ORDERED_NEG_INF)))
                    return offset + plsc.all_reduce_population_count(match)[0]

                key_chunks = pl.cdiv(compact_keys, lanes)

                @pl.when(compact_keys % lanes != 0)
                def pad():
                    start = compact_keys // lanes * lanes
                    window = pl.ds(start, lanes)
                    keys[window] = jnp.where(
                        start + radix.lane_ids < compact_keys,
                        keys[window],
                        jnp.int32(ORDERED_NEG_INF),
                    )

            elif cache_live_scores:
                jax.lax.cond(
                    fits,
                    lambda: radix.prepare(keys, key_chunks, resident_values),
                    lambda: radix.prepare(keys, key_chunks, key_values),
                )
            else:
                radix.prepare(keys, key_chunks, key_values)
            # Candidate bits are in keys; the next row can reuse the score buffer.
            if buffers == 1:
                pl.when(row_id + stride < rows)(lambda: start_row(row_id + stride, 0))
            selection = radix.threshold(keys, key_chunks, k)

            @pl.when(row_id > first)
            def wait_previous_output():
                pltpu.make_async_copy(
                    output, out_ref.at[row_id - stride], output_sem
                ).wait()
                if score_out_ref is not None:
                    pltpu.make_async_copy(
                        output_scores,
                        score_out_ref.at[row_id - stride],
                        output_score_sem,
                    ).wait()

            radix.emit(
                keys,
                key_chunks,
                k,
                selection,
                output,
                candidate_ids,
                score_dst=output_scores if score_out_ref is not None else None,
            )
            pltpu.async_copy(output, out_ref.at[row_id], output_sem)
            if score_out_ref is not None:
                pltpu.async_copy(
                    output_scores, score_out_ref.at[row_id], output_score_sem
                )

        @pl.when(first < rows)
        def drain():
            last_row = first + ((rows - 1 - first) // stride) * stride
            pltpu.make_async_copy(output, out_ref.at[last_row], output_sem).wait()
            if score_out_ref is not None:
                pltpu.make_async_copy(
                    output_scores, score_out_ref.at[last_row], output_score_sem
                ).wait()

    result = kernel(*inputs)
    if scheduling_group_id is not None:
        result = jax.tree.map(
            lambda x: xla_metadata.set_xla_metadata(
                x, _scheduling_group_id=scheduling_group_id
            ),
            result,
        )
    return result if (publish or return_scores) else result[0]
