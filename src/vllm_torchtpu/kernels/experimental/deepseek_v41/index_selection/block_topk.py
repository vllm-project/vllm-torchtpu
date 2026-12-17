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

from .publication import (
    BLOCK_RADIX_BUCKETS,
    Radix,
)


def default_blocks(k: int, lanes: int) -> int:
    """Lane-aligned blocks giving k true keys; +1 covers forced or unmasked tail."""
    return pl.cdiv(k + 1, lanes) * lanes


def _length_words(rows: int) -> int:
    """One-dimensional lengths, padded to whole lane-aligned HBM rows."""
    lanes = pltpu.get_tpu_info().num_lanes
    return pl.cdiv(rows, lanes) * lanes


def _chunk_size(width: int) -> int:
    """Elements per DMA when streaming a score or maxima row."""
    return math.gcd(width, 8192)


def _fetch_batch_keys(
    candidates: int, fetch_block: int, alignment: int, lanes: int
) -> int:
    """Keys per ping-pong Stage-2 HBM gather batch."""
    unit = math.lcm(alignment, lanes * fetch_block)
    # 2048 keys (256 blocks at bm=8) keeps 256-512 DMAs in flight per subcore
    # while shrinking the ping-pong fetch buffer to 16 KiB.
    target = max(unit, 2048 // unit * unit)
    return min(pl.cdiv(candidates, unit) * unit, target)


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
        publish=publish,
    )
    return plan is not None and (not resident_only or plan[-2])


def _selection_plan(rows, width, k, block_size, maxima_block, publish_fine, publish=0):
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
    fetch_limit = default_blocks(k, sc.num_lanes)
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
                if fold > maxima_block:
                    return None
                blocks, fetch_block = max(publish_fine, fetch_limit), maxima_block
    if blocks * fetch_block >= width:
        return None
    candidates = fetch_limit * fetch_block
    fine = fetch_block != block_size
    batch_keys = _fetch_batch_keys(candidates, fetch_block, alignment, sc.num_lanes)
    # Fine selection stages all children of the winning parents, then reuses
    # that buffer for ping-pong batched fetches of the shortlisted children.
    fetched = max(2 * batch_keys, blocks * (block_size // fetch_block) if fine else 0)
    saved_hist = BLOCK_RADIX_BUCKETS if publish else 0
    keys_words = max(
        blocks,
        candidates,
        pl.cdiv(blocks, alignment) * alignment + publish
        if (fine and publish and publish < fetch_limit)
        else publish,
    )
    fixed_words = (
        BLOCK_RADIX_BUCKETS + saved_hist + blocks + keys_words + k + _length_words(rows)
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


def can_skip_short_rows(k: int, publish_block: int, publish: int) -> bool:
    """Whether short rows (length <= k) can bypass reads while still publishing."""
    return not publish or pl.cdiv(k, publish_block) <= publish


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
    skip_short_rows: bool = False,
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
        maxima: Optional FP32 [rows, cdiv(width, maxima_block) or more] maxima
            of each row's `maxima_block`-key blocks, as `scores` holds them;
            blocks past a row's length are never read. Given, the kernel
            reads them instead of reducing the scores, and fetches only the
            chosen blocks' keys.
        maxima_block: Keys per given maximum, a power-of-two divisor of
            `block_size` (default `block_size`); finer maxima are folded as
            they are read, for blocks whose maxima would not fit VMEM.
        publish_maxima: Publish IDs at the supplied maxima granularity.
        skip_short_rows: When True, rows with `lengths <= k` bypass score/maxima
            reads and radix selection inside the kernel, emitting ascending
            `0..length-1` (and `0..cdiv(length, fetch_block)-1`) directly.
            Only valid when every key `< length` has a finite score. Raises
            ValueError if publication cannot cover all blocks of a short row.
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
        publish=publish,
    )
    if plan is None or scores.dtype != jnp.float32 or lengths.shape != (rows,):
        raise ValueError("Unsupported block top-k shapes or dtypes")
    block_width, blocks, fetch_limit, fetch_block, resident, buffers = plan
    fold = block_size // maxima_block
    fine = fetch_block != block_size
    if skip_short_rows and not can_skip_short_rows(k, fetch_block, publish):
        raise ValueError(
            f"skip_short_rows requires publish == 0 or cdiv(k, fetch_block) <= publish "
            f"(got k={k}, fetch_block={fetch_block}, publish={publish})"
        )
    skip_short = skip_short_rows
    # A short row can stage its visible scores alongside the supplied maxima.
    # This replaces one scattered DMA per selected block with a single row read.
    cache_live_scores = fine or (given and fold == 1 and not publish)
    candidates = fetch_limit * fetch_block
    if given and (
        maxima.ndim != 2
        or maxima.dtype != jnp.float32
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
    # reuse its prefix for coarse maxima, staged folds, and ping-pong fetches.
    alignment = pltpu.get_tpu_info().num_lanes
    batch_keys = _fetch_batch_keys(candidates, fetch_block, alignment, lanes)
    batch_blocks = batch_keys // fetch_block
    fetched_words = (
        lanes if resident else max(2 * batch_keys, blocks * fold if fine else 0)
    )
    saved_hist_words = BLOCK_RADIX_BUCKETS if publish else lanes
    keys_words = max(
        candidates,
        pl.cdiv(blocks, alignment) * alignment + publish
        if (fine and publish and publish < fetch_limit)
        else publish,
    )
    fixed = (
        BLOCK_RADIX_BUCKETS + saved_hist_words + blocks + keys_words + k + limit_words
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
    if fine and capacity + fine_slots >= block_width + 2 * staged + fetched_words:
        fold_chunk = staged
        score_words = 2 * staged
    if cache_live_scores:
        # Reserve the same spill allowance as the SparseCore radix window.
        arena_size = max(
            block_width + score_words + fetched_words, capacity + fine_slots
        )
        storage = dict(arena=pltpu.VMEM((arena_size,), jnp.float32))
    else:
        storage = dict(
            score_buffers=pltpu.VMEM((score_words,), jnp.float32),
            maxima=pltpu.VMEM((block_width,), jnp.float32),
            fetched=pltpu.VMEM((fetched_words,), jnp.float32),
        )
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
            **storage,
            histogram=pltpu.VMEM((BLOCK_RADIX_BUCKETS,), jnp.int32),
            saved_hist=pltpu.VMEM((saved_hist_words,), jnp.int32),
            block_ids=pltpu.VMEM((blocks,), jnp.int32),
            # Ordered key bits; first holds the published block IDs.
            keys=pltpu.VMEM((keys_words,), jnp.int32),
            output=pltpu.VMEM((k,), jnp.int32),
            limits=pltpu.VMEM((limit_words,), jnp.int32),
            score_sems=pltpu.SemaphoreType.DMA((2,)),
            maxima_sem=pltpu.SemaphoreType.DMA,
            output_sem=pltpu.SemaphoreType.DMA,
            length_sem=pltpu.SemaphoreType.DMA,
            publish_sem=pltpu.SemaphoreType.DMA,
            fetch_sems=pltpu.SemaphoreType.DMA((2,)),
        ),
        compiler_params=pltpu.CompilerParams(needs_layout_passes=False),
        name="block_topk",
    )
    def kernel(
        score_ref,
        length_ref,
        *refs,
        histogram,
        saved_hist,
        block_ids,
        keys,
        output,
        limits,
        score_sems,
        maxima_sem,
        output_sem,
        length_sem,
        publish_sem,
        fetch_sems,
        arena=None,
        score_buffers=None,
        maxima=None,
        fetched=None,
    ):
        maxima_ref, (out_ref, *publish_refs) = (
            (refs[0], refs[1:]) if given else (None, refs)
        )
        if cache_live_scores:
            assert arena is not None
            maxima = arena.at[pl.ds(0, block_width)]
            score_buffers = arena.at[pl.ds(block_width, score_words)]
            fetched = arena.at[pl.ds(block_width + score_words, fetched_words)]
        assert maxima is not None and score_buffers is not None and fetched is not None
        radix = Radix(histogram, lanes)
        first = jax.lax.axis_index("core") * mesh.num_subcores
        first += jax.lax.axis_index("subcore")
        stride = mesh.num_cores * mesh.num_subcores

        span = lanes * block_size
        prefetch_maxima = given and fold == 1
        wait_step = alignment // math.gcd(alignment, fetch_block)
        wait_words_unit = wait_step * fetch_block

        def block_max(window, size):
            offsets = radix.lane_ids * size
            values = plsc.load_gather(window, [offsets])
            for j in range(1, size):
                values = jnp.maximum(values, plsc.load_gather(window, [offsets + j]))
            return values

        def scalar(ref, index):
            return plsc.load_gather(ref, [jnp.full(lanes, index, jnp.int32)])[0]

        def copy_fetch_block(row_id, dst, dst_slot, block, sem):
            return pltpu.make_async_copy(
                score_ref.at[row_id, pl.ds(block * fetch_block, fetch_block)],
                dst.at[pl.ds(dst_slot * fetch_block, fetch_block)],
                sem,
            )

        def issue_fetch_batch(row_id, dst, start, count, sem):
            full = (count // lanes) * lanes

            @pl.loop(0, full, step=lanes)
            def issue_vec(offset):
                ids_vec = block_ids[pl.ds(start + offset, lanes)]
                for j in range(lanes):
                    copy_fetch_block(row_id, dst, offset + j, ids_vec[j], sem).start()

            @pl.loop(full, count)
            def issue_tail(offset):
                blk = scalar(block_ids, start + offset)
                copy_fetch_block(row_id, dst, offset, blk, sem).start()

        def wait_fetch_batch(row_id, dst, count, sem):
            aligned_groups = count // wait_step
            aligned = aligned_groups * wait_step
            words = aligned_groups * wait_words_unit

            @pl.when(aligned > 0)
            def wait_bulk():
                pltpu.make_async_copy(
                    score_ref.at[row_id, pl.ds(0, words)],
                    dst.at[pl.ds(0, words)],
                    sem,
                ).wait()

            @pl.loop(aligned, count)
            def wait_tail(_):
                copy_fetch_block(row_id, dst, 0, 0, sem).wait()

        def expand_block_ids(parents, size, i):
            shift = size.bit_length() - 1
            parent_idx = i * (lanes >> shift) + (radix.lane_ids >> shift)
            parent = plsc.load_gather(parents, [parent_idx])
            return parent, (parent << shift) | (radix.lane_ids & (size - 1))

        def row_copy(row_id, slot):
            """The copy of a resident row's scores into its buffer slot."""
            return pltpu.make_async_copy(
                score_ref.at[row_id],
                score_buffers.at[pl.ds(slot * width, width)],
                score_sems.at[slot],
            )

        def start_row(row_id, slot):
            if resident:
                if skip_short:
                    pl.when(scalar(limits, row_id) > k)(
                        lambda: row_copy(row_id, slot).start()
                    )
                else:
                    row_copy(row_id, slot).start()

        def needs_stream_maxima(tok):
            need = tok > 0
            if skip_short:
                need = need & (tok > k)
            if cache_live_scores:
                need = need & (tok > capacity)
            return need

        def maxima_copy(row_id, tok):
            assert maxima_ref is not None
            live = pl.cdiv(tok, block_size)
            size = pl.cdiv(live, alignment) * alignment
            return pltpu.make_async_copy(
                maxima_ref.at[row_id, pl.ds(0, size)],
                maxima.at[pl.ds(0, size)],
                maxima_sem,
            )

        def start_next_maxima(next_row):
            if prefetch_maxima:

                @pl.when(next_row < rows)
                def maybe_start():
                    next_tok = scalar(limits, next_row)
                    pl.when(needs_stream_maxima(next_tok))(
                        lambda: maxima_copy(next_row, next_tok).start()
                    )

        def patch_last_block_chunk(ref, live_blocks, force_last):
            @pl.when(live_blocks > 0)
            def patch():
                last = pl.cdiv(live_blocks, lanes) - 1
                pos = radix.positions(last)
                window = pl.ds(last * lanes, lanes)
                vals = ref[window]
                if force_last:
                    vals = jnp.where(pos == live_blocks - 1, jnp.inf, vals)
                ref[window] = jnp.where(pos < live_blocks, vals, -jnp.inf)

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
                fetched,
                child_chunks,
                lambda i: fetched[pl.ds(i * lanes, lanes)],
                unroll=8,
            )
            (publish_ref,) = publish_refs
            if publish < fetch_limit:
                # Published count <= fetch_limit: save histogram, publish top
                # `publish` fine IDs from a disjoint aligned slice of `keys`,
                # and keep top `fetch_limit` fine IDs in `block_ids` for Stage 2.
                pub_off = pl.cdiv(blocks, alignment) * alignment
                published = keys.at[pl.ds(pub_off, publish)]
                radix.select(
                    fetched,
                    child_chunks,
                    published,
                    child_ids,
                    saved_histogram=saved_hist,
                )
                pub_copy = pltpu.async_copy(
                    published, publish_ref.at[row_id], publish_sem
                )
                count = radix.select(fetched, child_chunks, block_ids, child_ids)
                pub_copy.wait()
            else:
                count = radix.select(
                    fetched,
                    child_chunks,
                    block_ids,
                    child_ids,
                    saved_histogram=saved_hist if fetch_limit < publish else None,
                )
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
            published = keys.at[pl.ds(0, publish)]
            radix.select(values, chunks, published, saved_histogram=saved_hist)
            return pltpu.async_copy(published, publish_refs[0].at[row_id], publish_sem)

        length_copy = pltpu.async_copy(length_ref, limits, length_sem)
        if prefetch_maxima or (skip_short and resident):
            length_copy.wait()
            pl.when(first < rows)(lambda: start_row(first, 0))
            start_next_maxima(first)
        else:
            pl.when(first < rows)(lambda: start_row(first, 0))
            length_copy.wait()

        @pl.loop(first, rows, step=stride)
        def row(row_id):
            slot = ((row_id - first) // stride) % buffers
            tokens = scalar(limits, row_id)
            if resident:
                if skip_short:
                    pl.when(tokens > k)(lambda: row_copy(row_id, slot).wait())
                else:
                    row_copy(row_id, slot).wait()
            if buffers == 2:
                pl.when(row_id + stride < rows)(
                    lambda: start_row(row_id + stride, 1 - slot)
                )

            base = slot * width

            def emit_short_row():
                if buffers == 1:
                    pl.when(row_id + stride < rows)(
                        lambda: start_row(row_id + stride, 0)
                    )
                start_next_maxima(row_id + stride)
                publish_copy = None
                if publish:
                    live_blocks = pl.cdiv(tokens, fetch_block)
                    published = keys.at[pl.ds(0, publish)]

                    @plsc.parallel_loop(0, publish // lanes, unroll=8)
                    def fill_published(i):
                        ids = radix.positions(i)
                        published[pl.ds(i * lanes, lanes)] = jnp.where(
                            ids < live_blocks, ids, -1
                        )

                    publish_copy = pltpu.async_copy(
                        published, publish_refs[0].at[row_id], publish_sem
                    )

                @pl.when(row_id > first)
                def wait_previous_output():
                    pltpu.make_async_copy(
                        output, out_ref.at[row_id - stride], output_sem
                    ).wait()

                @plsc.parallel_loop(0, k // lanes, unroll=8)
                def fill_output(i):
                    ids = radix.positions(i)
                    output[pl.ds(i * lanes, lanes)] = jnp.where(ids < tokens, ids, -1)

                pltpu.async_copy(output, out_ref.at[row_id], output_sem)
                if publish_copy is not None:
                    publish_copy.wait()

            def select_long_row():
                def shortlist_blocks():
                    # Stage 1: the top `blocks` blocks by maximum, in block order.
                    live_blocks = pl.cdiv(tokens, block_size)
                    block_chunks = pl.cdiv(live_blocks, lanes)
                    if prefetch_maxima:
                        pl.when(tokens > 0)(lambda: maxima_copy(row_id, tokens).wait())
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

                    if resident:

                        def block_values(i):
                            positions = radix.positions(i)
                            values = block_max(
                                score_buffers.at[pl.ds(base + i * span, span)],
                                block_size,
                            )
                            if publish:
                                values = jnp.where(
                                    positions == live_blocks - 1, jnp.inf, values
                                )
                            return jnp.where(positions < live_blocks, values, -jnp.inf)

                        radix.prepare(maxima, block_chunks, block_values, unroll=8)
                    else:
                        patch_last_block_chunk(maxima, live_blocks, bool(publish))
                        radix.prepare(
                            maxima,
                            block_chunks,
                            lambda i: maxima[pl.ds(i * lanes, lanes)],
                            unroll=8,
                        )
                    publish_copy = None
                    if publish and not fine:
                        publish_copy = publish_ids(maxima, block_chunks, row_id)

                    parents = keys.at[pl.ds(0, blocks)] if fine else block_ids
                    chosen_blocks = radix.select(maxima, block_chunks, parents)
                    if fine:
                        chosen_blocks = select_and_publish_fine(
                            row_id, tokens, parents, chosen_blocks
                        )

                    # `maxima` is dead once Stage 1 finishes; overlap the next
                    # row's maxima load with Stage 2 of this row.
                    start_next_maxima(row_id + stride)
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

                    staged_max = arena.at[pl.ds(0, fine_slots)]
                    patch_last_block_chunk(staged_max, live_blocks, bool(publish))
                    radix.prepare(
                        staged_max,
                        chunks,
                        lambda i: staged_max[pl.ds(i * lanes, lanes)],
                        unroll=8,
                    )
                    publish_copy = (
                        publish_ids(staged_max, chunks, row_id) if publish else None
                    )
                    chosen = radix.select(
                        staged_max, chunks, block_ids.at[pl.ds(0, fetch_limit)]
                    )
                    if publish_copy is not None:
                        publish_copy.wait()
                    pl.when(tokens > 0)(read.wait)
                    return chosen

                fits = tokens <= capacity
                chosen_blocks = (
                    jax.lax.cond(fits, shortlist_resident, shortlist_blocks)
                    if cache_live_scores
                    else shortlist_blocks()
                )

                # Stage 2: the chosen blocks' keys, from the resident row or HBM.
                def owners(i):
                    return expand_block_ids(block_ids, fetch_block, i)

                key_chunks = pl.cdiv(chosen_blocks * fetch_block, lanes)

                def fetch_and_prepare():
                    radix.clear()
                    batches = pl.cdiv(chosen_blocks, batch_blocks)
                    shift = fetch_block.bit_length() - 1
                    lane_off = radix.lane_ids & (fetch_block - 1)
                    lane_blk = radix.lane_ids >> shift
                    batch_chunk_stride = batch_keys // lanes

                    def buf_for(buf_slot):
                        return fetched.at[pl.ds(buf_slot * batch_keys, batch_keys)]

                    def batch_count(b):
                        return jnp.minimum(
                            batch_blocks, chosen_blocks - b * batch_blocks
                        )

                    @pl.when(batches > 0)
                    def run():
                        issue_fetch_batch(
                            row_id, buf_for(0), 0, batch_count(0), fetch_sems.at[0]
                        )

                        @pl.loop(0, batches)
                        def step(b):
                            buf_slot = b % 2
                            start = b * batch_blocks
                            count = batch_count(b)
                            next_b = b + 1

                            @pl.when(next_b < batches)
                            def prefetch_next():
                                issue_fetch_batch(
                                    row_id,
                                    buf_for(1 - buf_slot),
                                    next_b * batch_blocks,
                                    batch_count(next_b),
                                    fetch_sems.at[1 - buf_slot],
                                )

                            buf = buf_for(buf_slot)
                            wait_fetch_batch(
                                row_id, buf, count, fetch_sems.at[buf_slot]
                            )
                            n_keys = count * fetch_block
                            n_chunks = pl.cdiv(n_keys, lanes)

                            # Only the final batch's last chunk can contain
                            # trailing padding or keys >= tokens from the
                            # partial newest block.
                            @pl.when(next_b == batches)
                            def mask_tail():
                                last_chunk = n_chunks - 1
                                local_pos = last_chunk * lanes + radix.lane_ids
                                in_batch = local_pos < n_keys
                                blk_slot = (
                                    start + last_chunk * (lanes >> shift) + lane_blk
                                )
                                owner = plsc.load_gather(
                                    block_ids, [jnp.where(in_batch, blk_slot, 0)]
                                )
                                ids = (owner << shift) | lane_off
                                valid = in_batch & (owner >= 0) & (ids < tokens)
                                window = pl.ds(last_chunk * lanes, lanes)
                                buf[window] = jnp.where(valid, buf[window], -jnp.inf)

                            radix.stage_chunks(
                                keys,
                                b * batch_chunk_stride,
                                n_chunks,
                                lambda i: buf[pl.ds(i * lanes, lanes)],
                                unroll=8,
                            )

                def key_values(i):
                    owner, ids = owners(i)
                    valid = (owner >= 0) & (ids < tokens)
                    index = base + jnp.where(valid, ids, 0)
                    values = plsc.load_gather(score_buffers, [index])
                    return jnp.where(valid, values, -jnp.inf)

                def resident_values(i):
                    assert arena is not None
                    owner, ids = owners(i)
                    valid = (owner >= 0) & (ids < tokens)
                    vals = plsc.load_gather(
                        arena, [fine_slots + jnp.where(valid, ids, 0)]
                    )
                    return jnp.where(valid, vals, -jnp.inf)

                def prepare_resident():
                    radix.prepare(keys, key_chunks, resident_values, unroll=4)
                    start_next_maxima(row_id + stride)

                if cache_live_scores:
                    jax.lax.cond(fits, prepare_resident, fetch_and_prepare)
                elif resident:
                    radix.prepare(keys, key_chunks, key_values, unroll=4)
                else:
                    fetch_and_prepare()
                # Candidate bits are in keys; the next row can reuse the score buffer.
                if buffers == 1:
                    pl.when(row_id + stride < rows)(
                        lambda: start_row(row_id + stride, 0)
                    )
                selection = radix.threshold(keys, key_chunks, k)

                @pl.when(row_id > first)
                def wait_previous_output():
                    pltpu.make_async_copy(
                        output, out_ref.at[row_id - stride], output_sem
                    ).wait()

                radix.emit(
                    keys, key_chunks, k, selection, output, lambda i: owners(i)[1]
                )
                pltpu.async_copy(output, out_ref.at[row_id], output_sem)

            if skip_short:
                jax.lax.cond(tokens <= k, emit_short_row, select_long_row)
            else:
                select_long_row()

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
