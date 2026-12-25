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
"""Word-major SparseCore gather-reduce of a bfloat16 top-8 combine.

An output word row (a row of the output's 32-bit view) packs two tokens, so
its source slots are one 16-slot vector. Each subcore owns a run of output
tile groups (8 word rows) and a column range. A first call
(call_plan_pipeline), which needs only the routing, compacts the run's valid
rows into an HBM row list, padded so that the rows of one output word row
never straddle a 16-row sub-chunk. The combine call (call_planned_pipeline)
then, one column chunk at a time, gathers the rows a sub-chunk at a time and
reduces each word row with a loop specialized to its row counts. Finished
tile groups leave as one contiguous copy, empty ones as a copy of a zero tile.

A column-packed source (``WordMajorConfig.column_packed``) holds a row's
bfloat16 columns in pairs per 32-bit word, so a gathered row brings only its
own values: each word gives two terms, one per half of the column chunk.

VMEM-to-HBM copies are push streams: they ignore a destination semaphore, so
each tracks its source read on a source semaphore (``wait_read``: the source
may be reused) and ``wait_write`` waits on the stream's own completion count
until the bytes have landed in HBM.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce_v2 import (
    config,
)
from vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce_v2 import (
    word_major_config as wm_config,
)
from vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce_v2 import (
    word_major_refs as wm_refs,
)

_TG = wm_config.TILE_GROUP_WORDS
_SLOTS = wm_config.NUM_STAGE_SLOTS


class _State:
    """Slots of ScratchRef.state_smem."""

    OPEN_GROUP = 0  # tile group being filled in the stage, -1 for none
    NEXT_WORD = 1  # its word rows below this are written
    DONE_GROUP = 2  # last tile group copied out in this column chunk
    SLOT = 3  # stage slot of the open tile group
    ZERO_COPIES = 4  # zero-tile copies started
    STAGED = 5  # compaction: entries staged in VMEM
    WRITTEN = 6  # compaction: entries written to the HBM row list
    REGION = 7  # this subcore's offset in the row list arrays
    COL = 8  # first output column of the current column chunk
    TILE_COPIES = 9  # output tile copies started (stage and zero)
    RESIDENT = 10  # the whole row list is in the VMEM window for every chunk
    PENDING = 11  # [11 + slot]: that slot's copy has not been waited on


# Word-row shapes with a specialized loop, most frequent first: (rows of the
# even token, rows of the odd token).
_SHAPES = ((1, 0), (0, 1), (1, 1), (2, 0), (0, 2), (2, 1), (1, 2), (2, 2))
_UNROLL = 8
# A column-packed source doubles each loop body (two column halves). Unrolled
# by _UNROLL only on the most frequent shapes, the rest by half, its program
# keeps the base kernel's size: fully unrolled it ran 9% slower on hot routing,
# where many shapes interleave.
_PACKED_FULL_UNROLL_SHAPES = ((1, 0), (0, 1), (1, 1))


def _gather_unroll(cfg: wm_config.WordMajorConfig, shape=None) -> int:
    """Unroll of a loop over the gathered columns of a word row of `shape`
    (None: of no specialized shape)."""
    if not cfg.column_packed or shape in _PACKED_FULL_UNROLL_SHAPES:
        return _UNROLL
    return _UNROLL // 2


def _run_bounds(
    core_id: jax.Array,
    row_partition_id: jax.Array,
    refs: wm_refs.KernelRefs,
    cfg: wm_config.WordMajorConfig,
) -> tuple[jax.Array, jax.Array]:
    """This subcore's run of tile groups [first, end); sets its row list region."""
    num_simd_lanes = cfg.sc_info.num_lanes
    first_group = _select_partition(
        refs.scratch.partitions_vmem[pl.ds(0, num_simd_lanes)], row_partition_id, cfg
    )
    end_group = _select_partition(
        refs.scratch.partitions_vmem[pl.ds(num_simd_lanes, num_simd_lanes)],
        row_partition_id,
        cfg,
    )
    refs.scratch.state_smem[_State.REGION] = core_id * cfg.row_list_region_size
    return first_group, end_group


def call_plan_pipeline(
    core_id: jax.Array,
    row_partition_id: jax.Array,
    refs: wm_refs.KernelRefs,
    counts_hbm_ref: jax.Ref,
    cfg: wm_config.WordMajorConfig,
):
    """Compacts this subcore's rows to its HBM row list and writes their count
    to the first lane of its vector of counts_hbm_ref (call_planned_pipeline
    reads both)."""
    num_simd_lanes = cfg.sc_info.num_lanes
    first_group, end_group = _run_bounds(core_id, row_partition_id, refs, cfg)
    num_entries = _compact_rows(first_group, end_group, refs, cfg)
    # The count takes the partition table's first lanes, read above.
    count = refs.scratch.partitions_vmem.at[pl.ds(0, num_simd_lanes)]
    count[...] = jnp.full((num_simd_lanes,), num_entries, jnp.int32)
    copy = pltpu.make_async_copy(
        count,
        counts_hbm_ref.at[pl.ds(core_id * num_simd_lanes, num_simd_lanes)],
        refs.scratch.sem.at[0],
    )
    copy.start()
    copy.wait()


def call_planned_pipeline(
    core_id: jax.Array,
    row_partition_id: jax.Array,
    refs: wm_refs.KernelRefs,
    counts_hbm_ref: jax.Ref,
    col_start: jax.Array,
    cfg: wm_config.WordMajorConfig,
):
    """Gathers and reduces the rows call_plan_pipeline compacted."""
    num_simd_lanes = cfg.sc_info.num_lanes
    scratch = refs.scratch
    first_group, end_group = _run_bounds(core_id, row_partition_id, refs, cfg)
    # The count takes the partition table's first lanes, read just above.
    count = scratch.partitions_vmem.at[pl.ds(0, num_simd_lanes)]
    copy = pltpu.make_async_copy(
        counts_hbm_ref.at[pl.ds(core_id * num_simd_lanes, num_simd_lanes)],
        count,
        scratch.sem.at[0],
    )
    copy.start()
    copy.wait()
    num_entries = count[...][0]
    resident = num_entries <= cfg.window_size
    scratch.state_smem[_State.RESIDENT] = resident.astype(jnp.int32)

    # A row list within one window is loaded once, for every column chunk.
    @pl.when(resident)
    def _():
        start = scratch.state_smem[_State.REGION]
        copies = [
            pltpu.make_async_copy(
                hbm.at[pl.ds(start, cfg.window_size)],
                vmem.at[pl.ds(0, cfg.window_size)],
                scratch.sem.at[0],
            )
            for vmem, hbm in (
                (scratch.slots_vmem, refs.data.row_slots),
                (scratch.sources_vmem, refs.data.row_sources),
                (scratch.weights_vmem, refs.data.row_weights),
            )
        ]
        for c in copies:
            c.start()
        for c in copies:
            c.wait()

    _reduce_columns(first_group, end_group, num_entries, refs, col_start, cfg)


def _reduce_columns(
    first_group: jax.Array,
    end_group: jax.Array,
    num_entries: jax.Array,
    refs: wm_refs.KernelRefs,
    col_start: jax.Array,
    cfg: wm_config.WordMajorConfig,
):
    """Gathers and reduces the row list, one column chunk at a time, and
    copies every tile group of the run out."""
    num_simd_lanes = cfg.sc_info.num_lanes
    state = refs.scratch.state_smem
    state[_State.SLOT] = _SLOTS - 1
    for slot in range(_SLOTS):
        state[_State.PENDING + slot] = 0
    state[_State.ZERO_COPIES] = 0
    state[_State.TILE_COPIES] = 0

    zero = jnp.zeros((num_simd_lanes,), jnp.uint32)
    for r in range(_TG):

        @plsc.parallel_loop(0, cfg.col_chunk_size, step=num_simd_lanes, unroll=_UNROLL)
        def _(c, r=r):
            refs.scratch.zero_tile_vmem[r, pl.ds(c, num_simd_lanes)] = zero

    @pl.loop(0, cfg.num_col_chunks)
    def _(c):
        state[_State.COL] = col_start + c * cfg.col_chunk_size
        state[_State.OPEN_GROUP] = -1
        state[_State.NEXT_WORD] = 0
        state[_State.DONE_GROUP] = first_group - 1

        @pl.loop(0, pl.cdiv(num_entries, cfg.window_size))
        def _(w):
            _run_window(w, num_entries, refs, cfg)

        _close_group(refs, cfg)
        _zero_groups(state[_State.DONE_GROUP] + 1, end_group, refs, cfg)

    for slot in range(_SLOTS):
        _wait_slot(slot, refs, cfg)
    out_32b = refs.data.out.bitcast(jnp.uint32)

    @pl.loop(0, state[_State.ZERO_COPIES])
    def _(i):
        _tile_copy(
            refs.scratch.zero_tile_vmem, out_32b, 0, 0, refs.scratch.sem.at[1], cfg
        ).wait_read()

    # Every output copy has landed.
    @pl.loop(0, state[_State.TILE_COPIES])
    def _(i):
        _tile_copy(
            refs.scratch.zero_tile_vmem, out_32b, 0, 0, refs.scratch.sem.at[1], cfg
        ).wait_write()


def _select_partition(
    values: jax.Array, row_partition_id: jax.Array, cfg: wm_config.WordMajorConfig
) -> jax.Array:
    """This row partition's lane of a per-partition vector."""
    value = jnp.array(0, jnp.int32)
    for i in range(cfg.num_row_partitions):
        value = jnp.where(row_partition_id == i, values[i], value)
    return value


def _compact_rows(
    first_group: jax.Array,
    end_group: jax.Array,
    refs: wm_refs.KernelRefs,
    cfg: wm_config.WordMajorConfig,
) -> jax.Array:
    """Writes the run's valid rows, in order, to this subcore's row list.

    Each 16-slot vector's rows go to one sub-chunk (a vector holds whole
    word rows), padded before it with entries of slot -1, distinct source rows
    and weight 0, staged in the VMEM window and copied to the HBM row list.
    Returns the row list's length, a sub-chunk multiple.
    """
    num_simd_lanes = cfg.sc_info.num_lanes
    in_chunk = cfg.compact_in_chunk
    out_chunk = cfg.compact_out_chunk
    group_slots = _TG * cfg.out_word_group_size
    first_slot = first_group * group_slots
    end_slot = end_group * group_slots
    scratch = refs.scratch
    state = scratch.state_smem
    lanes = jax.lax.broadcasted_iota(jnp.int32, (num_simd_lanes,), 0)
    arrays = (
        (scratch.slots_vmem, refs.data.row_slots),
        (scratch.sources_vmem, refs.data.row_sources),
        (scratch.weights_vmem, refs.data.row_weights),
    )

    def pad_at(n):
        at = pl.ds(n, num_simd_lanes)
        scratch.slots_vmem[at] = jnp.full((num_simd_lanes,), -1, jnp.int32)
        # Distinct source rows: a gather that reads one row many times is slow.
        scratch.sources_vmem[at] = (2 * (n + lanes)) % cfg.source_rows
        scratch.weights_vmem[at] = jnp.zeros((num_simd_lanes,), jnp.float32)

    def flush(count):
        """Copies the staging's first count output chunks to the HBM row list."""

        @pl.loop(0, count)
        def _(j):
            copies = [
                pltpu.make_async_copy(
                    vmem.at[pl.ds(j * out_chunk, out_chunk)],
                    hbm.at[
                        pl.ds(
                            state[_State.REGION]
                            + state[_State.WRITTEN]
                            + j * out_chunk,
                            out_chunk,
                        )
                    ],
                    src_sem=scratch.sem.at[0],
                )
                for vmem, hbm in arrays
            ]
            for copy in copies:
                copy.start()
            # Read and landed: the windows read these entries back.
            for copy in copies:
                copy.wait()

    def input_copies(k, slot):
        chunk = pl.ds(first_slot + k * in_chunk, in_chunk)
        sem = scratch.sem.at[2 + _SLOTS + slot]
        return (
            pltpu.make_async_copy(
                refs.index.indices.at[chunk], scratch.in_indices_vmem.at[slot], sem
            ),
            pltpu.make_async_copy(
                refs.data.topk_weights.at[chunk], scratch.in_weights_vmem.at[slot], sem
            ),
        )

    num_chunks = pl.cdiv(end_slot - first_slot, in_chunk)
    # Staged entries go to the HBM row list once a round could overflow the
    # staging, and the rest at the end.
    flush_above = cfg.window_size - 2 * (in_chunk + num_simd_lanes)
    state[_State.STAGED] = 0
    state[_State.WRITTEN] = 0

    def compact_chunk(k, slot):
        chunk_start = first_slot + k * in_chunk
        in_indices = scratch.in_indices_vmem.at[slot]
        in_weights = scratch.in_weights_vmem.at[slot]

        def valid_rows(v):
            ids = chunk_start + v * num_simd_lanes + lanes
            sources = in_indices[pl.ds(v * num_simd_lanes, num_simd_lanes)]
            return ids, sources, (ids < end_slot) & (sources >= 0)

        # Where each vector's rows go: behind the rows before it, or at the
        # next sub-chunk when they would straddle one. The counts come
        # vectorized, the offsets in straight-line scalar code.
        n_start = state[_State.STAGED]
        offsets = scratch.offsets_smem

        @pl.loop(0, in_chunk // num_simd_lanes // num_simd_lanes)
        def _(g):
            counts = jnp.zeros((num_simd_lanes,), jnp.int32)
            for j in range(num_simd_lanes):
                _, _, valid = valid_rows(g * num_simd_lanes + j)
                counts = jnp.where(
                    lanes == j, plsc.all_reduce_population_count(valid), counts
                )
            n = state[_State.STAGED]
            for j in range(num_simd_lanes):
                count = counts[j]
                n = jnp.where(
                    n % num_simd_lanes + count > num_simd_lanes,
                    config.align_to(n, num_simd_lanes),
                    n,
                )
                offsets[g * num_simd_lanes + j] = n
                n = n + count
            state[_State.STAGED] = n

        n = state[_State.STAGED]

        @pl.loop(0, pl.cdiv(n - n_start, num_simd_lanes))
        def _(i):
            pad_at(n_start + i * num_simd_lanes)

        @plsc.parallel_loop(0, in_chunk // num_simd_lanes)
        def _(v):
            ids, sources, valid = valid_rows(v)
            to = pl.ds(offsets[v], num_simd_lanes)
            plsc.store_compressed(scratch.slots_vmem.at[to], ids, mask=valid)
            plsc.store_compressed(scratch.sources_vmem.at[to], sources, mask=valid)
            plsc.store_compressed(
                scratch.weights_vmem.at[to],
                in_weights[pl.ds(v * num_simd_lanes, num_simd_lanes)],
                mask=valid,
            )

        full = jnp.where(n > flush_above, n // out_chunk, 0)
        flush(full)
        state[_State.WRITTEN] = state[_State.WRITTEN] + full * out_chunk
        left = n - full * out_chunk

        # The staged rows past the copied chunks, and the padding after them,
        # move to the front.
        @pl.when(full > 0)
        def _():
            @pl.loop(0, pl.cdiv(left, num_simd_lanes) + 1)
            def _(v):
                src = pl.ds(full * out_chunk + v * num_simd_lanes, num_simd_lanes)
                dst = pl.ds(v * num_simd_lanes, num_simd_lanes)
                for vmem, _ in arrays:
                    vmem[dst] = vmem[src]

        state[_State.STAGED] = left

    @pl.when(num_chunks > 0)
    def _():
        for copy in input_copies(0, 0):
            copy.start()

    # Input chunks are double-buffered; the loop runs them in pairs so each
    # buffer slot is static.
    @pl.loop(0, pl.cdiv(num_chunks, 2))
    def _(pair):
        for slot in range(2):
            k = 2 * pair + slot

            @pl.when(k < num_chunks)
            def _(k=k, slot=slot):
                @pl.when(k + 1 < num_chunks)
                def _():
                    for copy in input_copies(k + 1, 1 - slot):
                        copy.start()

                for copy in input_copies(k, slot):
                    copy.wait()
                compact_chunk(k, slot)

    n = state[_State.STAGED]
    pad_at(n)
    n = config.align_to(n, num_simd_lanes)
    flush(pl.cdiv(n, out_chunk))

    return state[_State.WRITTEN] + n


def _tile_copy(src, out_32b, group, col, src_sem, cfg: wm_config.WordMajorConfig):
    """A copy of one (8, col_chunk) tile to a tile group of the output.

    The output copies are push streams: their completion is tracked by the
    source read (src_sem), which frees the source for reuse.
    """
    return pltpu.make_async_copy(
        src,
        out_32b.at[
            pl.ds(pl.multiple_of(group * _TG, _TG), _TG),
            pl.ds(pl.multiple_of(col, cfg.tpu_info.num_lanes), cfg.col_chunk_size),
        ],
        src_sem=src_sem,
    )


def _wait_slot(slot: int, refs: wm_refs.KernelRefs, cfg: wm_config.WordMajorConfig):
    """Waits until the stage slot's last copy has read it."""
    state = refs.scratch.state_smem

    @pl.when(state[_State.PENDING + slot] != 0)
    def _():
        _tile_copy(
            refs.scratch.stage_vmem.at[slot],
            refs.data.out.bitcast(jnp.uint32),
            0,
            0,
            refs.scratch.sem.at[2 + slot],
            cfg,
        ).wait_read()
        state[_State.PENDING + slot] = 0


def _zero_rows(r0, r1, refs: wm_refs.KernelRefs, cfg: wm_config.WordMajorConfig):
    """Zeroes word rows [r0, r1) of the open tile group's stage."""
    num_simd_lanes = cfg.sc_info.num_lanes
    stage = refs.scratch.stage_vmem.at[refs.scratch.state_smem[_State.SLOT]]
    zero = jnp.zeros((num_simd_lanes,), jnp.uint32)

    @pl.loop(r0, r1)
    def _(r):
        @plsc.parallel_loop(0, cfg.col_chunk_size, step=num_simd_lanes, unroll=_UNROLL)
        def _(c):
            stage[r, pl.ds(c, num_simd_lanes)] = zero


def _close_group(refs: wm_refs.KernelRefs, cfg: wm_config.WordMajorConfig):
    """Copies the open tile group out, its unwritten word rows zeroed."""
    state = refs.scratch.state_smem
    group = state[_State.OPEN_GROUP]

    @pl.when(group >= 0)
    def _():
        _zero_rows(state[_State.NEXT_WORD], _TG, refs, cfg)
        out_32b = refs.data.out.bitcast(jnp.uint32)
        for slot in range(_SLOTS):

            @pl.when(state[_State.SLOT] == slot)
            def _(slot=slot):
                _tile_copy(
                    refs.scratch.stage_vmem.at[slot],
                    out_32b,
                    group,
                    state[_State.COL],
                    refs.scratch.sem.at[2 + slot],
                    cfg,
                ).start()
                state[_State.PENDING + slot] = 1

        state[_State.TILE_COPIES] = state[_State.TILE_COPIES] + 1

        state[_State.DONE_GROUP] = group
        state[_State.OPEN_GROUP] = -1


def _zero_groups(first, end, refs: wm_refs.KernelRefs, cfg: wm_config.WordMajorConfig):
    """Copies the zero tile to tile groups [first, end)."""
    state = refs.scratch.state_smem
    out_32b = refs.data.out.bitcast(jnp.uint32)

    @pl.loop(first, end)
    def _(g):
        _tile_copy(
            refs.scratch.zero_tile_vmem,
            out_32b,
            g,
            state[_State.COL],
            refs.scratch.sem.at[1],
            cfg,
        ).start()

    count = jnp.maximum(end - first, 0)
    state[_State.ZERO_COPIES] = state[_State.ZERO_COPIES] + count
    state[_State.TILE_COPIES] = state[_State.TILE_COPIES] + count


def _open_group(group, refs: wm_refs.KernelRefs, cfg: wm_config.WordMajorConfig):
    state = refs.scratch.state_smem
    slot = (state[_State.SLOT] + 1) % _SLOTS
    state[_State.SLOT] = slot
    for s in range(_SLOTS):

        @pl.when(slot == s)
        def _(s=s):
            _wait_slot(s, refs, cfg)

    state[_State.OPEN_GROUP] = group
    state[_State.NEXT_WORD] = 0


def _run_window(
    w, num_entries, refs: wm_refs.KernelRefs, cfg: wm_config.WordMajorConfig
):
    """Gathers and reduces the row list's window w, a sub-chunk at a time."""
    num_simd_lanes = cfg.sc_info.num_lanes
    scratch = refs.scratch
    state = scratch.state_smem
    start = state[_State.REGION] + w * cfg.window_size
    copies = [
        pltpu.make_async_copy(
            hbm.at[pl.ds(start, cfg.window_size)],
            vmem.at[pl.ds(0, cfg.window_size)],
            scratch.sem.at[0],
        )
        for vmem, hbm in (
            (scratch.slots_vmem, refs.data.row_slots),
            (scratch.sources_vmem, refs.data.row_sources),
            (scratch.weights_vmem, refs.data.row_weights),
        )
    ]

    @pl.when(state[_State.RESIDENT] == 0)
    def _():
        for copy in copies:
            copy.start()
        for copy in copies:
            copy.wait()

    entries = jnp.minimum(cfg.window_size, num_entries - w * cfg.window_size)
    col_block = state[_State.COL] // cfg.col_chunk_size

    def row_index_map(s):
        rows = scratch.sources_vmem[pl.ds(s * num_simd_lanes, num_simd_lanes)]
        if not cfg.column_packed:
            # Source rows 2k and 2k + 1 share the 32-bit row k.
            rows = jnp.bitwise_right_shift(rows, 1)
        return (rows, col_block)

    source = refs.data.source
    if not cfg.column_packed:
        source = source.bitcast(jnp.uint32)
    pltpu.emit_pipeline(
        functools.partial(_subchunk_kernel, refs=refs, cfg=cfg),
        grid=(entries // num_simd_lanes,),
        in_specs=pl.BlockSpec(
            (pl.Indirect(num_simd_lanes), cfg.gather_cols), row_index_map
        ),
    )(source)


def _subchunk_kernel(
    gather_ref, *, refs: wm_refs.KernelRefs, cfg: wm_config.WordMajorConfig
):
    num_simd_lanes = cfg.sc_info.num_lanes
    scratch = refs.scratch
    base = pl.program_id(0) * num_simd_lanes
    lanes = jax.lax.broadcasted_iota(jnp.int32, (num_simd_lanes,), 0)

    def words_and_tokens(slots):
        token = slots // cfg.reduce_group_size
        word = jnp.where(slots < 0, -1, jnp.bitwise_right_shift(token, 1))
        return word, token

    word, token = words_and_tokens(scratch.slots_vmem[pl.ds(base, num_simd_lanes)])
    prev_word, _ = words_and_tokens(
        plsc.load_gather(scratch.slots_vmem, [base + jnp.maximum(lanes - 1, 0)])
    )
    next_word, _ = words_and_tokens(
        plsc.load_gather(
            scratch.slots_vmem, [base + jnp.minimum(lanes + 1, num_simd_lanes - 1)]
        )
    )
    real = word >= 0
    # A word row's rows never straddle a sub-chunk.
    first = real & ((lanes == 0) | (prev_word != word))
    last = real & ((lanes == num_simd_lanes - 1) | (next_word != word))
    odd = real & ((token & 1) == 1)
    even = (real & ~odd).astype(jnp.int32)
    odd = odd.astype(jnp.int32)
    even_through = plsc.cumsum(even)
    odd_through = plsc.cumsum(odd)

    # Per word row of the sub-chunk, in order: its first row, rows of each
    # token, and the word row.
    lists = scratch.word_lists_vmem
    for i, (values, mask) in enumerate(
        (
            (lanes, first),
            (word, first),
            (even_through - even, first),
            (odd_through - odd, first),
            (even_through, last),
            (odd_through, last),
        )
    ):
        plsc.store_compressed(lists.at[i, pl.ds(0, num_simd_lanes)], values, mask=mask)
    num_even = lists[4, pl.ds(0, num_simd_lanes)] - lists[2, pl.ds(0, num_simd_lanes)]
    num_odd = lists[5, pl.ds(0, num_simd_lanes)] - lists[3, pl.ds(0, num_simd_lanes)]
    desc = (
        lists[0, pl.ds(0, num_simd_lanes)]
        | (num_even << 4)
        | (num_odd << 9)
        # Below 2**31: word rows are fewer than wm_config.MAX_WORDS.
        | (lists[1, pl.ds(0, num_simd_lanes)] << 14)
    )
    for i in range(num_simd_lanes):
        scratch.desc_smem[i] = desc[i]
    num_words = plsc.all_reduce_population_count(first)[0]

    @pl.loop(0, num_words)
    def _(j):
        d = scratch.desc_smem[j]
        _reduce_word(
            base,
            d & 15,
            (d >> 4) & 31,
            (d >> 9) & 31,
            d >> 14,
            gather_ref,
            refs,
            cfg,
        )


def _reduce_word(
    base, first_row, num_even, num_odd, word, gather_ref, refs: wm_refs.KernelRefs, cfg
):
    """Reduces the word row whose rows start at first_row into the stage."""
    num_simd_lanes = cfg.sc_info.num_lanes
    scratch = refs.scratch
    state = scratch.state_smem
    group = word // _TG
    word_in_group = word % _TG

    @pl.when(group != state[_State.OPEN_GROUP])
    def _():
        _close_group(refs, cfg)
        _zero_groups(state[_State.DONE_GROUP] + 1, group, refs, cfg)
        _open_group(group, refs, cfg)

    @pl.when(state[_State.NEXT_WORD] < word_in_group)
    def _():
        _zero_rows(state[_State.NEXT_WORD], word_in_group, refs, cfg)

    state[_State.NEXT_WORD] = word_in_group + 1
    out = scratch.stage_vmem.at[state[_State.SLOT], word_in_group]
    zero = jnp.zeros((num_simd_lanes,), jnp.float32)
    mask = jnp.uint32(0xFFFF0000)

    def row_terms(row):
        """(row, shift, weight) turning a gathered word into the row's term."""
        row = jnp.minimum(first_row + row, num_simd_lanes - 1)
        at = jnp.full((num_simd_lanes,), base + row, jnp.int32)
        weight = plsc.load_gather(scratch.weights_vmem, [at])
        if cfg.column_packed:
            return row, None, weight
        # The even (low-half) row moves into the float32 sign/exponent bits.
        source = plsc.load_gather(scratch.sources_vmem, [at])
        return row, jnp.where((source & 1) == 0, 16, 0).astype(jnp.uint32), weight

    def term(terms, cols):
        row, shift, weight = terms
        val = gather_ref[row, cols]
        return (
            plsc.bitcast(jnp.bitwise_and(jnp.left_shift(val, shift), mask), jnp.float32)
            * weight
        )

    def packed_terms(terms, cols):
        """The terms of a column-packed word's two columns (low, high half)."""
        row, _, weight = terms
        val = gather_ref[row, cols]
        return (
            plsc.bitcast(jnp.left_shift(val, 16), jnp.float32) * weight,
            plsc.bitcast(jnp.bitwise_and(val, mask), jnp.float32) * weight,
        )

    def store(cols, even, odd):
        word_val = plsc.pack(even, odd, format=plsc.PackFormat.INTERLEAVED)
        out[cols] = plsc.bitcast(word_val, jnp.uint32)

    # A column-packed word's high half is the column gather_cols further on.
    halves = (0, cfg.gather_cols) if cfg.column_packed else (0,)

    def column_terms(terms, c):
        """Per output column half, the rows' terms at gathered columns c."""
        cols = pl.ds(c, num_simd_lanes)
        if cfg.column_packed:
            return tuple(zip(*(packed_terms(t, cols) for t in terms)))
        return ([term(t, cols) for t in terms],)

    def shape_loop(ne, no):
        def run():
            terms = [row_terms(r) for r in range(ne + no)]

            @plsc.parallel_loop(
                0,
                cfg.gather_cols,
                step=num_simd_lanes,
                unroll=_gather_unroll(cfg, (ne, no)),
            )
            def _(c):
                for half, vals in zip(halves, column_terms(terms, c)):
                    even = functools.reduce(jnp.add, vals[:ne]) if ne else zero
                    odd = functools.reduce(jnp.add, vals[ne:]) if no else zero
                    store(pl.ds(c + half, num_simd_lanes), even, odd)

        return run

    def generic():
        # Any other shape: the tokens' sums are built in VMEM a row at a time,
        # in row order, then packed.
        acc = scratch.acc_vmem

        def accumulate(start, count, which):
            @pl.when(count == 0)
            def _():
                @plsc.parallel_loop(
                    0, cfg.col_chunk_size, step=num_simd_lanes, unroll=_UNROLL
                )
                def _(c):
                    acc[which, pl.ds(c, num_simd_lanes)] = zero

            @pl.loop(0, count)
            def _(j):
                terms = [row_terms(start + j)]

                @pl.when(j == 0)
                def _():
                    @plsc.parallel_loop(
                        0,
                        cfg.gather_cols,
                        step=num_simd_lanes,
                        unroll=_gather_unroll(cfg),
                    )
                    def _(c):
                        for half, (val,) in zip(halves, column_terms(terms, c)):
                            acc[which, pl.ds(c + half, num_simd_lanes)] = val

                @pl.when(j > 0)
                def _():
                    @plsc.parallel_loop(
                        0,
                        cfg.gather_cols,
                        step=num_simd_lanes,
                        unroll=_gather_unroll(cfg),
                    )
                    def _(c):
                        for half, (val,) in zip(halves, column_terms(terms, c)):
                            cols = pl.ds(c + half, num_simd_lanes)
                            acc[which, cols] = acc[which, cols] + val

        accumulate(0, num_even, 0)
        accumulate(num_even, num_odd, 1)

        @plsc.parallel_loop(0, cfg.col_chunk_size, step=num_simd_lanes, unroll=_UNROLL)
        def _(c):
            cols = pl.ds(c, num_simd_lanes)
            store(cols, acc[0, cols], acc[1, cols])

    # One shape test per word row in the common case: nested conds, most
    # frequent shape outermost, ran 1-3% faster than a chain of pl.when.
    dispatch = generic
    for ne, no in reversed(_SHAPES):
        dispatch = functools.partial(
            jax.lax.cond,
            (num_even == ne) & (num_odd == no),
            shape_loop(ne, no),
            dispatch,
        )
    dispatch()
