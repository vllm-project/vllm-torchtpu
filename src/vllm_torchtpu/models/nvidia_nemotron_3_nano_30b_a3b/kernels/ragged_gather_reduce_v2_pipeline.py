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
"""SparseCore body of the combine as one software pipeline per subcore.

Each subcore walks its row partition (the sorted valid rows first) in steps of
one SIMD-lane count of rows, over its whole column partition at once. A step's
row gather is started while the step before it computes, across what the
shared kernel's row blocks would be, so only the first gather of a window is
exposed. Each step writes only the last row of every reduce group that ends
in it: that row holds the group's full sum. The computed values and their
order are the shared kernel's (`kernels/sparse_core/ragged_gather_reduce_v2`).
"""

import dataclasses
import functools
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

# Scatter destination of a row that does not end its group: not written.
_NO_ROW = -1
# Rows per index gather; a window is a whole number of them.
INDEX_ROWS = 64
# Window-sized index buffers in scratch: sorted rows, source rows, gather
# rows and weights.
WINDOW_BUFFERS = 4


def window_rows_capacity(cfg: Any) -> int:
    """Most rows whose index buffers fit SparseCore VMEM beside the rest."""
    lanes = cfg.sc_info.num_lanes
    words = cfg.sc_info.vmem_capacity_bytes // 4
    # Kept 10% under for TC-tiling padding: the carry row, the two gathered
    # row slots, the reduced rows and the lane-sized vectors.
    fixed = cfg.col_size + 3 * lanes * cfg.col_chunk_size + 4 * lanes
    return (int(words * 0.9) - fixed) // WINDOW_BUFFERS


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Scratch:
    num_rows: Any
    next_window_first_row: Any
    sorted_rows: Any
    src_rows: Any
    gather_rows: Any
    weights: Any
    carry: Any
    gathered: Any
    reduced: Any
    prev_dst_row: Any
    sem: Any

    @classmethod
    def create_scratch_types(cls, cfg: Any) -> "Scratch":
        lanes = cfg.sc_info.num_lanes
        chunk = cfg.col_chunk_size
        window = pltpu.VMEM((cfg.window_size,), jnp.int32)
        return cls(
            num_rows=pltpu.VMEM((lanes,), jnp.int32),
            next_window_first_row=pltpu.VMEM((lanes,), jnp.int32),
            sorted_rows=window,
            src_rows=window,
            gather_rows=window,
            weights=pltpu.VMEM((cfg.window_size,), jnp.float32),
            carry=pltpu.VMEM((chunk,), jnp.float32),
            gathered=pltpu.VMEM((2, lanes, chunk), jnp.uint32),
            reduced=pltpu.VMEM((lanes, chunk), jnp.float32),
            prev_dst_row=pltpu.SMEM((1,), jnp.int32),
            # Staging (2), index gathers, the two gather slots, the scatter.
            sem=pltpu.SemaphoreType.DMA((6,)),
        )


def main_kernel(index, x_hbm, weights_hbm, out_hbm, s: Scratch, *, cfg: Any):
    assert cfg.num_col_chunks == 1, "one column chunk per partition"
    core_id = lax.axis_index((cfg.core_axis_name, cfg.subcore_axis_name))
    row_partition_id = core_id // cfg.num_column_partitions
    col_start = (core_id % cfg.num_column_partitions) * cfg.col_size

    num_rows_dma = pltpu.make_async_copy(
        index.num_src_rows_per_row_partition, s.num_rows, s.sem.at[0]
    )
    num_rows_dma.start()
    num_rows_dma.wait()
    num_rows_per_partition = s.num_rows[...]
    num_rows = jnp.array(0, jnp.int32)
    for i in range(cfg.num_row_partitions):
        num_rows = jnp.where(row_partition_id == i, num_rows_per_partition[i], num_rows)

    # The reduction carry (no previous group yet) persists across windows.
    s.prev_dst_row[0] = -1
    pl.loop(0, pl.cdiv(num_rows, cfg.window_size))(
        functools.partial(
            _window_kernel,
            index=index,
            x_hbm=x_hbm,
            weights_hbm=weights_hbm,
            out_hbm=out_hbm,
            s=s,
            num_rows=num_rows,
            row_partition_id=row_partition_id,
            col_start=col_start,
            cfg=cfg,
        )
    )


def _window_kernel(
    window_id: jax.Array,
    *,
    index,
    x_hbm,
    weights_hbm,
    out_hbm,
    s: Scratch,
    num_rows: jax.Array,
    row_partition_id: jax.Array,
    col_start: jax.Array,
    cfg: Any,
):
    """Stages one window of the sort permutation, then pipelines its rows."""
    lanes = cfg.sc_info.num_lanes
    window = cfg.window_size
    sorted_hbm = index.sorted_by_validity

    window_row = window_id * window
    window_start = row_partition_id * cfg.row_partition_size_padded + window_row
    sorted_dma = pltpu.make_async_copy(
        sorted_hbm.at[pl.ds(window_start, window)], s.sorted_rows, s.sem.at[0]
    )
    # The next window's first row tells whether this window's last group goes
    # on; clamped, the last window reads a harmless past-the-end row.
    next_start = jnp.minimum(window_start + window, sorted_hbm.shape[0] - lanes)
    next_dma = pltpu.make_async_copy(
        sorted_hbm.at[pl.ds(next_start, lanes)], s.next_window_first_row, s.sem.at[1]
    )
    sorted_dma.start()
    next_dma.start()
    sorted_dma.wait()
    next_dma.wait()

    rows = jnp.minimum(window, num_rows - window_row)
    num_steps = pl.cdiv(rows, lanes)
    num_index_dmas = pl.cdiv(rows, INDEX_ROWS)

    def index_dmas(k):
        part = pl.ds(k * INDEX_ROWS, INDEX_ROWS)
        positions = s.sorted_rows.at[part]
        return (
            pltpu.make_async_copy(
                index.indices.at[positions], s.src_rows.at[part], s.sem.at[2]
            ),
            pltpu.make_async_copy(
                weights_hbm.at[positions], s.weights.at[part], s.sem.at[2]
            ),
        )

    @pl.loop(0, num_index_dmas)
    def _(k):
        for dma in index_dmas(k):
            dma.start()

    @pl.loop(0, num_index_dmas)
    def _(k):
        for dma in index_dmas(k):
            dma.wait()

    # The SparseCore indirect DMA moves 32-bit elements, so x is gathered
    # through a uint32 view: bfloat16 packs two rows per uint32 row.
    @pl.loop(0, num_index_dmas * INDEX_ROWS, step=lanes)
    def _(i):
        part = pl.ds(i, lanes)
        s.gather_rows[part] = jnp.right_shift(s.src_rows[part], cfg.row_shift)

    x_32b = x_hbm.bitcast(jnp.uint32)
    cols = pl.ds(col_start, cfg.col_chunk_size)

    def gather(step, slot):
        return pltpu.make_async_copy(
            x_32b.at[s.gather_rows.at[pl.ds(step * lanes, lanes)], cols],
            s.gathered.at[slot],
            s.sem.at[3 + slot],
        )

    def row_scatter(row, dst_row):
        return pltpu.make_async_copy(
            s.reduced.at[row], out_hbm.at[dst_row, cols], s.sem.at[5]
        )

    lane = lax.broadcasted_iota(jnp.int32, (lanes,), 0)
    next_window_first_row = s.next_window_first_row[...][0]
    gather(0, 0).start()

    def step_kernel(step, carry):
        slot = jnp.bitwise_and(step, 1)
        gather(step, slot).wait()
        # The last step gathers its own rows again, drained after the loop, so
        # the start needs no condition.
        gather(jnp.minimum(step + 1, num_steps - 1), 1 - slot).start()

        part = pl.ds(step * lanes, lanes)
        dst = s.sorted_rows[part] // cfg.reduce_group_size
        row = step * lanes + lane
        next_row = plsc.load_gather(s.sorted_rows, [jnp.minimum(row + 1, window - 1)])
        next_row = jnp.where(row + 1 == window, next_window_first_row, next_row)
        is_valid = window_row + row < num_rows
        next_is_valid = window_row + row + 1 < num_rows
        ends_group = jnp.logical_and(
            is_valid,
            jnp.logical_or(
                jnp.logical_not(next_is_valid),
                next_row // cfg.reduce_group_size != dst,
            ),
        )
        # Each group's reduced value leaves from its last row only; the other
        # rows' partial sums are never read.
        scatter_dst = jnp.where(ends_group, dst, _NO_ROW)

        _reduce_step(s, slot, part, dst, cfg)

        for i in range(lanes):
            pl.when(scatter_dst[i] != _NO_ROW)(row_scatter(i, scatter_dst[i]).start)
        for i in range(lanes):
            pl.when(scatter_dst[i] != _NO_ROW)(row_scatter(i, scatter_dst[i]).wait)
        return carry

    lax.fori_loop(0, num_steps, step_kernel, None)
    gather(num_steps - 1, jnp.bitwise_and(num_steps, 1)).wait()


def _reduce_step(s: Scratch, slot: jax.Array, part: pl.ds, dst: jax.Array, cfg: Any):
    """Weights one step's gathered rows and runs the segmented sum per group."""
    lanes = cfg.sc_info.num_lanes
    gathered = s.gathered.at[slot]
    weights = s.weights[part]
    src_rows = s.src_rows[part]
    prev_dst = s.prev_dst_row[0]

    @plsc.parallel_loop(0, cfg.col_chunk_size, step=lanes, unroll=cfg.col_loop_unroll)
    def _(col):
        cols = pl.ds(col, lanes)
        # Running sum, seeded by the carry from the previous step.
        acc = s.carry[cols]
        for row in range(lanes):
            word = gathered[row, cols]
            if cfg.in_dtype == jnp.bfloat16:
                # The even row is the low half of the word: shift the wanted
                # half into the float32 sign/exponent bits, clear the rest.
                shift = jnp.where(jnp.bitwise_and(src_rows[row], 1) == 0, 16, 0)
                word = jnp.bitwise_and(
                    jnp.left_shift(word, shift), jnp.uint32(0xFFFF0000)
                )
            value = plsc.bitcast(word, jnp.float32) * weights[row]
            # Sorting keeps the rows of one group contiguous.
            prev = prev_dst if row == 0 else dst[row - 1]
            acc = jnp.where(dst[row] == prev, acc + value, value)
            s.reduced[row, cols] = acc
        s.carry[cols] = acc

    s.prev_dst_row[0] = dst[lanes - 1]
