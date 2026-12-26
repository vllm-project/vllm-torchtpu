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

With a `PackedOut`, the body instead writes the bfloat16 output the caller
would make of those sums -- times `PackedOut.scale`, rounded to bfloat16,
zero for a group with no valid row -- straight into its HBM rows: a bfloat16
array keeps two rows per 32-bit word, so a group's value waits for its row
partner's (`_packed_step`) and each word row leaves once, partner or zeros
included.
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
# Column vectors per iteration of the packed body's word loop: at the served
# shape 8 ran the combine 7-16% faster than 2, 4 or 11.
PACK_LOOP_UNROLL = 8


@dataclasses.dataclass(frozen=True)
class PackedOut:
    """The bfloat16 output the packed body writes: of `width` columns, each
    group's float32 sum times `scale`, rounded to bfloat16 once."""

    scale: float
    width: int

    def partition_width(self, cfg: Any, col_partition_id: int) -> int:
        """Output columns of column partition `col_partition_id` (whole lane
        tiles; the last partition's may be narrower)."""
        return max(0, min(cfg.col_size, self.width - col_partition_id * cfg.col_size))


def window_rows_capacity(cfg: Any, packed: bool = False) -> int:
    """Most rows whose index buffers fit SparseCore VMEM beside the rest (of
    the packed body with `packed`)."""
    lanes = cfg.sc_info.num_lanes
    words = cfg.sc_info.vmem_capacity_bytes // 4
    # Kept 10% under for TC-tiling padding: the carry row, the two gathered
    # row slots, the reduced rows and the lane-sized vectors; the packed
    # body's word rows and its zero and partner rows.
    chunk = cfg.col_chunk_size
    fixed = cfg.col_size + 3 * lanes * chunk + 4 * lanes
    if packed:
        fixed += lanes * chunk + 3 * chunk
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
    # The packed body's (`PackedOut`) state; None otherwise.
    words: Any = None
    zeros: Any = None
    writes: Any = None
    packed_state: Any = None

    @classmethod
    def create_scratch_types(cls, cfg: Any, packed: bool = False) -> "Scratch":
        lanes = cfg.sc_info.num_lanes
        chunk = cfg.col_chunk_size
        window = pltpu.VMEM((cfg.window_size,), jnp.int32)
        if packed:
            return cls(
                num_rows=pltpu.VMEM((lanes,), jnp.int32),
                next_window_first_row=pltpu.VMEM((lanes,), jnp.int32),
                sorted_rows=window,
                src_rows=window,
                gather_rows=window,
                weights=pltpu.VMEM((cfg.window_size,), jnp.float32),
                carry=pltpu.VMEM((chunk,), jnp.float32),
                gathered=pltpu.VMEM((2, lanes, chunk), jnp.uint32),
                # The step's rows, then a zero row and the sum an even token
                # keeps for its partner in the next step, flat: rows picked by
                # a traced index are read at a flat offset.
                reduced=pltpu.VMEM(((lanes + 2) * chunk,), jnp.float32),
                prev_dst_row=pltpu.SMEM((1,), jnp.int32),
                sem=pltpu.SemaphoreType.DMA((6,)),
                # The step's word rows, as they leave, flat as `reduced`.
                words=pltpu.VMEM((lanes * chunk,), jnp.uint32),
                zeros=pltpu.VMEM((chunk,), jnp.uint32),
                # Per word row the step writes: its low and high halves'
                # `reduced` rows and its index.
                writes=pltpu.SMEM((3 * lanes,), jnp.int32),
                # Whether `reduced` holds a kept sum; the last word row
                # written; word rows started since the last wait.
                packed_state=pltpu.SMEM((3,), jnp.int32),
            )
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


def main_kernel(
    index,
    x_hbm,
    weights_hbm,
    out_hbm,
    s: Scratch,
    *,
    cfg: Any,
    packed: PackedOut | None = None,
):
    assert cfg.num_col_chunks == 1, "one column chunk per partition"
    core_id = lax.axis_index((cfg.core_axis_name, cfg.subcore_axis_name))
    row_partition_id = core_id // cfg.num_column_partitions
    col_partition_id = core_id % cfg.num_column_partitions
    col_start = col_partition_id * cfg.col_size

    num_rows_dma = pltpu.make_async_copy(
        index.num_src_rows_per_row_partition, s.num_rows, s.sem.at[0]
    )
    num_rows_dma.start()
    num_rows_dma.wait()
    num_rows_per_partition = s.num_rows[...]
    num_rows = jnp.array(0, jnp.int32)
    for i in range(cfg.num_row_partitions):
        num_rows = jnp.where(row_partition_id == i, num_rows_per_partition[i], num_rows)

    writer = None
    if packed is not None:
        writer = _PackedWriter(
            cfg, packed, out_hbm, s, row_partition_id, col_partition_id, col_start
        )
        writer.init()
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
            writer=writer,
        )
    )
    if writer is not None:
        writer.finish()


class _PackedWriter:
    """Writes a subcore's word rows of the packed output, in order, each once:
    the word rows of its row partition's tokens (two per word) in its
    column partition's columns, zeros where no group ends."""

    def __init__(
        self, cfg, packed, out_hbm, s, row_partition_id, col_partition_id, col_start
    ):
        tokens = cfg.row_partition_size // cfg.reduce_group_size
        assert cfg.row_partition_size % cfg.reduce_group_size == 0
        assert tokens % 2 == 0, "a row partition holds whole word rows"
        self.s = s
        self.scale = packed.scale
        self.lanes = cfg.sc_info.num_lanes
        self.chunk = cfg.col_chunk_size
        # A 16-bit array's rows reach the SparseCore as 32-bit row pairs.
        self.out = out_hbm.bitcast(jnp.uint32)
        self.first_word = row_partition_id * (tokens // 2)
        self.end_word = self.first_word + tokens // 2
        self.col_start = col_start
        widths = [
            packed.partition_width(cfg, p) for p in range(cfg.num_column_partitions)
        ]
        assert all(w > 0 for w in widths), widths
        # Each width's copies, issued only on its column partitions.
        self.by_width = {
            w: functools.reduce(
                jnp.logical_or,
                [col_partition_id == p for p, pw in enumerate(widths) if pw == w],
            )
            for w in sorted(set(widths))
        }

    def _copy(self, src, word, width, offset=0):
        return pltpu.make_async_copy(
            src.at[pl.ds(offset, width)],
            self.out.at[word, pl.ds(self.col_start, width)],
            self.s.sem.at[5],
        )

    def _start(self, src, word, offset=0):
        for width, here in self.by_width.items():
            pl.when(here)(self._copy(src, word, width, offset).start)

    def init(self):
        s, lanes = self.s, self.lanes

        @pl.loop(0, self.chunk, step=lanes)
        def _(i):
            s.zeros[pl.ds(i, lanes)] = jnp.zeros((lanes,), jnp.uint32)
            # `_packed_step`'s zero row of `reduced`.
            s.reduced[pl.ds(lanes * self.chunk + i, lanes)] = jnp.zeros(
                (lanes,), jnp.float32
            )

        s.packed_state[0] = 0
        s.packed_state[1] = self.first_word - 1
        s.packed_state[2] = 0

    def write(self, src, word, offset=0):
        """Starts word row `word` from VMEM `src` at `offset`, after zeros for
        the word rows skipped since the last one written."""
        s = self.s
        last = s.packed_state[1]

        @pl.loop(last + 1, word)
        def _(skipped):
            self._start(s.zeros, skipped)

        self._start(src, word, offset)
        s.packed_state[1] = word
        s.packed_state[2] = s.packed_state[2] + (word - last)

    def wait(self):
        """Waits for every word row started since the last wait."""
        s = self.s

        @pl.loop(0, s.packed_state[2])
        def _(_):
            for width, here in self.by_width.items():
                pl.when(here)(self._copy(s.zeros, 0, width).wait)

        s.packed_state[2] = 0

    def finish(self):
        """Zeros for the partition's word rows past the last one written."""
        s = self.s

        @pl.loop(s.packed_state[1] + 1, self.end_word)
        def _(skipped):
            self._start(s.zeros, skipped)

        s.packed_state[2] = s.packed_state[2] + self.end_word - 1 - s.packed_state[1]
        self.wait()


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
    writer: _PackedWriter | None,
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
        if writer is not None:
            _packed_step(
                s, slot, part, dst, next_row, next_is_valid, ends_group, writer, cfg
            )
            return carry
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


def _reduce_step(
    s: Scratch,
    slot: jax.Array,
    part: pl.ds,
    dst: jax.Array,
    cfg: Any,
    flat: bool = False,
):
    """Weights one step's gathered rows and runs the segmented sum per group
    (into a flat `s.reduced` with `flat`: the packed body)."""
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
            if flat:
                s.reduced[pl.ds(row * cfg.col_chunk_size + col, lanes)] = acc
            else:
                s.reduced[row, cols] = acc
        s.carry[cols] = acc

    s.prev_dst_row[0] = dst[lanes - 1]


def _packed_step(s, slot, part, dst, next_row, next_is_valid, ends_group, writer, cfg):
    """One step of the packed body: the step's sums (`_reduce_step`), then
    the word rows its groups complete, each from its two tokens' sums
    (`_write_words`).

    An even token whose odd partner's group comes next keeps its sum until
    that group ends; every other group that ends completes its word row,
    with its partner's sum or zeros. Rows run in token order, so the next
    group that ends is the partner's."""
    lanes = cfg.sc_info.num_lanes
    group = cfg.reduce_group_size
    even = jnp.bitwise_and(dst, 1) == 0
    keeps = jnp.logical_and(
        jnp.logical_and(ends_group, even),
        jnp.logical_and(next_is_valid, next_row // group == dst + 1),
    )
    writes = jnp.logical_and(ends_group, jnp.logical_not(keeps))
    ends_i = ends_group.astype(jnp.int32)
    keeps_i = keeps.astype(jnp.int32)
    writes_i = writes.astype(jnp.int32)
    even_i = even.astype(jnp.int32)
    zero_row, partner_row = lanes, lanes + 1

    _reduce_step(s, slot, part, dst, cfg, flat=True)

    # The word rows this step completes, in order: `s.writes` holds each
    # one's low-half row, high-half row and index.
    partner = jnp.where(s.packed_state[0] != 0, partner_row, zero_row)
    count = jnp.array(0, jnp.int32)
    for i in range(lanes):
        is_even = even_i[i] != 0
        s.writes[count] = jnp.where(is_even, i, partner)
        s.writes[lanes + count] = jnp.where(is_even, zero_row, i)
        s.writes[2 * lanes + count] = jnp.right_shift(dst[i], 1)
        count = count + writes_i[i]
        partner = jnp.where(
            ends_i[i] != 0, jnp.where(keeps_i[i] != 0, i, zero_row), partner
        )
    _write_words(s, count, writer, cfg)

    # A sum kept for the next step moves out of the rows the next step reuses
    # (after this step's words read the partner row).
    s.packed_state[0] = (partner != zero_row).astype(jnp.int32)

    @pl.when(partner < lanes)
    def _():
        chunk = cfg.col_chunk_size

        @plsc.parallel_loop(0, chunk, step=lanes)
        def _(col):
            s.reduced[pl.ds(partner_row * chunk + col, lanes)] = s.reduced[
                pl.ds(partner * chunk + col, lanes)
            ]


def _write_words(s, count, writer, cfg):
    """Packs and writes the step's `count` word rows (`s.writes`): each
    half's sum times the scale, rounded to bfloat16."""
    lanes = cfg.sc_info.num_lanes
    chunk = cfg.col_chunk_size
    fmt = plsc.PackFormat.INTERLEAVED
    scale = writer.scale

    @pl.loop(0, count)
    def _(k):
        low = s.writes[k] * chunk
        high = s.writes[lanes + k] * chunk
        out = k * chunk

        @plsc.parallel_loop(0, chunk, step=lanes, unroll=PACK_LOOP_UNROLL)
        def _(col):
            low_sum = s.reduced[pl.ds(low + col, lanes)]
            high_sum = s.reduced[pl.ds(high + col, lanes)]
            s.words[pl.ds(out + col, lanes)] = plsc.bitcast(
                plsc.pack(low_sum * scale, high_sum * scale, format=fmt), jnp.uint32
            )

        writer.write(s.words, s.writes[2 * lanes + k], out)

    writer.wait()
