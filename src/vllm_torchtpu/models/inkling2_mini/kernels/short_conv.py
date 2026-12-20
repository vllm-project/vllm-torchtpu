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
"""Pallas kernel for ``ops/sconv.py:ragged_short_conv``, same arithmetic.

The kernel reads the pool as ``[K - 1, num_slots, D]``, a transpose that is a
bitcast of the pool's TPU layout (the 3-row history axis major), and keeps the
stream's channels of every slot in VMEM for the call: one DMA in, one out, in
place of the reference's whole-pool relayouts and per-request slot loops.

Each token block is convolved in 128-lane tiles laid out row-contiguous in
VMEM, so lag ``l`` is a load ``l`` rows up. In a row among the first ``K - 1``
of its request, a lag that reaches before the request start reads the
request's carried state row instead: those rows are copied into per-lag
override planes, selected per row, so every row keeps the reference's order
of operations.

A decode step (one token per request, each in its own slot) skips that
per-request work: it convolves in slot order, where a slot's carried rows are
its own, and moves the tokens' rows to their slots and back by one-hot
matmuls: one nonzero product per output, so values are exact for finite
inputs (a zero may lose its sign; a non-finite value reaches every row).

``short_conv_chained`` runs consecutive convs of one pool as a chain: a call
can take its slot rows from the previous call (which read them while its own
were in flight) and leave its new rows for the next call to write back, so a
chain of calls waits for one slot-row read and one write in all.

A decode-path call reads no SMEM scalar until it writes: it starts its
slot-row copies and convolves while its scalars are copied to SMEM, and then
either writes its rows (a decode step) or reads them again and runs the
general path.
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.layers.core.mamba_utils import clip_query_start_loc

# Rows before a token block that its lags read, and the rows of one step of
# the row loop: one bf16 sublane tile.
_ROWS = 16
_LANES = 128
_MAX_TOKEN_BLOCK = 256
_MAX_CHANNEL_BLOCK = 1536
# Lanes of one slot-row DMA: the slot rows move as several concurrent DMAs,
# which the decode path waits and starts around each chunk's convolution.
_MAX_DMA_LANES = 1152
# Up to this many tokens a step is one block over all channels when it fits.
_SINGLE_BLOCK_TOKENS = 64
# VMEM the blocks and scratch of one call may take: half the default scoped
# limit, leaving the rest to the pipeline's own buffers.
VMEM_BUDGET_BYTES = 16 * 1024 * 1024


def _lane_tile(channels: int) -> int:
    return _LANES if channels % _LANES == 0 else channels


def _table_lanes(channels: int) -> int:
    """Lanes of the per-row and per-slot int32 tables, read per lane tile."""
    return max(_LANES, _lane_tile(channels))


def _dma_chunks(block_channels: int) -> list[tuple[int, int]]:
    """``(first lane, lanes)`` of each slot-row DMA (all rows of a lane chunk)."""
    width = block_channels
    if block_channels % _LANES == 0:
        width = max(
            w
            for w in range(_LANES, min(block_channels, _MAX_DMA_LANES) + 1, _LANES)
            if block_channels % w == 0
        )
    return [(lo, width) for lo in range(0, block_channels, width)]


def _takes_decode_path(
    block_tokens: int,
    num_token_blocks: int,
    block_channels: int,
    num_slots: int,
    kernel_size: int,
    dyn_width: int,
    chain_bytes: int = 0,
) -> bool:
    """Whether a call can run ``decode``: a one-block step of a decode bucket
    whose decode rows (and ``chain_bytes`` of chained slot rows) fit beside
    the scratch of its channel block."""
    if num_token_blocks > 1 or block_tokens > _SINGLE_BLOCK_TOKENS:
        return False
    vmem = _vmem_bytes(block_tokens, block_channels, num_slots, kernel_size)
    vmem += _decode_vmem_bytes(
        block_tokens, block_channels, num_slots, kernel_size, dyn_width
    )
    return vmem + chain_bytes <= VMEM_BUDGET_BYTES


def _decode_vmem_bytes(
    block_tokens: int,
    block_channels: int,
    num_slots: int,
    kernel_size: int,
    dyn_width: int,
) -> int:
    """VMEM of ``decode``'s rows in slot order (f32 inputs and dynamic taps,
    outputs in their dtype, at most 4 bytes), its new slot rows (at most 4
    bytes), its one-hot matrices (in the inputs' dtype, at most 4 bytes) and
    its int32 slot kinds and live tokens."""
    slot_rows = pl.cdiv(num_slots, 8) * 8
    dyn_lanes = pl.cdiv(dyn_width, _LANES) * _LANES
    one_hots = 2 * pl.cdiv(num_slots, _LANES) * _LANES * block_tokens * 4
    kinds = (slot_rows + block_tokens) * _table_lanes(block_channels) * 4
    new_rows = (kernel_size - 1) * slot_rows * block_channels * 4
    return (
        slot_rows * (2 * block_channels + dyn_lanes) * 4 + new_rows + one_hots + kinds
    )


def _vmem_bytes(
    block_tokens: int, block_channels: int, num_slots: int, kernel_size: int
) -> int:
    """VMEM of one call per the scratch in ``short_conv``: double-buffered x,
    halo and y blocks (bf16), the f32 rows and override planes, the slot rows
    (bf16 staging and f32) and the per-row and per-slot int32 tables."""
    history = kernel_size - 1
    rows = 2 * (2 * block_tokens + _ROWS) * 2 + (_ROWS + block_tokens) * 4
    overrides = history * block_tokens * 4
    slot_rows = history * (
        pl.cdiv(num_slots, _ROWS) * _ROWS * 2 + pl.cdiv(num_slots, 8) * 8 * 4
    )
    tables = (
        (block_tokens + pl.cdiv(num_slots, 8) * 8) * _table_lanes(block_channels) * 4
    )
    return block_channels * (rows + overrides + slot_rows) + tables


def _channel_block(
    block_tokens: int, channels: int, num_slots: int, kernel_size: int
) -> int:
    limit = channels if block_tokens <= _SINGLE_BLOCK_TOKENS else _MAX_CHANNEL_BLOCK
    if channels % _LANES:
        blocks = [channels]
    else:
        blocks = [
            b for b in range(min(limit, channels), 0, -_LANES) if channels % b == 0
        ]
    for block in blocks:
        if _vmem_bytes(block_tokens, block, num_slots, kernel_size) <= (
            VMEM_BUDGET_BYTES
        ):
            return block
    raise ValueError(
        f"No channel block of {channels} channels fits {VMEM_BUDGET_BYTES} bytes "
        f"of VMEM at {block_tokens} tokens and {num_slots} state slots; lower "
        "--max-num-seqs."
    )


def _decode_tables(
    read_slot: jax.Array,
    write_slot: jax.Array,
    query_lens: jax.Array,
    total_tokens: jax.Array,
    end: jax.Array,
    *,
    num_slots: int,
    block_tokens: int,
    lanes: int,
    dtype: jnp.dtype,
) -> tuple[jax.Array, ...]:
    """What ``decode`` reads, from step metadata shared by every call of a
    step: whether the step is one token per request, each in a slot no other
    request writes (``[1]`` int32); the one-hot ``[num_slots, block_tokens]``
    taking token rows to slot rows and its transpose; each slot's kind
    ``[num_slots, lanes]`` int32 (1: written with its carried state, 2:
    written without, 0: not written); and whether each token is live
    ``[block_tokens, lanes]`` int32. Token ``r`` is request ``r`` there."""
    requests = min(write_slot.shape[0], block_tokens)
    live = jnp.arange(write_slot.shape[0], dtype=jnp.int32) < end
    owns = live[None, :] & (
        write_slot[None, :] == jnp.arange(num_slots, dtype=jnp.int32)[:, None]
    )
    one_token = (write_slot >= 0) & (query_lens == 1)
    fast = (
        jnp.all(one_token | ~live)
        & jnp.all(jnp.sum(owns, axis=1) <= 1)
        & (total_tokens == end)
    )
    to_slots = jnp.pad(owns[:, :requests], ((0, 0), (0, block_tokens - requests)))
    kind = jnp.sum(jnp.where(owns, jnp.where(read_slot >= 0, 1, 2), 0), axis=1)
    return (
        fast.astype(jnp.int32)[None],
        to_slots.astype(dtype),
        to_slots.T.astype(dtype),
        jnp.broadcast_to(kind.astype(jnp.int32)[:, None], (num_slots, lanes)),
        jnp.broadcast_to(
            (jnp.arange(block_tokens) < total_tokens).astype(jnp.int32)[:, None],
            (block_tokens, lanes),
        ),
    )


class _Scalars:
    """One int32 table of the packed SMEM scalars, from ``offset``."""

    def __init__(self, ref, offset: int):
        self.ref, self.offset = ref, offset

    def __getitem__(self, i):
        return self.ref[self.offset + i]


@dataclasses.dataclass(frozen=True)
class _Chain:
    """What a decode-step call of a chain does besides its own conv: take its
    slot rows from an operand (``rows``), write another stream's rows back
    (``flush_offset``, ``flush_channels``), read the next stream's rows
    (``prefetch_offset``, ``prefetch_channels``), and leave its own new rows
    to the next call (``defer``)."""

    rows: bool = False
    flush_offset: int = 0
    flush_channels: int = 0
    prefetch_offset: int = 0
    prefetch_channels: int = 0
    defer: bool = False
    # Streams (their channel offsets) whose slot rows of ``piece_width``
    # columns from a per-call column (a scalar operand) the call reads for a
    # conv run elsewhere (``read_pieces`` of ``short_conv_chained``), on any step.
    piece_offsets: tuple[int, ...] = ()
    piece_width: int = 0
    # Also writes given piece rows of the same streams and columns to another
    # pool (the previous layer's, whose pieces were convolved elsewhere).
    flush_pieces: bool = False
    # The flushed stream rows go to that other pool, not this call's.
    flush_other: bool = False

    @property
    def returns_rows(self) -> bool:
        return self.rows or self.defer


def _branch(pred: jax.Array, body) -> None:
    """``body()`` under ``pred`` as a real branch: a ``pl.when`` inside a loop
    was measured to cost its body on every iteration."""
    jax.lax.fori_loop(0, pred.astype(jnp.int32), lambda _, c: (body(), c)[1], 0)


def _lane_tiles(num_tiles: int, static: bool, body) -> None:
    """``body(c)`` for every lane tile c: unrolled when ``static`` (a few
    rows per tile, too short a loop body to hide its latency), else a loop."""
    if static or num_tiles == 1:
        for c in range(num_tiles):
            body(c)
    else:
        pl.loop(0, num_tiles)(body)


def _kernel(
    scalars_ref,
    *refs,
    scalar_offsets: tuple[int, ...],
    kernel_size: int,
    num_slots: int,
    has_halo: bool,
    channel_blocks: int,
    num_heads: int,
    head_width: int,
    chan_offset: int,
    scale: float,
    decode_path: bool,
    chain: _Chain,
    interpret: bool,
    project: tuple[int, ...] = (),
):
    history = kernel_size - 1
    # The packed scalars arrive in VMEM and are copied to SMEM by hand, so
    # that the work that needs none of them runs while the copy is in flight.
    *refs, scalars_smem, scalars_sem, fence = refs
    qsl_ref, read_slot_ref, write_slot_ref, total_ref, first_ref, end_ref, fast_ref = (
        _Scalars(scalars_smem, offset) for offset in scalar_offsets
    )
    refs = list(refs)
    # With ``project`` (each weight's inputs, as an index into the distinct
    # inputs), x's projection inputs and weights (the call makes x in its
    # prologue), else x.
    if project:
        inputs_refs = [refs.pop(0) for _ in range(max(project) + 1)]
        weight_refs = [refs.pop(0) for _ in project]
    x_ref = None if project else refs.pop(0)
    halo_ref = refs.pop(0) if has_halo else None
    taps_ref = refs.pop(0)
    dyn_ref = refs.pop(0) if num_heads else None
    if decode_path:
        to_slots_ref, to_tokens_ref, kind_ref, live_ref = refs[:4]
        refs = refs[4:]
    if chain.rows:
        # This stream's slot rows: never read, the decode path updates them
        # through ``new_rows_ref``, which input_output_aliases makes the same
        # buffer.
        refs.pop(0)
    flush_ref = refs.pop(0) if chain.flush_channels else None
    num_flushed = len(chain.piece_offsets) if chain.flush_pieces else 0
    flushed_refs = [refs.pop(0) for _ in range(num_flushed)]
    column_ref = refs.pop(0) if chain.piece_offsets else None
    refs.pop(0)  # the pool: aliased to its output
    if num_flushed:
        refs.pop(0)  # the other pool: aliased to its output
    y_ref, pool_ref = refs.pop(0), refs.pop(0)
    new_rows_ref = refs.pop(0) if chain.returns_rows else None
    prefetch_ref = refs.pop(0) if chain.prefetch_channels else None
    piece_refs = [refs.pop(0) for _ in chain.piece_offsets]
    other_pool_ref = refs.pop(0) if num_flushed else None
    if piece_refs:
        piece_sems = refs.pop()
    x_ext, override, offsets, shift, staged, slots, sems, chain_sems = refs[:8]
    if new_rows_ref is not None:
        # Aliased to ``rows_ref`` when given: the rows are updated in place.
        staged = new_rows_ref
    if decode_path:
        xs, ys = refs[8:10]
        dyn_s = refs[10] if dyn_ref is not None else None
        new_rows = refs[11 if dyn_ref is not None else 10] if not chain.defer else None
        if project:
            x_ref = refs[10 + (dyn_ref is not None) + (not chain.defer)]
    block_tokens, block_channels = y_ref.shape
    lane = _lane_tile(block_channels)
    num_tiles = block_channels // lane
    # Dynamic taps: with one channel block the tiles are unrolled and slice
    # their heads' taps statically; across channel blocks each tile lies in
    # one head and selects its taps at run time. A one-block call (decode) has
    # too few rows per tile to hide a loop.
    single_block = not has_halo
    static_tiles = single_block or (dyn_ref is not None and channel_blocks == 1)
    ti = pl.program_id(1)
    blk_start = ti * block_tokens
    blk_end = blk_start + block_tokens
    block_offset = 0
    if channel_blocks > 1:
        block_offset = pl.program_id(0) * block_channels
        if block_channels % _LANES == 0:
            block_offset = pl.multiple_of(block_offset, _LANES)
    channel_start = chan_offset + block_offset

    def lanes_of(c):
        if isinstance(c, int):
            return pl.ds(c * lane, lane)
        return pl.ds(pl.multiple_of(c * lane, lane), lane)

    def slot_copies(to_pool: bool, rows=None) -> list:
        copies = []
        for i, (lo, width) in enumerate(_dma_chunks(block_channels)):
            vmem = (staged if rows is None else rows).at[:, :, pl.ds(lo, width)]
            hbm = pool_ref.at[:, :, pl.ds(channel_start + lo, width)]
            src, dst = (vmem, hbm) if to_pool else (hbm, vmem)
            copies.append(pltpu.make_async_copy(src, dst, sems.at[i]))
        return copies

    def chain_copies() -> list:
        copies = []
        if prefetch_ref is not None:
            src = pool_ref.at[
                :, :, pl.ds(chain.prefetch_offset, chain.prefetch_channels)
            ]
            copies.append(pltpu.make_async_copy(src, prefetch_ref, chain_sems.at[0]))
        if flush_ref is not None:
            dst_pool = other_pool_ref if chain.flush_other else pool_ref
            dst = dst_pool.at[:, :, pl.ds(chain.flush_offset, chain.flush_channels)]
            copies.append(pltpu.make_async_copy(flush_ref, dst, chain_sems.at[1]))
        return copies

    def start_reads() -> None:
        for copy in slot_copies(to_pool=False):
            copy.start()

    piece_copies = []
    if piece_refs:
        # The column comes in a VMEM vector (to a scalar register through a
        # lane reduction), not the SMEM scalars, so the copies start at once.
        piece_column = jnp.max(column_ref[...])
        for i, (offset, ref) in enumerate(zip(chain.piece_offsets, piece_refs)):
            start = pl.multiple_of(offset + piece_column, _LANES)
            src = pool_ref.at[:, :, pl.ds(start, chain.piece_width)]
            piece_copies.append(pltpu.make_async_copy(src, ref, piece_sems.at[i]))
            if other_pool_ref is not None:
                dst = other_pool_ref.at[:, :, pl.ds(start, chain.piece_width)]
                sem = piece_sems.at[len(piece_refs) + i]
                piece_copies.append(pltpu.make_async_copy(flushed_refs[i], dst, sem))

    scalar_copy = pltpu.make_async_copy(scalars_ref, scalars_smem, scalars_sem)
    if decode_path:
        # A one-block call. None of these copies depends on the step. The
        # chain's run on every step: when one is not a decode step, the
        # flushed rows are the pool's own (each call's general path leaves the
        # rows it wrote in its returned rows) and the prefetched ones go unread.
        if not chain.rows:
            start_reads()
        for copy in chain_copies() + piece_copies:
            copy.start()
        scalar_copy.start()
        # A fence: the scheduler would otherwise issue the copies after the
        # convolution, which does not depend on them.
        pl.semaphore_signal(fence, 1)
        pl.semaphore_wait(fence, 1)
        if project:
            # As in ``permute``: the CPU runtime has no bf16 dot to f32.
            operand_dtype = jnp.float32 if interpret else x_ref.dtype
            inputs = [ref[...].astype(operand_dtype) for ref in inputs_refs]
            lo = 0
            for i, weight_ref in zip(project, weight_refs, strict=True):
                # One full-depth dot per weight, as each projection runs on
                # its own: a dot of all the columns, or a split of the depth,
                # accumulates in another order.
                weight = weight_ref[...].astype(operand_dtype)
                width = weight.shape[1]
                x_ref[:, lo : lo + width] = jnp.dot(
                    inputs[i], weight, preferred_element_type=jnp.float32
                ).astype(x_ref.dtype)
                lo += width
    else:

        @pl.when((pl.program_id(0) == 0) & (ti == 0))
        def _():
            for copy in piece_copies:
                copy.start()
            scalar_copy.start()
            scalar_copy.wait()

        pl.when(ti == 0)(start_reads)

    def tap_rows(lag: int, c, dyn: jax.Array | None, rows: int = _ROWS) -> jax.Array:
        """f32 weights of lag ``lag`` on lane tile c for ``rows`` rows."""
        tap = jnp.broadcast_to(taps_ref[pl.ds(lag, 1), lanes_of(c)], (rows, lane))
        if dyn is None:
            return tap
        if channel_blocks > 1:
            head = (block_offset + c * lane) // head_width
            col = dyn[:, lag : lag + 1]
            for h in range(1, num_heads):
                other = dyn[:, h * kernel_size + lag : h * kernel_size + lag + 1]
                col = jnp.where(head == h, other, col)
            return tap + jnp.broadcast_to(col, (rows, lane))
        lo = c * lane
        parts = []
        for h in range(lo // head_width, (lo + lane - 1) // head_width + 1):
            width = min(lo + lane, (h + 1) * head_width) - max(lo, h * head_width)
            col = h * kernel_size + lag
            parts.append(jnp.broadcast_to(dyn[:, col : col + 1], (rows, width)))
        return tap + (parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=1))

    def permute(one_hot_ref, a: jax.Array) -> jax.Array:
        """``one_hot @ a``: the rows of ``a`` reordered."""
        if interpret:
            # The CPU runtime has no bf16 x bf16 -> f32 dot; each output is
            # one exact product, so f32 operands give the same values.
            a = a.astype(jnp.float32)
        exact = jax.lax.Precision.HIGHEST if a.dtype == jnp.float32 else None
        return jnp.dot(
            one_hot_ref[...].astype(a.dtype),
            a,
            precision=exact,
            preferred_element_type=jnp.float32,
        )

    def decode() -> None:
        """One token per request: convolve in slot order, where each slot's
        carried rows are its own. The tokens' inputs (with their dynamic
        taps) move to their slots' rows and the outputs back by one-hot
        matmuls, in place of per-request work (exact for finite inputs).
        Padding tokens are zeroed first: a zero weight times a non-finite
        value is not zero."""
        live = live_ref[:, :1] == 1
        xs[...] = permute(to_slots_ref, jnp.where(live, x_ref[...], 0))
        if dyn_ref is not None:
            dyn_s[...] = permute(to_slots_ref, jnp.where(live, dyn_ref[...], 0.0))
        # kind[s] = 1 for a slot written with its carried state, 2 for one
        # written without (its inputs before this token are zero), else 0.
        kind = kind_ref[:, :lane]
        carried, fresh = kind == 1, kind == 2
        dyn = None if dyn_ref is None else dyn_s[...]

        def convolve(c, out_rows, conv: bool = True):
            """Lane tile c's outputs (with ``conv``) and its new slot rows,
            written to ``out_rows`` (None: no new rows)."""
            cols = lanes_of(c)
            x = xs[:, cols]
            rows = [staged[k, :, cols].astype(jnp.float32) for k in range(history)]
            if conv:
                acc = x
                for lag in range(kernel_size):
                    src = (
                        x if lag == 0 else jnp.where(carried, rows[history - lag], 0.0)
                    )
                    acc = acc + tap_rows(lag, c, dyn, num_slots) * src
                ys[:, cols] = (acc / scale).astype(ys.dtype)
            if out_rows is None:
                return
            for k in range(history - 1):
                row = jnp.where(fresh, 0.0, rows[k])
                out_rows[k, :, cols] = jnp.where(carried, rows[k + 1], row).astype(
                    out_rows.dtype
                )
            out_rows[history - 1, :, cols] = jnp.where(
                kind > 0, x, rows[history - 1]
            ).astype(out_rows.dtype)

        # Lane chunk by lane chunk, so the slot-row DMAs overlap the work on
        # the other chunks. A call that writes its rows makes them first and
        # convolves while they are written.
        for i, (lo, width) in enumerate(_dma_chunks(block_channels)):
            if copies_in:
                copies_in[i].wait()
            for c in range(lo // lane, (lo + width) // lane):
                if copies_out:
                    convolve(c, new_rows, conv=False)
                else:
                    convolve(c, staged)
            if copies_out:
                if i == 0:
                    scalar_copy.wait()
                _branch(fast_ref[0] == 1, copies_out[i].start)
        if copies_out:
            for c in range(num_tiles):
                convolve(c, None)
        else:
            scalar_copy.wait()
        y_ref[...] = permute(to_tokens_ref, ys[...]).astype(y_ref.dtype)

    def general() -> None:
        total_tokens = total_ref[0]
        # The requests with a token in this block.
        first, end = first_ref[ti], end_ref[ti]

        # x_ext[c, _ROWS + q] = row q of the block on lane tile c, in f32.
        def load_rows(c):
            cols = lanes_of(c)
            if halo_ref is None:
                x_ext[c, pl.ds(0, _ROWS), :] = jnp.zeros((_ROWS, lane), jnp.float32)
            else:
                halo = halo_ref[:, cols].astype(jnp.float32)
                x_ext[c, pl.ds(0, _ROWS), :] = jnp.where(ti > 0, halo, 0.0)

            @pl.loop(0, block_tokens // _ROWS, unroll=True)
            def _(i):
                q = pl.multiple_of(i * _ROWS, _ROWS)
                rows = x_ref[pl.ds(q, _ROWS), cols].astype(jnp.float32)
                x_ext[c, pl.ds(q + _ROWS, _ROWS), :] = rows

        _lane_tiles(num_tiles, static_tiles, load_rows)

        # slots[k * num_tiles + c, s] = row k of slot s on lane tile c, in f32.
        @pl.when(ti == 0)
        def _():
            for copy in slot_copies(to_pool=False):
                copy.wait()

            def unpack(c):
                for k in range(history):
                    rows = staged[k, :, lanes_of(c)].astype(jnp.float32)
                    slots[k * num_tiles + c] = rows

            _lane_tiles(num_tiles, True, unpack)

        def bounds(r):
            start = qsl_ref[r]
            return start, qsl_ref[r + 1] - start

        def in_block(p):
            return (p >= blk_start) & (p < blk_end)

        def state_row(r, k: int, c):
            """Carried input k of request r on lane tile c, ``[1, lane]``; zero
            when the request carries none."""
            slot = read_slot_ref[r]
            row = slots[k * num_tiles + c, pl.ds(jnp.maximum(slot, 0), 1), :]
            return jnp.where(slot >= 0, row, 0.0)

        # offsets[q] = the request offset of block row q when it is below
        # `history`; override[lag - 1, c, q] = what lag `lag` reads instead of row
        # q - lag when offsets[q] < lag.
        offsets[...] = jnp.full(offsets.shape, history, jnp.int32)

        def start_rows(r, j: int):
            start, _ = bounds(r)
            q = start + j - blk_start
            offsets[pl.ds(q, 1), :] = jnp.full((1, offsets.shape[1]), j, jnp.int32)

            def copy(c):
                for lag in range(j + 1, kernel_size):
                    override[lag - 1, c, pl.ds(q, 1), :] = state_row(
                        r, history - lag + j, c
                    )

            _lane_tiles(num_tiles, True, copy)

        def find_starts(r, count):
            start, length = bounds(r)
            for j in range(history):
                head = (j < length) & in_block(start + j)
                _branch(head, functools.partial(start_rows, r, j))
                count += head.astype(jnp.int32)
            return count

        num_starts = jax.lax.fori_loop(first, end, find_starts, jnp.int32(0))

        def convolve(with_starts: bool, c):
            cols = lanes_of(c)

            @pl.loop(0, block_tokens // _ROWS, unroll=True)
            def _(i):
                q = pl.multiple_of(i * _ROWS, _ROWS)
                x = x_ext[c, pl.ds(q + _ROWS, _ROWS), :]
                dyn = None if dyn_ref is None else dyn_ref[pl.ds(q, _ROWS), :]
                offset = offsets[pl.ds(q, _ROWS), :] if with_starts else None
                acc = x
                for lag in range(kernel_size):
                    src = x if lag == 0 else x_ext[c, pl.ds(q + _ROWS - lag, _ROWS), :]
                    if with_starts and lag:
                        over = override[lag - 1, c, pl.ds(q, _ROWS), :]
                        src = jnp.where(offset[:, :lane] < lag, over, src)
                    acc = acc + tap_rows(lag, c, dyn) * src
                y = acc / scale
                if with_starts:
                    row = jax.lax.broadcasted_iota(jnp.int32, acc.shape, 0)
                    y = jnp.where(blk_start + q + row < total_tokens, y, 0.0)
                y_ref[pl.ds(q, _ROWS), cols] = y.astype(y_ref.dtype)

        if single_block:
            _lane_tiles(num_tiles, static_tiles, functools.partial(convolve, True))
        else:
            # Blocks with neither a request start nor padding take the short path.
            plain = (num_starts == 0) & (blk_end <= total_tokens)

            @pl.when(jnp.logical_not(plain))
            def _():
                _lane_tiles(num_tiles, static_tiles, functools.partial(convolve, True))

            @pl.when(plain)
            def _():
                _lane_tiles(num_tiles, static_tiles, functools.partial(convolve, False))

        # A request whose state rows shift by m < history (its carried rows m..
        # become rows ..history - m) shifts with every other such slot, as whole
        # planes; the rows of this step's inputs are then written per request.
        shift[...] = jnp.zeros(shift.shape, jnp.int32)

        def writes_state(r):
            start, length = bounds(r)
            writes = (write_slot_ref[r] >= 0) & (length > 0)
            return writes & in_block(start + length - 1)

        def shift_of(r):
            _, length = bounds(r)
            return jnp.where(
                read_slot_ref[r] >= 0, jnp.minimum(length, history), history
            )

        def mark_shift(r, count):
            writes = writes_state(r)

            @pl.when(writes)
            def _():
                m = shift_of(r)
                shift[pl.ds(write_slot_ref[r], 1), :] = jnp.full(
                    (1, shift.shape[1]), m, jnp.int32
                )

            return count + writes.astype(jnp.int32)

        num_writes = jax.lax.fori_loop(first, end, mark_shift, jnp.int32(0))

        @pl.when(num_writes > 0)
        def _():
            def shift_planes(c):
                m = shift[:, :lane]
                planes = [slots[k * num_tiles + c] for k in range(history)]
                for k in range(history - 1):
                    row = planes[k]
                    for n in range(history - 1 - k, 0, -1):
                        row = jnp.where(m == n, planes[k + n], row)
                    slots[k * num_tiles + c] = row

            _lane_tiles(num_tiles, True, shift_planes)

        def write_inputs(r, m: int):
            """Rows ``history - m..`` of the request's slot from this step's
            inputs; with no carried state, the rows before them are zero."""
            start, length = bounds(r)
            last = start + length - 1 - blk_start
            slot = write_slot_ref[r]

            def write(c):
                for k in range(history - m, history):
                    row = x_ext[c, pl.ds(last + _ROWS - history + 1 + k, 1), :]
                    if m == history:
                        row = jnp.where(k >= history - length, row, 0.0)
                    slots[k * num_tiles + c, pl.ds(slot, 1), :] = row

            _lane_tiles(num_tiles, True, write)

        @pl.loop(first, end)
        def _(r):
            m = shift_of(r)
            writes = writes_state(r)
            for n in range(1, history + 1):
                _branch(writes & (m == n), functools.partial(write_inputs, r, n))

        @pl.when(ti == pl.num_programs(1) - 1)
        def _():
            def pack(c):
                for k in range(history):
                    rows = slots[k * num_tiles + c].astype(staged.dtype)
                    staged[k, :, lanes_of(c)] = rows

            _lane_tiles(num_tiles, True, pack)
            copies = slot_copies(to_pool=True)
            for copy in copies:
                copy.start()
            for copy in copies:
                copy.wait()

    if not decode_path:
        general()
        for copy in piece_copies:
            copy.wait()
        return
    # The decode path runs before the step is known to be a decode step: it
    # reads no scalar and writes nothing to the pool until it is.
    copies_out = [] if chain.defer else slot_copies(to_pool=True, rows=new_rows)
    copies_in = [] if chain.rows else slot_copies(to_pool=False)
    decode()
    fast = fast_ref[0] == 1

    def commit() -> None:
        for copy in copies_out:
            copy.wait()

    def redo() -> None:
        # The slot rows are an unread operand, or decode() updated them in
        # place (a call that returns its rows): read them again.
        start_reads()
        general()

    _branch(fast, commit)
    _branch(jnp.logical_not(fast), redo)
    for copy in chain_copies() + piece_copies:
        copy.wait()


def _blocks(
    num_tokens: int, channels: int, num_slots: int, kernel_size: int
) -> tuple[int, int, int]:
    """``(block_tokens, number of token blocks, block_channels)`` of a call."""
    block_tokens = min(pl.cdiv(num_tokens, _ROWS) * _ROWS, _MAX_TOKEN_BLOCK)
    num_token_blocks = pl.cdiv(num_tokens, block_tokens)
    block_channels = _channel_block(block_tokens, channels, num_slots, kernel_size)
    return block_tokens, num_token_blocks, block_channels


def _chains(
    num_tokens: int, widest: int, num_slots: int, kernel_size: int, itemsize: int
) -> bool:
    """Whether the calls of a chain whose widest stream has ``widest``
    channels take the one-block decode path at ``num_tokens`` tokens, with
    room for the most slot rows a chained call holds (its own, the flushed
    and the prefetched rows, each at most ``widest`` wide, ``itemsize``
    bytes). Every call of a chain asks this of the same widest stream, so
    they agree; a narrower stream needs less VMEM."""
    block_tokens, num_token_blocks, block_channels = _blocks(
        num_tokens, widest, num_slots, kernel_size
    )
    rows = (kernel_size - 1) * pl.cdiv(num_slots, _ROWS) * _ROWS
    rows_bytes = rows * widest * itemsize
    return block_channels == widest and _takes_decode_path(
        block_tokens,
        num_token_blocks,
        block_channels,
        num_slots,
        kernel_size,
        dyn_width=0,
        chain_bytes=3 * rows_bytes,
    )


def short_conv(
    x: jax.Array,
    pool: jax.Array,
    taps: jax.Array,
    dyn_taps: jax.Array | None,
    state_indices: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    seq_lens: jax.Array,
    *,
    chan_offset: int,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """``ragged_short_conv`` (same arguments, results and bits) as one Pallas
    call; ``pool`` is updated in place when the caller donates it."""
    y, pool, _ = _short_conv(
        x,
        pool,
        taps,
        dyn_taps,
        (state_indices, query_start_loc, request_distribution, seq_lens),
        chan_offset=chan_offset,
        chain=_Chain(),
        interpret=interpret,
    )
    return y, pool


def short_conv_chained(
    x: jax.Array,
    pool: jax.Array,
    taps: jax.Array,
    dyn_taps: jax.Array | None,
    state_indices: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    seq_lens: jax.Array,
    *,
    chan_offset: int,
    widest: int,
    rows: jax.Array | None = None,
    flush: tuple[jax.Array, int] | None = None,
    prefetch: tuple[int, int] | None = None,
    defer: bool = False,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array | None, jax.Array | None]:
    """``short_conv`` as one call of a chain over one pool; returns ``(y,
    pool, new rows or None, prefetched rows or None)``. Slot rows travel as
    ``[K - 1, num_slots, C]`` arrays.

    Args:
      widest: the channels of the chain's widest stream, the same in every
        call of the chain: whether the calls chain is decided from it.
      rows: this stream's slot rows, the previous call's ``prefetch``.
      flush: ``(rows, chan_offset)`` of the previous stream, the previous
        call's new rows, to write to the pool.
      prefetch: ``(chan_offset, channels)`` of the next stream's slot rows to
        read for the next call.
      defer: return this stream's new rows for the next call to ``flush``
        instead of writing them.

    On a step that is not a decode step the calls write their own rows (and
    ignore ``rows`` and ``flush``); at a token count without the decode path
    they are plain ``short_conv`` calls with zero rows returned.
    """
    num_tokens, channels = x.shape
    history, num_slots = taps.shape[0] - 1, pool.shape[0]
    handled = [channels]
    handled += [] if flush is None else [flush[0].shape[2]]
    handled += [] if prefetch is None else [prefetch[1]]
    if max(handled) > widest:
        raise ValueError(f"Streams of {handled} channels in a chain of {widest}.")
    metadata = (state_indices, query_start_loc, request_distribution, seq_lens)
    itemsize = jnp.dtype(pool.dtype).itemsize
    if not _chains(num_tokens, widest, num_slots, taps.shape[0], itemsize):
        y, pool, _ = _short_conv(
            x,
            pool,
            taps,
            dyn_taps,
            metadata,
            chan_offset=chan_offset,
            chain=_Chain(),
            interpret=interpret,
        )
        zeros = functools.partial(jnp.zeros, dtype=pool.dtype)
        new_rows = (
            zeros((history, num_slots, channels)) if rows is not None or defer else None
        )
        prefetched = (
            None if prefetch is None else zeros((history, num_slots, prefetch[1]))
        )
        return y, pool, new_rows, prefetched
    chain = _Chain(
        rows=rows is not None,
        flush_offset=0 if flush is None else flush[1],
        flush_channels=0 if flush is None else flush[0].shape[2],
        prefetch_offset=0 if prefetch is None else prefetch[0],
        prefetch_channels=0 if prefetch is None else prefetch[1],
        defer=defer,
    )
    operands = tuple(
        a for a in (rows, None if flush is None else flush[0]) if a is not None
    )
    y, pool, extra = _short_conv(
        x,
        pool,
        taps,
        dyn_taps,
        metadata,
        chan_offset=chan_offset,
        chain=chain,
        chain_operands=operands,
        interpret=interpret,
    )
    new_rows = extra.pop(0) if chain.returns_rows else None
    prefetched = extra.pop(0) if chain.prefetch_channels else None
    return y, pool, new_rows, prefetched


def reads_pieces(
    num_tokens: int,
    channels: int,
    num_slots: int,
    kernel_size: int,
    dyn_width: int = 0,
    project_depth: int = 0,
    first_width: int = 0,
) -> bool:
    """Whether ``short_conv_read_pieces`` serves a call of ``num_tokens``
    tokens with up to ``dyn_width`` dynamic taps a token (with
    ``project_depth``, one making x from two bf16 projections of inputs that
    wide, the first ``first_width`` columns wide): one block over all
    channels (the piece rows it moves stay out of VMEM) that takes the decode
    path, which a call deferring its own rows needs."""
    block_tokens, num_token_blocks, block_channels = _blocks(
        num_tokens, channels, num_slots, kernel_size
    )
    project_bytes = 0
    if project_depth:
        if first_width <= 0 or first_width % _LANES:
            return False
        project_bytes = _project_bytes(num_tokens, project_depth, channels, 2, 2)
    return (
        num_token_blocks == 1
        and block_channels == channels
        and _takes_decode_path(
            block_tokens,
            num_token_blocks,
            block_channels,
            num_slots,
            kernel_size,
            dyn_width,
            chain_bytes=project_bytes,
        )
    )


def _project_bytes(
    num_tokens: int, depth: int, channels: int, itemsize: int, num_inputs: int
) -> int:
    """VMEM of a projecting call's inputs and weights (``itemsize`` bytes) and
    the x it makes (at most 4 bytes)."""
    rows = pl.cdiv(num_tokens, _ROWS) * _ROWS
    return (num_inputs * num_tokens + channels) * depth * itemsize + rows * channels * 4


def short_conv_read_pieces(
    x: jax.Array | None,
    pool: jax.Array,
    taps: jax.Array,
    dyn_taps: jax.Array | None,
    state_indices: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    seq_lens: jax.Array,
    *,
    chan_offset: int,
    column: jax.Array,
    piece_offsets: tuple[int, ...],
    piece_width: int,
    flush: tuple[jax.Array, tuple[jax.Array, ...]] | None = None,
    flush_rows: jax.Array | None = None,
    defer: bool = False,
    project: tuple[tuple[jax.Array, jax.Array], ...] = (),
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, list[jax.Array], jax.Array | None, jax.Array | None]:
    """``short_conv`` (one block: a decode bucket) that also reads, for each
    stream at ``piece_offsets``, the slot rows ``[K - 1, num_slots,
    piece_width]`` of its columns from ``column`` (``[1]`` int32, a multiple
    of 128) on: the carried rows of a conv run on that piece elsewhere
    (``piece_conv.PieceConv``). With ``flush`` ``(other pool, piece rows)``,
    it also writes those rows to the same columns of the other pool, and
    ``flush_rows`` ``[K - 1, num_slots, C]`` (a previous call's deferred rows
    of this stream) to the stream's channels there. With ``defer``, returns
    this stream's new rows for such a flush instead of writing them (a decode
    bucket only). With ``project`` ``((inputs [T, H], weight [H, C_i]), ...)``
    and ``x`` None, x is the concatenation of each ``inputs @ weight``, made in
    the call (a decode bucket only) as a bf16 projection of its own rounds it;
    inputs given as one array for several weights are read once.
    Returns ``(y, pool, piece rows, other pool or None, new rows or None)``."""
    rows = flush_rows
    if rows is not None and flush is None:
        raise ValueError("flush_rows go to flush's other pool.")
    chain = _Chain(
        piece_offsets=piece_offsets,
        piece_width=piece_width,
        flush_pieces=flush is not None,
        flush_offset=0 if rows is None else chan_offset,
        flush_channels=0 if rows is None else rows.shape[2],
        flush_other=rows is not None,
        defer=defer,
    )
    y, pool, extra = _short_conv(
        x,
        pool,
        taps,
        dyn_taps,
        (state_indices, query_start_loc, request_distribution, seq_lens),
        chan_offset=chan_offset,
        chain=chain,
        chain_operands=() if rows is None else (rows,),
        piece_column=column,
        flush_pieces=flush,
        project=project,
        interpret=interpret,
    )
    other = None if flush is None else jnp.transpose(extra.pop(), (1, 0, 2))
    new_rows = extra.pop(0) if defer else None
    return y, pool, extra, other, new_rows


def _write_pieces_kernel(
    column_ref, *refs, offsets: tuple[int, ...], rows_offset: int | None
):
    num_rows = rows_offset is not None
    pieces = refs[: len(offsets)]
    rows = refs[len(offsets)] if num_rows else None
    _, pool_ref, sems = refs[len(offsets) + num_rows :]
    copies = []
    for i, (offset, piece) in enumerate(zip(offsets, pieces, strict=True)):
        start = pl.multiple_of(offset + column_ref[0], _LANES)
        dst = pool_ref.at[:, :, pl.ds(start, piece.shape[2])]
        copies.append(pltpu.make_async_copy(piece, dst, sems.at[i]))
    if rows is not None:
        dst = pool_ref.at[:, :, pl.ds(rows_offset, rows.shape[2])]
        copies.append(pltpu.make_async_copy(rows, dst, sems.at[len(offsets)]))
    for copy in copies:
        copy.start()
    for copy in copies:
        copy.wait()


def write_pieces(
    pool: jax.Array,
    column: jax.Array,
    pieces: tuple[jax.Array, ...],
    offsets: tuple[int, ...],
    rows: tuple[jax.Array, int] | None = None,
    *,
    interpret: bool = False,
) -> jax.Array:
    """Writes each stream's piece rows ``[K - 1, num_slots, width]`` (the new
    carried rows of ``short_conv_read_pieces``' pieces) to the pool at the
    stream's offset plus ``column``, and ``rows`` ``(stream rows, chan
    offset)`` (a deferring ``short_conv_read_pieces``' new rows) to the
    stream's channels; ``pool`` is updated in place when the caller donates
    it."""
    pool_t = jnp.transpose(pool, (1, 0, 2))
    extra = () if rows is None else (rows[0],)
    operands = (*pieces, *extra)
    pool_t = pl.pallas_call(
        functools.partial(
            _write_pieces_kernel,
            offsets=offsets,
            rows_offset=None if rows is None else rows[1],
        ),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            *[pl.BlockSpec(memory_space=pl.ANY)] * len(operands),
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        out_shape=jax.ShapeDtypeStruct(pool_t.shape, pool_t.dtype),
        scratch_shapes=[pltpu.SemaphoreType.DMA((len(operands),))],
        input_output_aliases={1 + len(operands): 0},
        interpret=interpret,
        name="inkling2_short_conv_write_pieces",
    )(column.astype(jnp.int32).reshape(1), *operands, pool_t)
    return jnp.transpose(pool_t, (1, 0, 2))


def _short_conv(
    x: jax.Array | None,
    pool: jax.Array,
    taps: jax.Array,
    dyn_taps: jax.Array | None,
    metadata: tuple[jax.Array, ...],
    *,
    chan_offset: int,
    chain: _Chain,
    chain_operands: tuple[jax.Array, ...] = (),
    piece_column: jax.Array | None = None,
    flush_pieces: tuple[jax.Array, tuple[jax.Array, ...]] | None = None,
    project: tuple[tuple[jax.Array, jax.Array], ...] = (),
    interpret: bool,
) -> tuple[jax.Array, jax.Array, list[jax.Array]]:
    state_indices, query_start_loc, request_distribution, seq_lens = metadata
    project_bytes = 0
    # Each weight's inputs as an index into the distinct ones.
    inputs: list[jax.Array] = []
    input_of: list[int] = []
    for a, _ in project:
        if not any(a is b for b in inputs):
            inputs.append(a)
        input_of.append(next(i for i, b in enumerate(inputs) if b is a))
    weights = [w for _, w in project]
    if (x is None) == (not project):
        raise ValueError("A call takes x or its projections, not both.")
    if x is not None:
        num_tokens, channels = x.shape
        x_dtype = x.dtype
    else:
        num_tokens, depth = inputs[0].shape
        x_dtype = inputs[0].dtype
        channels = sum(w.shape[1] for w in weights)
        if any(a.shape != (num_tokens, depth) for a in inputs) or any(
            w.shape[0] != depth for w in weights
        ):
            raise ValueError(
                f"Weights {[w.shape for w in weights]} do not fit inputs "
                f"{[a.shape for a in inputs]}."
            )
        if len({a.dtype for a in (*inputs, *weights)}) > 1:
            raise ValueError("Projection inputs and weights differ in dtype.")
        if any(w.shape[1] % _LANES for w in weights[:-1]):
            raise ValueError(
                f"Projections {[w.shape for w in weights]} other than the last "
                f"need whole {_LANES}-lane tiles: x is stored in their order."
            )
        project_bytes = _project_bytes(
            num_tokens, depth, channels, x_dtype.itemsize, len(inputs)
        )
    x_shape = (num_tokens, channels)
    kernel_size = taps.shape[0]
    history = kernel_size - 1
    num_slots = pool.shape[0]
    max_num_seqs = state_indices.shape[0]
    if taps.shape != (kernel_size, channels) or pool.shape[1] != history:
        raise ValueError(
            f"Taps {taps.shape} and pool {pool.shape} do not fit x {x_shape}."
        )
    if chan_offset + channels > pool.shape[2]:
        raise ValueError(
            f"Channels [{chan_offset}, {chan_offset + channels}) exceed the pool "
            f"width {pool.shape[2]}."
        )
    if history >= _ROWS:
        raise ValueError(f"Kernel size {kernel_size} exceeds {_ROWS}.")

    num_valid, qsl, query_lens = clip_query_start_loc(
        query_start_loc, request_distribution
    )
    total_tokens = jnp.minimum(qsl[-1], num_tokens)
    seq = jnp.arange(max_num_seqs, dtype=jnp.int32)
    valid_slot = (state_indices >= 0) & (state_indices < num_slots)
    active = valid_slot & (seq < num_valid)
    use_state = active & (seq_lens > query_lens)
    keep = active & (query_lens > 0) & (qsl[1:] <= total_tokens)
    scalars = (
        qsl.astype(jnp.int32),
        jnp.where(use_state, state_indices, -1).astype(jnp.int32),
        jnp.where(keep, state_indices, -1).astype(jnp.int32),
        total_tokens.astype(jnp.int32)[None],
    )

    block_tokens, num_token_blocks, block_channels = _blocks(
        num_tokens, channels, num_slots, kernel_size
    )
    padded = num_token_blocks * block_tokens
    # Requests are in token order: those with a token in block b are
    # [first[b], end[b]).
    block_start = jnp.arange(0, padded, block_tokens, dtype=jnp.int32)[:, None]
    first = jnp.sum(qsl[None, 1:] <= block_start, axis=1, dtype=jnp.int32)
    end = jnp.sum(qsl[None, :-1] < block_start + block_tokens, axis=1, dtype=jnp.int32)
    end = jnp.minimum(end, num_valid).astype(jnp.int32)
    scalars += (first, end)
    has_halo = num_token_blocks > 1
    dyn_width = 0 if dyn_taps is None else dyn_taps.shape[1] * kernel_size
    decode_path = _takes_decode_path(
        block_tokens,
        num_token_blocks,
        block_channels,
        num_slots,
        kernel_size,
        dyn_width,
        chain_bytes=project_bytes,
    )
    if project and not decode_path:
        raise ValueError(f"A call of {num_tokens} tokens cannot project its x.")
    decode_operands = ()
    if decode_path:
        fast, *decode_operands = _decode_tables(
            scalars[1],
            scalars[2],
            query_lens,
            total_tokens,
            end[0],
            num_slots=num_slots,
            block_tokens=block_tokens,
            lanes=_table_lanes(block_channels),
            dtype=x_dtype,
        )
    else:
        fast = jnp.zeros((1,), jnp.int32)
    scalars += (fast,)
    scalar_offsets = (0, *itertools.accumulate(a.shape[0] for a in scalars[:-1]))
    scalars = jnp.concatenate(scalars)

    def pad_tokens(a: jax.Array) -> jax.Array:
        return jnp.pad(a, ((0, padded - num_tokens), (0, 0)))

    block = pl.BlockSpec((block_tokens, block_channels), lambda c, t, *_: (t, c))
    if project:
        operands = [*map(pad_tokens, inputs), *weights]
        in_specs = [block] * len(operands)
    else:
        in_specs, operands = [block], [pad_tokens(x)]
    if has_halo:
        halo_blocks = block_tokens // _ROWS
        in_specs.append(
            pl.BlockSpec(
                (_ROWS, block_channels),
                lambda c, t, *_: (jnp.maximum(t * halo_blocks - 1, 0), c),
            )
        )
        operands.append(operands[0])
    in_specs.append(
        pl.BlockSpec((kernel_size, block_channels), lambda c, t, *_: (0, c))
    )
    operands.append(taps.astype(jnp.float32))
    num_heads = head_width = 0
    if dyn_taps is not None:
        num_heads = dyn_taps.shape[1]
        if dyn_taps.shape != (num_tokens, num_heads, kernel_size) or (
            channels % num_heads
        ):
            raise ValueError(f"Bad dyn_taps {dyn_taps.shape} for x {x_shape}.")
        head_width = channels // num_heads
        if head_width % _lane_tile(block_channels) and block_channels != channels:
            raise ValueError(
                f"Dynamic taps of {num_heads} heads over {channels} channels need "
                f"whole heads per 128-lane tile or one channel block; {num_tokens} "
                f"tokens take {block_channels}-channel blocks."
            )
        dyn = pad_tokens(dyn_taps.astype(jnp.float32).reshape(num_tokens, -1))
        in_specs.append(
            pl.BlockSpec((block_tokens, dyn.shape[1]), lambda c, t, *_: (t, 0))
        )
        operands.append(dyn)
    for table in decode_operands:
        in_specs.append(pl.BlockSpec(table.shape, lambda c, t, *_: (0, 0)))
        operands.append(table)
    y_spec = block
    if num_token_blocks == 1 and block_channels == channels:
        # One block: the operands go in whole, in VMEM, so the call copies
        # nothing in or out besides the slot rows.
        in_specs = [pl.BlockSpec(memory_space=pltpu.VMEM)] * len(in_specs)
        y_spec = pl.BlockSpec(memory_space=pltpu.VMEM)
    reads_pieces_only = chain == _Chain(
        piece_offsets=chain.piece_offsets,
        piece_width=chain.piece_width,
        flush_pieces=chain.flush_pieces,
    )
    if chain.piece_offsets and y_spec is block:
        raise ValueError(f"A call of {num_tokens} tokens cannot read pieces.")
    chains = decode_path and y_spec is not block
    if chain != _Chain() and not reads_pieces_only and not chains:
        raise ValueError(f"A call of {num_tokens} tokens cannot chain.")
    # The chain's slot rows (this stream's, the previous stream's) in VMEM.
    in_specs += [pl.BlockSpec(memory_space=pltpu.VMEM)] * len(chain_operands)
    operands += chain_operands
    if flush_pieces is not None:
        in_specs += [pl.BlockSpec(memory_space=pl.ANY)] * len(flush_pieces[1])
        operands += flush_pieces[1]
    if chain.piece_offsets:
        assert piece_column is not None
        in_specs.append(pl.BlockSpec(memory_space=pltpu.VMEM))
        operands.append(
            jnp.broadcast_to(piece_column.astype(jnp.int32).reshape(1, 1), (1, _LANES))
        )
    in_specs.append(pl.BlockSpec(memory_space=pl.ANY))
    # [history, num_slots, D]: a bitcast of the pool's TPU layout.
    operands.append(jnp.transpose(pool, (1, 0, 2)))
    aliases = {len(operands): 1}
    if flush_pieces is not None:
        in_specs.append(pl.BlockSpec(memory_space=pl.ANY))
        operands.append(jnp.transpose(flush_pieces[0], (1, 0, 2)))
        other_pool_operand = len(operands)
    chain_specs, chain_shapes = [], []
    if chain.returns_rows:
        if chain.rows:
            aliases[len(operands) - len(chain_operands)] = 2
        chain_shapes.append((history, num_slots, channels))
    if chain.prefetch_channels:
        chain_shapes.append((history, num_slots, chain.prefetch_channels))
    chain_specs = [pl.BlockSpec(memory_space=pltpu.VMEM)] * len(chain_shapes)
    # Piece rows stay wherever XLA keeps them (``piece_conv.PieceConv``).
    chain_shapes += [(history, num_slots, chain.piece_width)] * len(chain.piece_offsets)
    chain_specs += [pl.BlockSpec(memory_space=pl.ANY)] * len(chain.piece_offsets)
    if flush_pieces is not None:
        aliases[other_pool_operand] = 2 + len(chain_shapes)
        chain_shapes.append(operands[other_pool_operand - 1].shape)
        chain_specs.append(pl.BlockSpec(memory_space=pl.ANY))

    num_tap_sets = 1 if dyn_taps is None else 2
    kernel = functools.partial(
        _kernel,
        kernel_size=kernel_size,
        num_slots=num_slots,
        has_halo=has_halo,
        channel_blocks=channels // block_channels,
        num_heads=num_heads,
        head_width=head_width,
        chan_offset=chan_offset,
        scale=math.sqrt(num_tap_sets * kernel_size + 1),
        decode_path=decode_path,
        scalar_offsets=scalar_offsets,
        chain=chain,
        interpret=interpret,
        project=tuple(input_of),
    )
    lane = _lane_tile(block_channels)
    num_tiles = block_channels // lane
    decode_scratch = []
    if decode_path:
        decode_scratch = [
            pltpu.VMEM((num_slots, block_channels), jnp.float32),
            pltpu.VMEM((num_slots, block_channels), x_dtype),
        ]
        if dyn_width:
            decode_scratch.append(pltpu.VMEM((num_slots, dyn_width), jnp.float32))
        if not chain.defer:
            decode_scratch.append(
                pltpu.VMEM((history, num_slots, block_channels), pool.dtype)
            )
        if project:
            decode_scratch.append(pltpu.VMEM((padded, channels), x_dtype))
    y, pool_t, *extra = pl.pallas_call(
        kernel,
        grid_spec=pl.GridSpec(
            grid=(channels // block_channels, num_token_blocks),
            in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM), *in_specs],
            out_specs=[y_spec, pl.BlockSpec(memory_space=pl.ANY), *chain_specs],
            scratch_shapes=[
                pltpu.VMEM((num_tiles, _ROWS + block_tokens, lane), jnp.float32),
                pltpu.VMEM((history, num_tiles, block_tokens, lane), jnp.float32),
                pltpu.VMEM((block_tokens, _table_lanes(block_channels)), jnp.int32),
                pltpu.VMEM((num_slots, _table_lanes(block_channels)), jnp.int32),
                # Unused when the call's new rows are an output: they stage
                # the slot rows instead.
                pltpu.VMEM(
                    (
                        history,
                        num_slots,
                        _LANES if chain.returns_rows else block_channels,
                    ),
                    pool.dtype,
                ),
                pltpu.VMEM((history * num_tiles, num_slots, lane), jnp.float32),
                pltpu.SemaphoreType.DMA((len(_dma_chunks(block_channels)),)),
                pltpu.SemaphoreType.DMA((2,)),
                *decode_scratch,
                *(
                    [
                        pltpu.SemaphoreType.DMA(
                            ((1 + chain.flush_pieces) * len(chain.piece_offsets),)
                        )
                    ]
                    if chain.piece_offsets
                    else []
                ),
                pltpu.SMEM(scalars.shape, jnp.int32),
                pltpu.SemaphoreType.DMA(()),
                pltpu.SemaphoreType.REGULAR(()),
            ],
        ),
        out_shape=[
            jax.ShapeDtypeStruct((padded, channels), x_dtype),
            jax.ShapeDtypeStruct(operands[-1].shape, pool.dtype),
            *(jax.ShapeDtypeStruct(shape, pool.dtype) for shape in chain_shapes),
        ],
        input_output_aliases=aliases,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary")
        ),
        interpret=interpret,
        name="inkling2_short_conv",
    )(scalars, *operands)
    return y[:num_tokens], jnp.transpose(pool_t, (1, 0, 2)), extra
