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

A token block is convolved as one contiguous sequence (lag ``l`` reads row
``t - l`` of the block, or of the rows before it). The at most ``K - 1`` rows
per request whose window crosses the request's start are then recomputed from
its state rows, in the reference's order of operations, and patched in.
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.layers.core.mamba_utils import clip_query_start_loc

# Rows before a token block that its lags read: one bf16 sublane tile.
_HALO = 16
# Rows patched as one f32 row group.
_GROUP = 8
# Slot rows read and written as one bf16 row group.
_SLOT_GROUP = 16
_MAX_TOKEN_BLOCK = 256
_MAX_CHANNEL_BLOCK = 1536
# Channels of one plain-pass row group: few enough to stay in vregs.
_MAX_LANE_BLOCK = 512
# Up to this many tokens a step is one block over all channels when it fits.
_SINGLE_BLOCK_TOKENS = 64
# VMEM the blocks and scratch of one call may take: half the default scoped
# limit, leaving the rest to the pipeline's own buffers.
_VMEM_BUDGET_BYTES = 16 * 1024 * 1024


def _lane_divisors(channels: int, limit: int) -> list[int]:
    """Multiples of 128 up to ``limit`` that divide ``channels``, largest
    first; ``[channels]`` for a width that is not a multiple of 128."""
    if channels % 128:
        return [channels]
    return [b for b in range(min(limit, channels), 0, -128) if channels % b == 0]


def _vmem_bytes(
    block_tokens: int, block_channels: int, num_slots: int, kernel_size: int
) -> int:
    """VMEM of one call: double-buffered x, halo and y blocks (bf16), the f32
    rows and outputs, and the slot rows twice (bf16)."""
    rows = 2 * (2 * block_tokens + _HALO) * 2 + (_HALO + 2 * block_tokens) * 4
    slot_rows = 2 * pl.cdiv(num_slots, _SLOT_GROUP) * _SLOT_GROUP
    return block_channels * (rows + (kernel_size - 1) * slot_rows * 2)


def _channel_block(
    block_tokens: int, channels: int, num_slots: int, kernel_size: int
) -> int:
    limit = channels if block_tokens <= _SINGLE_BLOCK_TOKENS else _MAX_CHANNEL_BLOCK
    for block in _lane_divisors(channels, limit):
        if _vmem_bytes(block_tokens, block, num_slots, kernel_size) <= (
            _VMEM_BUDGET_BYTES
        ):
            return block
    raise ValueError(
        f"No channel block of {channels} channels fits {_VMEM_BUDGET_BYTES} bytes "
        f"of VMEM at {block_tokens} tokens and {num_slots} state slots; lower "
        "--max-num-seqs."
    )


def _branch(pred: jax.Array, body) -> None:
    """``body()`` under ``pred`` as a real branch: LLO if-converts a
    ``pl.when`` inside a loop and issues its body on every iteration."""
    jax.lax.fori_loop(0, pred.astype(jnp.int32), lambda _, c: (body(), c)[1], 0)


def _row(rows: jax.Array, i: jax.Array) -> jax.Array:
    """Row ``i`` (traced) of ``rows`` as ``[1, width]``, bits unchanged."""
    n = rows.shape[0]
    return pltpu.roll(rows, (n - i) % n, 0)[:1]


def _kernel(
    qsl_ref,
    read_slot_ref,
    write_slot_ref,
    counts_ref,
    *refs,
    kernel_size: int,
    num_slots: int,
    has_halo: bool,
    num_heads: int,
    chan_offset: int,
    scale: float,
):
    history = kernel_size - 1
    refs = list(refs)
    x_ref = refs.pop(0)
    halo_ref = refs.pop(0) if has_halo else None
    taps_ref = refs.pop(0)
    dyn_ref = refs.pop(0) if num_heads else None
    _, y_ref, pool_ref, x_ext, out, staged, slots, sem = refs
    block_tokens, block_channels = y_ref.shape
    ti = pl.program_id(1)
    blk_start = ti * block_tokens
    blk_end = blk_start + block_tokens
    channel_start = chan_offset + pl.program_id(0) * block_channels
    if block_channels % 128 == 0 and chan_offset % 128 == 0:
        channel_start = pl.multiple_of(channel_start, 128)
    total_tokens, num_valid = counts_ref[0], counts_ref[1]

    # slots[k, s] = row k of slot s, for this call's channels; padded to whole
    # row groups, as a DMA cannot target part of a tile.
    pool_copy = pltpu.make_async_copy(
        pool_ref.at[:, :, pl.ds(channel_start, block_channels)], staged, sem
    )

    @pl.when(ti == 0)
    def _():
        pool_copy.start()

    def dyn_plane(dyn: jax.Array, lag: int, lanes: int, width: int) -> jax.Array:
        """Per-token taps of lag ``lag`` on channels ``[lanes, lanes + width)``
        of the block, ``[rows, width]`` f32."""
        head_width = block_channels // num_heads
        parts = []
        for h in range(lanes // head_width, (lanes + width - 1) // head_width + 1):
            lo, hi = (
                max(lanes, h * head_width),
                min(lanes + width, (h + 1) * head_width),
            )
            col = dyn[:, h * kernel_size + lag : h * kernel_size + lag + 1]
            parts.append(jnp.broadcast_to(col, (dyn.shape[0], hi - lo)))
        return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=1)

    def tap_plane(lag: int, dyn: jax.Array | None, rows: int) -> jax.Array:
        """f32 weights of lag ``lag`` for ``rows`` tokens, all channels."""
        tap = jnp.broadcast_to(taps_ref[pl.ds(lag, 1), :], (rows, block_channels))
        if dyn is None:
            return tap
        return tap + dyn_plane(dyn, lag, 0, block_channels)

    # x_ext[_HALO + q] holds row q of the block (f32). Rows that read the halo
    # across a request start are recomputed below.
    if halo_ref is None:
        x_ext[pl.ds(0, _HALO), :] = jnp.zeros((_HALO, block_channels), jnp.float32)
    else:
        halo = halo_ref[...].astype(jnp.float32)
        x_ext[pl.ds(0, _HALO), :] = jnp.where(ti > 0, halo, 0.0)

    lane_block = _lane_divisors(block_channels, _MAX_LANE_BLOCK)[0]

    def convolve_lanes(lanes: int) -> None:
        """The block's channels ``[lanes, lanes + lane_block)``, 8 rows at a
        time, every row as if its request started before the block."""
        cols = pl.ds(lanes, lane_block)
        taps = [
            jnp.broadcast_to(taps_ref[pl.ds(lag, 1), cols], (_GROUP, lane_block))
            for lag in range(kernel_size)
        ]

        @pl.loop(0, block_tokens // _GROUP)
        def _(i):
            q = pl.multiple_of(i * _GROUP, _GROUP)
            x8 = x_ref[pl.ds(q, _GROUP), cols].astype(jnp.float32)
            x_ext[pl.ds(q + _HALO, _GROUP), cols] = x8
            prev = x_ext[pl.ds(q + _HALO - _GROUP, _GROUP), cols]
            rows16 = jnp.concatenate([prev, x8])
            dyn8 = None if dyn_ref is None else dyn_ref[pl.ds(q, _GROUP), :]
            acc = x8
            for lag in range(kernel_size):
                src = x8 if lag == 0 else pltpu.roll(rows16, lag, 0)[_GROUP:]
                w = taps[lag]
                if dyn8 is not None:
                    w = w + dyn_plane(dyn8, lag, lanes, lane_block)
                acc = acc + w * src
            token = blk_start + q + jax.lax.broadcasted_iota(jnp.int32, acc.shape, 0)
            out[pl.ds(q, _GROUP), cols] = jnp.where(
                token < total_tokens, acc / scale, 0.0
            )

    for lanes in range(0, block_channels, lane_block):
        convolve_lanes(lanes)

    @pl.when(ti == 0)
    def _():
        pool_copy.wait()
        slots[:, pl.ds(0, num_slots), :] = staged[...]

    def bounds(r):
        start = qsl_ref[r]
        return start, qsl_ref[r + 1] - start

    def in_block(p):
        return (p >= blk_start) & (p < blk_end)

    def slot_group(slot):
        g = pl.multiple_of((slot // _SLOT_GROUP) * _SLOT_GROUP, _SLOT_GROUP)
        return pl.ds(g, _SLOT_GROUP), slot - g

    def state_rows(r) -> list[jax.Array]:
        """The request's carried inputs, oldest first, as ``[1, channels]``
        f32 rows; zero when it carries none."""
        slot = read_slot_ref[r]
        group, i = slot_group(jnp.maximum(slot, 0))
        rows = []
        for k in range(history):
            row = _row(slots[k, group, :], i).astype(jnp.float32)
            rows.append(jnp.where(slot >= 0, row, 0.0))
        return rows

    def group_rows(q):
        """``(g, rows)``: g = the 8-row group of block row q, rows = block rows
        ``[g - 8, g + 8)``."""
        g = pl.multiple_of((q // _GROUP) * _GROUP, _GROUP)
        start = pl.multiple_of(g + _HALO - _GROUP, _GROUP)
        return g, x_ext[pl.ds(start, 2 * _GROUP), :]

    def patch_row(r, j: int):
        start, _ = bounds(r)
        q = start + j - blk_start
        g, rows16 = group_rows(q)
        state = state_rows(r)
        dyn8 = None if dyn_ref is None else dyn_ref[pl.ds(g, _GROUP), :]
        x8 = rows16[_GROUP:]
        acc8 = x8
        for lag in range(kernel_size):
            if lag == 0:
                src = x8
            elif lag <= j:
                src = pltpu.roll(rows16, lag, 0)[_GROUP:]
            else:
                src = jnp.broadcast_to(state[history - lag + j], acc8.shape)
            acc8 = acc8 + tap_plane(lag, dyn8, _GROUP) * src
        sel = jax.lax.broadcasted_iota(jnp.int32, acc8.shape, 0) == q - g
        rows = pl.ds(g, _GROUP)
        out[rows, :] = jnp.where(sel, acc8 / scale, out[rows, :])

    @pl.loop(0, num_valid)
    def _(r):
        start, length = bounds(r)
        for j in range(history):
            _branch(
                (j < length) & in_block(start + j),
                functools.partial(patch_row, r, j),
            )

    def store_state(r):
        """Writes the last ``history`` inputs of [carried inputs, this step's
        inputs] to the request's slot."""
        start, length = bounds(r)
        last = start + length - 1 - blk_start
        g, rows16 = group_rows(last)
        state = state_rows(r)
        group, i = slot_group(write_slot_ref[r])
        for k in range(history):
            # Row k is input last - history + 1 + k of the request when that
            # exists, else carried row length + k.
            row = _row(rows16, last - g + _GROUP - history + 1 + k)
            for n in range(1, history - k):
                row = jnp.where(length == n, state[n + k], row)
            current = slots[k, group, :]
            sel = jax.lax.broadcasted_iota(jnp.int32, current.shape, 0) == i
            slots[k, group, :] = jnp.where(
                sel, jnp.broadcast_to(row.astype(current.dtype), current.shape), current
            )

    @pl.loop(0, num_valid)
    def _(r):
        start, length = bounds(r)
        writes = (write_slot_ref[r] >= 0) & (length > 0)
        _branch(
            writes & in_block(start + length - 1), functools.partial(store_state, r)
        )

    @pl.when(ti == pl.num_programs(1) - 1)
    def _():
        staged[...] = slots[:, pl.ds(0, num_slots), :]
        copy = pltpu.make_async_copy(
            staged, pool_ref.at[:, :, pl.ds(channel_start, block_channels)], sem
        )
        copy.start()
        copy.wait()

    y_ref[...] = out[...].astype(y_ref.dtype)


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
    num_tokens, channels = x.shape
    kernel_size = taps.shape[0]
    history = kernel_size - 1
    num_slots = pool.shape[0]
    max_num_seqs = state_indices.shape[0]
    if taps.shape != (kernel_size, channels) or pool.shape[1] != history:
        raise ValueError(
            f"Taps {taps.shape} and pool {pool.shape} do not fit x {x.shape}."
        )
    if chan_offset + channels > pool.shape[2]:
        raise ValueError(
            f"Channels [{chan_offset}, {chan_offset + channels}) exceed the pool "
            f"width {pool.shape[2]}."
        )
    if history >= _GROUP:
        raise ValueError(f"Kernel size {kernel_size} exceeds {_GROUP}.")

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
        jnp.stack([total_tokens, num_valid]).astype(jnp.int32),
    )

    block_tokens = min(pl.cdiv(num_tokens, _HALO) * _HALO, _MAX_TOKEN_BLOCK)
    padded = pl.cdiv(num_tokens, block_tokens) * block_tokens
    block_channels = _channel_block(block_tokens, channels, num_slots, kernel_size)
    num_token_blocks = padded // block_tokens
    has_halo = num_token_blocks > 1

    def pad_tokens(a: jax.Array) -> jax.Array:
        return jnp.pad(a, ((0, padded - num_tokens), (0, 0)))

    block = pl.BlockSpec((block_tokens, block_channels), lambda c, t, *_: (t, c))
    in_specs, operands = [block], [pad_tokens(x)]
    if has_halo:
        halo_blocks = block_tokens // _HALO
        in_specs.append(
            pl.BlockSpec(
                (_HALO, block_channels),
                lambda c, t, *_: (jnp.maximum(t * halo_blocks - 1, 0), c),
            )
        )
        operands.append(operands[0])
    in_specs.append(
        pl.BlockSpec((kernel_size, block_channels), lambda c, t, *_: (0, c))
    )
    operands.append(taps.astype(jnp.float32))
    num_heads = 0
    if dyn_taps is not None:
        num_heads = dyn_taps.shape[1]
        if dyn_taps.shape != (num_tokens, num_heads, kernel_size) or (
            channels % num_heads
        ):
            raise ValueError(f"Bad dyn_taps {dyn_taps.shape} for x {x.shape}.")
        if block_channels != channels:
            raise ValueError(
                f"Dynamic taps need one channel block; {channels} channels "
                f"at {num_tokens} tokens take {block_channels}."
            )
        dyn = pad_tokens(dyn_taps.astype(jnp.float32).reshape(num_tokens, -1))
        in_specs.append(
            pl.BlockSpec((block_tokens, dyn.shape[1]), lambda c, t, *_: (t, 0))
        )
        operands.append(dyn)
    in_specs.append(pl.BlockSpec(memory_space=pl.ANY))
    # [history, num_slots, D]: a bitcast of the pool's TPU layout.
    operands.append(jnp.transpose(pool, (1, 0, 2)))

    num_tap_sets = 1 if dyn_taps is None else 2
    kernel = functools.partial(
        _kernel,
        kernel_size=kernel_size,
        num_slots=num_slots,
        has_halo=has_halo,
        num_heads=num_heads,
        chan_offset=chan_offset,
        scale=math.sqrt(num_tap_sets * kernel_size + 1),
    )
    slot_rows = pl.cdiv(num_slots, _SLOT_GROUP) * _SLOT_GROUP
    y, pool_t = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(scalars),
            grid=(channels // block_channels, num_token_blocks),
            in_specs=in_specs,
            out_specs=[block, pl.BlockSpec(memory_space=pl.ANY)],
            scratch_shapes=[
                pltpu.VMEM((_HALO + block_tokens, block_channels), jnp.float32),
                pltpu.VMEM((block_tokens, block_channels), jnp.float32),
                pltpu.VMEM((history, num_slots, block_channels), pool.dtype),
                pltpu.VMEM((history, slot_rows, block_channels), pool.dtype),
                pltpu.SemaphoreType.DMA,
            ],
        ),
        out_shape=[
            jax.ShapeDtypeStruct((padded, channels), x.dtype),
            jax.ShapeDtypeStruct(operands[-1].shape, pool.dtype),
        ],
        input_output_aliases={len(scalars) + len(operands) - 1: 1},
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary")
        ),
        interpret=interpret,
        name="inkling2_short_conv",
    )(*scalars, *operands)
    return y[:num_tokens], jnp.transpose(pool_t, (1, 0, 2))
