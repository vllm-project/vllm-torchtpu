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
"""Short-conv streams of a small step (decode), carried state included.

The streams own adjacent pool channels and share one state window per
request, so one call runs all of them (a layer's key and value convs).
Every row is computed from static shifts of ``x``; the first ``K - 1`` rows of
each request are then recomputed with its state rows, which are read from the
pool by DMA, and each kept request's new state rows are written back to the
pool by DMA (the output aliases the pool), so no XLA gather or pool update is
left around the step. A decode step (one token per request, token r of
request r) skips the row-by-row recompute: it reads each state row of all
requests at once (strided loads) and computes the step as dense vectors.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Sequence

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Rows above x in the fp32 staging buffer: one fp32 sublane tile, more than the
# K - 1 rows any shift reads (they are only read by rows recomputed later).
_HALO = 8
# What step_fits admits; the kernel's scoped limit leaves room above it for
# Mosaic's own fp32 temporaries (a few [T, C] values).
_VMEM_BUDGET_BYTES = 16 << 20
_VMEM_LIMIT_BYTES = 32 << 20


def _vmem_bytes(
    num_tokens: int,
    channels: int,
    num_seqs: int,
    state_dtype: jnp.dtype,
    weights_shape: tuple[int, ...],
) -> int:
    """VMEM of one call: double-buffered x, y and weights, the fp32 staging
    and accumulator, and the state rows of every request, read and new, each
    padded to a sublane tile."""
    itemsize = jnp.dtype(state_dtype).itemsize
    tile_rows = 8 * 4 // itemsize
    channels = -(-channels // 128) * 128
    io = 2 * (2 * num_tokens * channels * 2 + math.prod(weights_shape) * 4)
    staging = (2 * num_tokens + _HALO) * channels * 4
    state = 2 * num_seqs * tile_rows * channels * itemsize
    return io + staging + state


def step_fits(
    num_tokens: int,
    channels: int,
    num_seqs: int,
    history: int,
    state_dtype: jnp.dtype,
    weights_shape: tuple[int, ...],
) -> bool:
    """Whether ``short_conv_step`` takes these shapes: the state rows of every
    request sit in VMEM at once, so the budget bounds ``num_seqs * channels``."""
    return (
        history < _HALO
        and _vmem_bytes(num_tokens, channels, num_seqs, state_dtype, weights_shape)
        <= _VMEM_BUDGET_BYTES
    )


def _kernel(
    starts_ref,
    query_lens_ref,
    read_slots_ref,
    write_slots_ref,
    total_ref,
    *refs,
    norm: float,
    chan_offset: int,
    per_token: bool,
    num_streams: int,
):
    # Per stream an x and a weights input and a y output; the pool output
    # (after the y outputs) aliases pool_ref.
    x_refs = refs[:num_streams]
    weights_refs = refs[num_streams : 2 * num_streams]
    pool_ref = refs[2 * num_streams]
    y_refs = refs[2 * num_streams + 1 : 3 * num_streams + 1]
    ext_ref, acc_ref, old_ref, new_ref, read_sems, write_sems = refs[
        3 * num_streams + 2 :
    ]
    num_tokens = x_refs[0].shape[0]
    lanes = []  # each stream's channel slice of the concatenated streams
    for x_ref in x_refs:
        start = lanes[-1].stop if lanes else 0
        lanes.append(slice(start, start + x_ref.shape[1]))
    channels = lanes[-1].stop
    num_seqs, pool_rows, _ = old_ref.shape
    kernel_size = weights_refs[0].shape[0]
    history = kernel_size - 1
    # Rows past the state in each written window are zeroed.
    spare_rows = pool_rows - history
    spare = [jnp.zeros((spare_rows, channels), new_ref.dtype)] if spare_rows else []

    def window(slot):
        return pool_ref.at[slot, :, pl.ds(chan_offset, channels)]

    def read(r):
        slot = jnp.maximum(read_slots_ref[r], 0)
        return pltpu.make_async_copy(window(slot), old_ref.at[r], read_sems.at[r])

    def write(r):
        slot = jnp.maximum(write_slots_ref[r], 0)
        return pltpu.make_async_copy(new_ref.at[r], window(slot), write_sems.at[r])

    def start_writes():
        for r in range(num_seqs):
            pl.when(write_slots_ref[r] >= 0)(write(r).start)

    for r in range(num_seqs):
        pl.when(read_slots_ref[r] >= 0)(read(r).start)

    def weight(lag, rows):
        """fp32 weights of tap `lag` for the rows `rows` (a slice)."""
        if per_token:
            parts = [w[lag, rows] for w in weights_refs]
        else:
            parts = [w[lag : lag + 1].astype(jnp.float32) for w in weights_refs]
        return parts[0] if num_streams == 1 else jnp.concatenate(parts, axis=-1)

    ext_ref[:_HALO] = jnp.zeros((_HALO, channels), jnp.float32)
    for x_ref, lane in zip(x_refs, lanes):
        ext_ref[_HALO:, lane] = x_ref[...].astype(jnp.float32)
    token = jax.lax.broadcasted_iota(jnp.int32, (num_tokens, channels), 0)

    def store_y(acc):
        y = jnp.where(token < total_ref[0], acc / norm, 0.0)
        for y_ref, lane in zip(y_refs, lanes):
            y_ref[...] = y[:, lane].astype(y_ref.dtype)

    # A decode step (each request 0 or 1 token, token r of request r) runs
    # dense; any other step recomputes each request's first rows one by one.
    def decode_request(r, ok):
        query_len = query_lens_ref[r]
        return ok & ((query_len == 0) | ((query_len == 1) & (starts_ref[r] == r)))

    is_decode = jax.lax.fori_loop(0, num_seqs, decode_request, True)

    for r in range(num_seqs):
        pl.when(read_slots_ref[r] >= 0)(read(r).wait)

    @pl.when(is_decode)
    def _():
        rows = min(num_tokens, num_seqs)
        request = jax.lax.broadcasted_iota(jnp.int32, (num_seqs, 1), 0)
        read_slot = jnp.zeros((num_seqs, 1), jnp.int32)
        for r in range(num_seqs):
            read_slot = jnp.where(request == r, read_slots_ref[r], read_slot)
        stateful = read_slot >= 0

        def state_row(k):
            """State row k of the request of each token (zero without state)."""
            old = jnp.where(stateful, old_ref[:, k, :].astype(jnp.float32), 0.0)
            old = old[:rows]
            if rows < num_tokens:
                pad = jnp.zeros((num_tokens - rows, channels), jnp.float32)
                old = jnp.concatenate([old, pad])
            return old

        xf = ext_ref[_HALO:]
        # The new state of a one-token request: its state rows 1.. and the
        # token. Written before y is computed, so the writes overlap it.
        for k in range(history - 1):
            new_ref[:rows, k, :] = state_row(k + 1)[:rows].astype(new_ref.dtype)
        new_ref[:rows, history - 1, :] = xf[:rows].astype(new_ref.dtype)
        for k in range(history, pool_rows):
            new_ref[:rows, k, :] = jnp.zeros((rows, channels), new_ref.dtype)
        start_writes()
        acc = xf
        for lag in range(kernel_size):
            src = xf if lag == 0 else state_row(history - lag)
            acc = acc + weight(lag, slice(0, num_tokens)) * src
        store_y(acc)

    @pl.when(jnp.logical_not(is_decode))
    def _():
        acc = ext_ref[_HALO:]
        for lag in range(kernel_size):
            shifted = ext_ref[_HALO - lag : _HALO - lag + num_tokens]
            acc = acc + weight(lag, slice(0, num_tokens)) * shifted
        acc_ref[...] = acc

        def old_rows(r):
            """Request r's carried rows in fp32, zero without state."""
            old = old_ref[r].astype(jnp.float32)
            return jnp.where(read_slots_ref[r] >= 0, old, 0.0)

        # Loops over requests, not unrolled: the code of this branch is
        # loaded on every call, decode steps included.
        def heads(r, carry):
            start, query_len = starts_ref[r], query_lens_ref[r]
            for offset in range(history):
                t = start + offset

                @pl.when((offset < query_len) & (t < num_tokens))
                def _(offset=offset, t=t):
                    old = old_rows(r)
                    row = pl.ds(t, 1)
                    out = ext_ref[pl.ds(_HALO + t, 1)]
                    for lag in range(kernel_size):
                        if lag <= offset:
                            src = ext_ref[pl.ds(_HALO + t - lag, 1)]
                        else:
                            k = history - lag + offset
                            src = old[k : k + 1]
                        out = out + weight(lag, row) * src
                    acc_ref[row] = out

            return carry

        jax.lax.fori_loop(0, num_seqs, heads, 0)

        store_y(acc_ref[...])

        def new_rows(r, carry):
            @pl.when(write_slots_ref[r] >= 0)
            def _():
                start, query_len = starts_ref[r], query_lens_ref[r]
                old = old_rows(r)
                rows = []
                for k in range(history):
                    local = query_len - history + k
                    last = jnp.clip(start + local, 0, num_tokens - 1)
                    from_x = ext_ref[pl.ds(_HALO + last, 1)]
                    from_old = old[history - 1 : history]
                    for kk in range(history - 1):
                        from_old = jnp.where(
                            jnp.clip(query_len + k, 0, history - 1) == kk,
                            old[kk : kk + 1],
                            from_old,
                        )
                    rows.append(jnp.where(local >= 0, from_x, from_old))
                new_ref[r] = jnp.concatenate(
                    [jnp.concatenate(rows).astype(new_ref.dtype), *spare]
                )

            return carry

        jax.lax.fori_loop(0, num_seqs, new_rows, 0)
        start_writes()

    for r in range(num_seqs):
        pl.when(write_slots_ref[r] >= 0)(write(r).wait)


def short_conv_step(
    xs: Sequence[jax.Array],
    pool: jax.Array,
    weights: Sequence[jax.Array],
    starts: jax.Array,
    query_lens: jax.Array,
    read_slots: jax.Array,
    write_slots: jax.Array,
    total: jax.Array,
    *,
    num_tap_sets: int,
    chan_offset: int,
    interpret: bool = False,
) -> tuple[tuple[jax.Array, ...], jax.Array]:
    """``(ys, pool)`` of streams at adjacent pool channels over a whole step,
    in one tile.

    ``y_t = (x_t + sum_lag w[lag] * x_{t - lag}) / sqrt(num_tap_sets * K + 1)``
    in fp32 per stream, inputs before a request's first token taken from its
    state rows. The streams share one state window per request, so one call
    moves them all.

    Args:
      xs: per stream ``[T, C_i]``.
      pool: ``[num_slots, R, D_total]``; stream i owns the channels after
        stream i - 1's, from ``chan_offset``; the first ``K - 1`` of the R
        rows hold the state, and the kernel zeroes the rest of each window it
        writes.
      weights: per stream, taps by lag ``[K, C_i]`` (any float dtype, used in
        fp32), or fp32 per-token weights ``[K, T, C_i]``; all one kind.
      starts, query_lens: ``[S]`` int32 token range of each request.
      read_slots: ``[S]`` int32 slot of each request's state, -1 for none
        (zero state); write_slots: ``[S]`` slot that takes the request's new
        state rows, -1 for none. Distinct where non-negative.
      total: ``[1]`` int32 count of real tokens; later rows of y are 0.
    """
    num_streams = len(xs)
    num_tokens = xs[0].shape[0]
    channels = sum(x.shape[1] for x in xs)
    num_seqs = starts.shape[0]
    history = weights[0].shape[0] - 1
    per_token = weights[0].ndim == 3
    if (
        len(weights) != num_streams
        or pool.shape[1] < history
        or any(x.shape[0] != num_tokens for x in xs)
        or any(
            w.shape[0] != history + 1 or w.ndim != weights[0].ndim or w.shape[-1] != c
            for w, c in zip(weights, (x.shape[1] for x in xs))
        )
    ):
        raise ValueError(
            f"Weights {[w.shape for w in weights]} and pool {pool.shape} do not "
            f"fit xs {[x.shape for x in xs]}."
        )
    weights_shape = (*weights[0].shape[:-1], channels)
    if not step_fits(
        num_tokens, channels, num_seqs, history, pool.dtype, weights_shape
    ):
        raise ValueError(
            f"short_conv_step does not take {channels} channels of {num_tokens} "
            f"tokens with {num_seqs} requests and pool {pool.shape}; check "
            "step_fits first."
        )
    kernel = functools.partial(
        _kernel,
        norm=math.sqrt(num_tap_sets * (history + 1) + 1),
        chan_offset=chan_offset,
        per_token=per_token,
        num_streams=num_streams,
    )
    whole = lambda shape: pl.BlockSpec(shape, lambda i, *_: (0,) * len(shape))  # noqa: E731
    *ys, pool = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=5,
            grid=(1,),
            in_specs=[
                *(whole(x.shape) for x in xs),
                *(whole(w.shape) for w in weights),
                pl.BlockSpec(memory_space=pl.ANY),
            ],
            out_specs=[
                *(whole(x.shape) for x in xs),
                pl.BlockSpec(memory_space=pl.ANY),
            ],
            scratch_shapes=[
                pltpu.VMEM((_HALO + num_tokens, channels), jnp.float32),
                pltpu.VMEM((num_tokens, channels), jnp.float32),
                pltpu.VMEM((num_seqs, pool.shape[1], channels), pool.dtype),
                pltpu.VMEM((num_seqs, pool.shape[1], channels), pool.dtype),
                pltpu.SemaphoreType.DMA((num_seqs,)),
                pltpu.SemaphoreType.DMA((num_seqs,)),
            ],
        ),
        out_shape=(
            *(jax.ShapeDtypeStruct(x.shape, x.dtype) for x in xs),
            jax.ShapeDtypeStruct(pool.shape, pool.dtype),
        ),
        # The pool follows the 5 scalar-prefetch operands, the xs and weights.
        input_output_aliases={5 + 2 * num_streams: num_streams},
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
            # Each call issues one state-row DMA in and one out per request,
            # their slots in range by construction (``read_slots`` /
            # ``write_slots``), and waits on every DMA it starts under the
            # same predicate: the checks only cost scalar work (~1 us of a
            # 5 us call at 32 requests on tpu7x).
            disable_bounds_checks=True,
            disable_semaphore_checks=True,
        ),
        interpret=interpret,
    )(
        starts.astype(jnp.int32),
        query_lens.astype(jnp.int32),
        read_slots.astype(jnp.int32),
        write_slots.astype(jnp.int32),
        total.reshape(1).astype(jnp.int32),
        *xs,
        *weights,
        pool,
    )
    return tuple(ys), pool
