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
"""Short-conv streams of a small step whose state windows one call reads.

A layer visit's streams share one state window per request (``[4, D]`` of a
bf16 pool: rows 0..2 the carried inputs, row 3 spare). The visit's first call
(its key and value convs, ``read_windows=True``) reads every request's whole
window by DMA as its two 32-bit row pairs (rows (0, 1) and (2, 3)) and emits
them per token as two ``[T, D]`` uint32 "planes" (token ``t`` carries the
window of its request when ``t`` is among the request's first ``K - 1``
tokens, zeros elsewhere). The visit's later calls (attention-output and
MoE-output convs) take their channels of those planes with two dense DMAs
instead of one DMA per request. Each call writes its own channels of the new
windows, as row pairs.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Rows above x in the fp32 staging buffer (see short_conv_step).
_HALO = 8
_LOW_HALF = np.uint32(0xFFFF)
_HIGH_HALF = np.uint32(0xFFFF0000)
_VMEM_BUDGET_BYTES = 16 << 20
_VMEM_LIMIT_BYTES = 32 << 20


def _low_half(words: jax.Array) -> jax.Array:
    """fp32 values of the bf16 rows in the low halves of ``words``."""
    return jax.lax.bitcast_convert_type(words << 16, jnp.float32)


def _high_half(words: jax.Array) -> jax.Array:
    return jax.lax.bitcast_convert_type(words & _HIGH_HALF, jnp.float32)


def _bits16(values: jax.Array) -> jax.Array:
    """The bf16 bit patterns (uint32) of fp32 ``values`` exact in bf16."""
    return jax.lax.bitcast_convert_type(values, jnp.uint32) >> 16


def planes_fit(max_tokens: int, width: int, channels: int, num_seqs: int) -> bool:
    """Whether ``short_conv_planes_step`` takes steps of up to ``max_tokens``
    tokens on a pool of ``width`` channels, ``channels`` the widest call's
    streams: the read windows and the emitted planes (double-buffered) of the
    first call, and any call's io, fp32 staging and per-token and new
    windows."""
    windows = 2 * num_seqs * width * 4 + 2 * 2 * max_tokens * width * 4
    io = 2 * (2 * max_tokens * channels * 2 + 4 * max_tokens * channels * 4)
    staging = (2 * max_tokens + _HALO) * channels * 4
    own = 2 * (max_tokens + num_seqs) * channels * 4
    return windows + io + staging + own <= _VMEM_BUDGET_BYTES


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
    read_windows: bool,
):
    refs = list(refs)
    x_refs = [refs.pop(0) for _ in range(num_streams)]
    weights_refs = [refs.pop(0) for _ in range(num_streams)]
    planes_in = None if read_windows else (refs.pop(0), refs.pop(0))
    pool_ref = refs.pop(0)
    y_refs = [refs.pop(0) for _ in range(num_streams)]
    planes_out = (refs.pop(0), refs.pop(0)) if read_windows else None
    refs.pop(0)  # The pool output aliases pool_ref.
    ext_ref, acc_ref, tok_ref, new_ref, read_sems, write_sems = refs[:6]
    windows_ref = refs[6] if read_windows else None

    num_tokens = x_refs[0].shape[0]
    num_seqs = new_ref.shape[1]
    lanes = []
    for x_ref in x_refs:
        start = lanes[-1].stop if lanes else 0
        lanes.append(slice(start, start + x_ref.shape[1]))
    channels = lanes[-1].stop
    kernel_size = weights_refs[0].shape[0]
    history = kernel_size - 1
    pool_words = pool_ref.bitcast(jnp.uint32)  # [slots, 2, D]: row pairs
    own = pl.ds(chan_offset, channels)

    def window_copies(r, *, reading):
        """The two DMAs of request r's row pairs: its whole window into
        ``windows_ref`` (reading), or its new rows of the own channels."""
        if reading:
            slot = jnp.maximum(read_slots_ref[r], 0)
            return [
                pltpu.make_async_copy(
                    pool_words.at[slot, pl.ds(pair, 1)],
                    windows_ref.at[pair, pl.ds(r, 1)],
                    read_sems.at[r],
                )
                for pair in range(2)
            ]
        slot = jnp.maximum(write_slots_ref[r], 0)
        return [
            pltpu.make_async_copy(
                new_ref.at[pair, pl.ds(r, 1)],
                pool_words.at[slot, pl.ds(pair, 1), own],
                write_sems.at[r],
            )
            for pair in range(2)
        ]

    def for_requests(slots_ref, reading, method):
        for r in range(num_seqs):

            @pl.when(slots_ref[r] >= 0)
            def _(r=r):
                for copy in window_copies(r, reading=reading):
                    getattr(copy, method)()

    if read_windows:
        for_requests(read_slots_ref, True, "start")
    else:
        plane_copies = [
            pltpu.make_async_copy(
                planes_in[p].at[:, own], tok_ref.at[p], read_sems.at[p]
            )
            for p in range(2)
        ]
        for copy in plane_copies:
            copy.start()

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

    def decode_request(r, ok):
        query_len = query_lens_ref[r]
        return ok & ((query_len == 0) | ((query_len == 1) & (starts_ref[r] == r)))

    is_decode = jax.lax.fori_loop(0, num_seqs, decode_request, True)
    rows = min(num_tokens, num_seqs)

    def stateful_rows():
        """Whether each of the first `rows` requests carries state, [rows, 1]."""
        request = jax.lax.broadcasted_iota(jnp.int32, (rows, 1), 0)
        read_slot = jnp.zeros((rows, 1), jnp.int32)
        for r in range(rows):
            read_slot = jnp.where(request == r, read_slots_ref[r], read_slot)
        return read_slot >= 0

    if read_windows:
        for_requests(read_slots_ref, True, "wait")

        # The planes per token: in a decode step token r is request r.
        @pl.when(is_decode)
        def _():
            stateful = stateful_rows()
            for p, out_ref in enumerate(planes_out):
                words = jnp.where(stateful, windows_ref[p, :rows], 0)
                out_ref[:rows] = words
                if rows < num_tokens:
                    pad = jnp.zeros((num_tokens - rows, out_ref.shape[1]), jnp.uint32)
                    out_ref[rows:] = pad

        @pl.when(jnp.logical_not(is_decode))
        def _():
            for out_ref in planes_out:
                out_ref[...] = jnp.zeros(out_ref.shape, jnp.uint32)

            def heads(r, carry):
                start, query_len = starts_ref[r], query_lens_ref[r]
                stateful = read_slots_ref[r] >= 0
                for offset in range(history):
                    t = start + offset

                    @pl.when(stateful & (offset < query_len) & (t < num_tokens))
                    def _(t=t):
                        for p, out_ref in enumerate(planes_out):
                            out_ref[pl.ds(t, 1)] = windows_ref[p, pl.ds(r, 1)]

                return carry

            jax.lax.fori_loop(0, num_seqs, heads, 0)

        for p, out_ref in enumerate(planes_out):
            tok_ref[p] = out_ref[:, own]
    else:
        for copy in plane_copies:
            copy.wait()

    def state_rows(even, odd):
        """Carried rows 0..2 (fp32) from a window's row pairs."""
        return [_low_half(even), _high_half(even), _low_half(odd)]

    def write_new(r_rows, even, odd, xf_rows):
        """New windows of one-token requests: rows 1, 2 of the old window,
        then the token (and a zero spare row)."""
        new_ref[0, r_rows] = (odd << 16) | (even >> 16)
        new_ref[1, r_rows] = _bits16(xf_rows)

    @pl.when(is_decode)
    def _():
        stateful = stateful_rows()
        even = jnp.where(stateful, tok_ref[0, :rows], 0)
        odd = jnp.where(stateful, tok_ref[1, :rows], 0)
        xf = ext_ref[_HALO:]
        # The new windows first, so their writes overlap the conv.
        write_new(slice(0, rows), even, odd, xf[:rows])
        for_requests(write_slots_ref, False, "start")
        old = state_rows(even, odd)

        def state_row(k):
            row = old[k]
            if rows < num_tokens:
                pad = jnp.zeros((num_tokens - rows, channels), jnp.float32)
                row = jnp.concatenate([row, pad])
            return row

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

        def old_words(r):
            """Request r's window as 16-bit rows 0..2 (uint32), zero without
            state; its planes ride on its first token."""
            head = pl.ds(jnp.clip(starts_ref[r], 0, num_tokens - 1), 1)
            stateful = read_slots_ref[r] >= 0
            even = jnp.where(stateful, tok_ref[0, head], 0)
            odd = jnp.where(stateful, tok_ref[1, head], 0)
            return [even & _LOW_HALF, even >> 16, odd & _LOW_HALF]

        def heads(r, carry):
            start, query_len = starts_ref[r], query_lens_ref[r]
            for offset in range(history):
                t = start + offset

                @pl.when((offset < query_len) & (t < num_tokens))
                def _(offset=offset, t=t):
                    old = [_low_half(w) for w in old_words(r)]
                    row = pl.ds(t, 1)
                    out = ext_ref[pl.ds(_HALO + t, 1)]
                    for lag in range(kernel_size):
                        if lag <= offset:
                            src = ext_ref[pl.ds(_HALO + t - lag, 1)]
                        else:
                            src = old[history - lag + offset]
                        out = out + weight(lag, row) * src
                    acc_ref[row] = out

            return carry

        jax.lax.fori_loop(0, num_seqs, heads, 0)
        store_y(acc_ref[...])

        def new_rows(r, carry):
            @pl.when(write_slots_ref[r] >= 0)
            def _():
                start, query_len = starts_ref[r], query_lens_ref[r]
                old = old_words(r)
                rows = []
                for k in range(history):
                    local = query_len - history + k
                    last = jnp.clip(start + local, 0, num_tokens - 1)
                    from_x = _bits16(ext_ref[pl.ds(_HALO + last, 1)])
                    from_old = old[history - 1]
                    for kk in range(history - 1):
                        from_old = jnp.where(
                            jnp.clip(query_len + k, 0, history - 1) == kk,
                            old[kk],
                            from_old,
                        )
                    rows.append(jnp.where(local >= 0, from_x, from_old))
                new_ref[0, pl.ds(r, 1)] = (rows[1] << 16) | rows[0]
                new_ref[1, pl.ds(r, 1)] = rows[2]

            return carry

        jax.lax.fori_loop(0, num_seqs, new_rows, 0)
        for_requests(write_slots_ref, False, "start")

    for_requests(write_slots_ref, False, "wait")


def short_conv_planes_step(
    xs: Sequence[jax.Array],
    pool: jax.Array,
    weights: Sequence[jax.Array],
    planes: tuple[jax.Array, jax.Array] | None,
    starts: jax.Array,
    query_lens: jax.Array,
    read_slots: jax.Array,
    write_slots: jax.Array,
    total: jax.Array,
    *,
    num_tap_sets: int,
    chan_offset: int,
    interpret: bool = False,
) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, jax.Array] | None, jax.Array]:
    """``(ys, planes, pool)`` of streams at adjacent pool channels over a
    small step, as ``short_conv_step`` computes them.

    With ``planes`` None the call reads every request's whole window and
    returns its planes (two ``[T, D]`` uint32 arrays); else it takes its
    channels of ``planes`` (from the visit's first call, same step) and
    returns None for them.

    Args:
      xs: per stream ``[T, C_i]``.
      pool: ``[num_slots, 4, D]`` bf16: rows 0..2 of a window hold the state
        (``K == 4``), row 3 is spare; stream i owns the channels after stream
        i - 1's, from ``chan_offset``.
      weights: per stream taps by lag ``[K, C_i]`` or fp32 per-token weights
        ``[K, T, C_i]``; all one kind.
      starts, query_lens, read_slots, write_slots: ``[S]`` int32, as
        ``short_conv_step`` takes them.
      total: ``[1]`` int32 count of real tokens; later rows of y are 0.
    """
    num_streams = len(xs)
    num_tokens = xs[0].shape[0]
    channels = sum(x.shape[1] for x in xs)
    num_slots, pool_rows, width = pool.shape
    num_seqs = starts.shape[0]
    if (
        pool.dtype != jnp.bfloat16
        or pool_rows != 4
        or weights[0].shape[0] != 4
        or chan_offset + channels > width
        or not planes_fit(num_tokens, width, channels, num_seqs)
    ):
        raise ValueError(
            f"short_conv_planes_step does not take pool {pool.shape} {pool.dtype}, "
            f"weights {weights[0].shape} and {channels} channels from {chan_offset} "
            f"of {num_tokens} tokens with {num_seqs} requests."
        )
    read_windows = planes is None
    kernel = functools.partial(
        _kernel,
        norm=math.sqrt(num_tap_sets * 4 + 1),
        chan_offset=chan_offset,
        per_token=weights[0].ndim == 3,
        num_streams=num_streams,
        read_windows=read_windows,
    )
    whole = lambda shape: pl.BlockSpec(shape, lambda i, *_: (0,) * len(shape))  # noqa: E731
    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    plane = jax.ShapeDtypeStruct((num_tokens, width), jnp.uint32)
    operands = [*xs, *weights, *(() if read_windows else planes), pool]
    in_specs = [*(whole(a.shape) for a in (*xs, *weights))]
    in_specs += [any_spec] * (1 if read_windows else 3)
    out_specs = [*(whole(x.shape) for x in xs)]
    out_shape = [jax.ShapeDtypeStruct(x.shape, x.dtype) for x in xs]
    if read_windows:
        out_specs += [whole(plane.shape)] * 2
        out_shape += [plane, plane]
    out_specs.append(any_spec)
    out_shape.append(jax.ShapeDtypeStruct(pool.shape, pool.dtype))
    scratch = [
        pltpu.VMEM((_HALO + num_tokens, channels), jnp.float32),
        pltpu.VMEM((num_tokens, channels), jnp.float32),
        pltpu.VMEM((2, num_tokens, channels), jnp.uint32),
        pltpu.VMEM((2, num_seqs, channels), jnp.uint32),
        # A later call's two plane copies use the first two read semaphores.
        pltpu.SemaphoreType.DMA((max(num_seqs, 2),)),
        pltpu.SemaphoreType.DMA((num_seqs,)),
    ]
    if read_windows:
        scratch.append(pltpu.VMEM((2, num_seqs, width), jnp.uint32))
    outs = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=5,
            grid=(1,),
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=scratch,
        ),
        out_shape=out_shape,
        # The pool, the last operand after the 5 scalar-prefetch arrays, is
        # the last output.
        input_output_aliases={5 + len(operands) - 1: len(out_shape) - 1},
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
            # Every state DMA goes to a slot in range by construction and is
            # waited on under the predicate that started it.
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
        *operands,
    )
    ys = tuple(outs[:num_streams])
    new_planes = tuple(outs[num_streams : num_streams + 2]) if read_windows else None
    return ys, new_planes, outs[-1]
