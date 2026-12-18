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
"""A small step's short-conv streams of one layer visit, one pool read and
one pool write per visit.

A visit's streams share one state window per request (``[4, D]`` of a bf16
pool: rows 0..2 the carried inputs, row 3 spare), and the visit runs them in
three calls:

* ``planes_read_step`` (the key and value convs) reads every request's whole
  window by DMA as its two 32-bit row pairs (rows (0, 1) and (2, 3)) and
  emits them per token as two ``[T, D]`` uint32 "planes" (token ``t`` carries
  the window of its request when ``t`` is among the request's first
  ``K - 1`` tokens, zeros elsewhere). It returns its streams' new windows
  instead of writing them.
* ``planes_conv_step`` (the attention-output conv) takes its channels of the
  planes with two dense DMAs and does not touch the pool.
* ``planes_write_step`` (the MoE-output conv, the visit's last) builds every
  stream's new window, from the rows the first call returned, the
  attention-output conv's input and its own, and writes each request's
  window with two DMAs (one per row pair).

Every call takes the step's request scalars as one packed int32 table
(``scalar_table``, built once per visit).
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
_LANE = 128
# Lanes per piece of the non-decode code's lane loops.
_PIECE_LANES = 2 * _LANE

_READ, _CONV, _WRITE = "read", "conv", "write"


def _low_half(words: jax.Array) -> jax.Array:
    """fp32 values of the bf16 rows in the low halves of ``words``."""
    return jax.lax.bitcast_convert_type(words << 16, jnp.float32)


def _high_half(words: jax.Array) -> jax.Array:
    return jax.lax.bitcast_convert_type(words & _HIGH_HALF, jnp.float32)


def _bits16(values: jax.Array) -> jax.Array:
    """The bf16 bit patterns (uint32) of fp32 ``values`` exact in bf16."""
    return jax.lax.bitcast_convert_type(values, jnp.uint32) >> 16


def planes_fit(max_tokens: int, width: int, num_seqs: int) -> bool:
    """Whether the planes calls take steps of up to ``max_tokens`` tokens on
    a pool of ``width`` channels, bounding every call by its widest case: the
    read windows, the planes, the new windows (and the rows handed on), the
    fp32 staging and per-token words, and the bf16 x and y blocks."""
    windows = 2 * num_seqs * width * 4
    planes = 2 * max_tokens * width * 4
    staging = (2 * max_tokens + _HALO) * width * 4 + 2 * max_tokens * width * 4
    io = 2 * max_tokens * width * 2
    return 2 * windows + planes + staging + io <= _VMEM_BUDGET_BYTES


def scalar_table(
    starts: jax.Array,
    query_lens: jax.Array,
    read_slots: jax.Array,
    write_slots: jax.Array,
    total: jax.Array,
) -> jax.Array:
    """The calls' request scalars as one int32 ``[8 S]`` table: the
    ``[S]`` starts, query lengths, read and write slots (as
    ``short_conv_step`` takes them), the real token count, and whether the
    step is a decode step (every request one token, token r of request r)."""
    num_seqs = starts.shape[0]
    seq = jnp.arange(num_seqs, dtype=jnp.int32)
    one_token = (query_lens == 0) | ((query_lens == 1) & (starts == seq))
    table = jnp.concatenate(
        [
            starts.astype(jnp.int32),
            query_lens.astype(jnp.int32),
            read_slots.astype(jnp.int32),
            write_slots.astype(jnp.int32),
            total.reshape(1).astype(jnp.int32),
            jnp.all(one_token).astype(jnp.int32).reshape(1),
        ]
    )
    # Padded to 8 S entries: with the unpadded 4 S + 2 the decode program's
    # gate-up gmm_v2 measured ~6 us/call slower (same HLO); padded, 0.7.
    return jnp.pad(table, (0, 8 * num_seqs - table.shape[0]))


class _Table:
    """``scalar_table``'s fields, read from its SMEM copy."""

    def __init__(self, ref, num_seqs: int):
        self.ref, self.num_seqs = ref, num_seqs

    def _field(self, i: int, r):
        return self.ref[i * self.num_seqs + r]

    def start(self, r):
        return self._field(0, r)

    def query_len(self, r):
        return self._field(1, r)

    def read_slot(self, r):
        return self._field(2, r)

    def write_slot(self, r):
        return self._field(3, r)

    def total(self):
        return self.ref[4 * self.num_seqs]

    def is_decode(self):
        return self.ref[4 * self.num_seqs + 1] != 0


def _kernel(
    table_ref,
    *refs,
    role: str,
    norm: float,
    per_token: bool,
    num_streams: int,
    num_seqs: int,
    chan_offset: int,
    carried_channels: int,
    kv_channels: int,
):
    """``role`` picks the call (module docstring). In the write call the
    staged channels are the carried stream's (the attention output) and then
    the call's own; its new windows hold the first call's rows, then the
    staged channels' rows."""
    refs = list(refs)
    x_refs = [refs.pop(0) for _ in range(num_streams)]
    weights_refs = [refs.pop(0) for _ in range(num_streams)]
    carried_x_ref = refs.pop(0) if role == _WRITE else None
    kv_rows_ref = refs.pop(0) if role == _WRITE else None
    planes_in = None if role == _READ else (refs.pop(0), refs.pop(0))
    pool_ref = None if role == _CONV else refs.pop(0)
    y_refs = [refs.pop(0) for _ in range(num_streams)]
    planes_out = (refs.pop(0), refs.pop(0)) if role == _READ else None
    rows_out = refs.pop(0) if role == _READ else None
    if role != _CONV:
        refs.pop(0)  # The pool output aliases pool_ref.
    ext_ref, acc_ref, tok_ref, sems = refs[:4]
    windows_ref = refs[4] if role == _READ else None
    new_ref = refs[4] if role == _WRITE else None
    write_sems = refs[5] if role == _WRITE else None

    table = _Table(table_ref, num_seqs)
    num_tokens = x_refs[0].shape[0]
    lanes = []
    for x_ref in x_refs:
        start = lanes[-1].stop if lanes else carried_channels
        lanes.append(slice(start, start + x_ref.shape[1]))
    conv = slice(carried_channels, lanes[-1].stop)
    staged = conv.stop
    kernel_size = weights_refs[0].shape[0]
    history = kernel_size - 1
    # The staged channels' first pool channel.
    own = pl.ds(chan_offset - carried_channels, staged)
    # Where the staged channels' new rows go: the read call's output, or the
    # write call's new windows after the first call's rows.
    rows_ref = rows_out if role == _READ else new_ref
    rows_lanes = slice(kv_channels, kv_channels + staged) if role == _WRITE else conv
    if role == _WRITE:
        new_ref[:, :, :kv_channels] = kv_rows_ref[...]

    def for_requests(slot, method, copies):
        for r in range(num_seqs):

            @pl.when(slot(r) >= 0)
            def _(r=r):
                for copy in copies(r):
                    getattr(copy, method)()

    def read_copies(r):
        """The two DMAs of request r's whole window into ``windows_ref``."""
        slot = jnp.maximum(table.read_slot(r), 0)
        return [
            pltpu.make_async_copy(
                pool_words.at[slot, pl.ds(pair, 1)],
                windows_ref.at[pair, pl.ds(r, 1)],
                sems.at[r],
            )
            for pair in range(2)
        ]

    def write_copies(r):
        """The two DMAs of request r's new window (the written channels)."""
        slot = jnp.maximum(table.write_slot(r), 0)
        written = pl.ds(chan_offset - carried_channels - kv_channels, new_ref.shape[2])
        return [
            pltpu.make_async_copy(
                new_ref.at[pair, pl.ds(r, 1)],
                pool_words.at[slot, pl.ds(pair, 1), written],
                write_sems.at[r],
            )
            for pair in range(2)
        ]

    if pool_ref is not None:
        pool_words = pool_ref.bitcast(jnp.uint32)  # [slots, 2, D]: row pairs
    if role == _READ:
        for_requests(table.read_slot, "start", read_copies)
    else:
        plane_copies = [
            pltpu.make_async_copy(planes_in[p].at[:, own], tok_ref.at[p], sems.at[p])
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

    ext_ref[:_HALO] = jnp.zeros((_HALO, staged), jnp.float32)
    if role == _WRITE:
        ext_ref[_HALO:, :carried_channels] = carried_x_ref[...].astype(jnp.float32)
    for x_ref, lane in zip(x_refs, lanes):
        ext_ref[_HALO:, lane] = x_ref[...].astype(jnp.float32)
    token = jax.lax.broadcasted_iota(jnp.int32, (num_tokens, conv.stop - conv.start), 0)

    def store_y(acc):
        y = jnp.where(token < table.total(), acc / norm, 0.0)
        for y_ref, lane in zip(y_refs, lanes):
            y_ref[...] = y[:, lane.start - conv.start : lane.stop - conv.start].astype(
                y_ref.dtype
            )

    is_decode = table.is_decode()
    rows = min(num_tokens, num_seqs)

    def stateful_rows():
        """Whether each of the first `rows` requests carries state, [rows, 1]."""
        request = jax.lax.broadcasted_iota(jnp.int32, (rows, 1), 0)
        read_slot = jnp.zeros((rows, 1), jnp.int32)
        for r in range(rows):
            read_slot = jnp.where(request == r, table.read_slot(r), read_slot)
        return read_slot >= 0

    if role == _READ:
        for_requests(table.read_slot, "wait", read_copies)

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
                start, query_len = table.start(r), table.query_len(r)
                stateful = table.read_slot(r) >= 0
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

    def decode_words(lanes):
        """The decode step's window row pairs of the staged ``lanes``."""
        stateful = stateful_rows()
        even = jnp.where(stateful, tok_ref[0, :rows, lanes], 0)
        odd = jnp.where(stateful, tok_ref[1, :rows, lanes], 0)
        return even, odd

    def shifted(lanes, by: int):
        """``lanes`` (a slice or ``pl.ds``) moved down by ``by`` lanes."""
        if isinstance(lanes, slice):
            return slice(lanes.start - by, lanes.stop - by)
        return pl.ds(pl.multiple_of(lanes.start - by, _LANE), lanes.size)

    def lane_pieces(lanes: slice, body):
        """``body(piece)`` over ``lanes`` in a loop of ``_PIECE_LANES``-lane
        pieces, which keeps the code of the rarely run non-decode steps
        small; at once when ``lanes`` are one piece (or several streams,
        whose weights a piece would split)."""
        width = lanes.stop - lanes.start
        if width <= _PIECE_LANES or width % _PIECE_LANES or num_streams > 1:
            body(lanes)
            return

        def piece(i, carry):
            start = pl.multiple_of(lanes.start + i * _PIECE_LANES, _LANE)
            body(pl.ds(start, _PIECE_LANES))
            return carry

        jax.lax.fori_loop(0, width // _PIECE_LANES, piece, 0)

    def piece_weight(lag, rows, piece):
        """``weight`` on the conv lanes ``piece``."""
        if num_streams > 1:
            return weight(lag, rows)
        w = weights_refs[0]
        stream = shifted(piece, conv.start)
        if per_token:
            return w[lag, rows, stream]
        return w[lag : lag + 1, stream].astype(jnp.float32)

    def old_words(r, piece):
        """Request r's window as 16-bit rows 0..2 (uint32) of the staged
        lanes ``piece``, zero without state; its planes ride on its first
        token."""
        head = pl.ds(jnp.clip(table.start(r), 0, num_tokens - 1), 1)
        stateful = table.read_slot(r) >= 0
        even = jnp.where(stateful, tok_ref[0, head, piece], 0)
        odd = jnp.where(stateful, tok_ref[1, head, piece], 0)
        return [even & _LOW_HALF, even >> 16, odd & _LOW_HALF]

    # The new windows come first, so the write call's DMAs overlap the conv.
    if role != _CONV:

        @pl.when(is_decode)
        def _():
            # One-token requests: rows 1, 2 of the old window, then the token
            # (and a zero spare row).
            even, odd = decode_words(slice(0, staged))
            rows_ref[0, :rows, rows_lanes] = (odd << 16) | (even >> 16)
            rows_ref[1, :rows, rows_lanes] = _bits16(ext_ref[_HALO : _HALO + rows])

        @pl.when(jnp.logical_not(is_decode))
        def _():
            def new_rows(r, carry):
                @pl.when(table.write_slot(r) >= 0)
                def _():
                    start, query_len = table.start(r), table.query_len(r)

                    def row_piece(piece):
                        old = old_words(r, piece)
                        new = []
                        for k in range(history):
                            local = query_len - history + k
                            last = jnp.clip(start + local, 0, num_tokens - 1)
                            from_x = _bits16(ext_ref[pl.ds(_HALO + last, 1), piece])
                            from_old = old[history - 1]
                            for kk in range(history - 1):
                                from_old = jnp.where(
                                    jnp.clip(query_len + k, 0, history - 1) == kk,
                                    old[kk],
                                    from_old,
                                )
                            new.append(jnp.where(local >= 0, from_x, from_old))
                        out = shifted(piece, -rows_lanes.start)
                        rows_ref[0, pl.ds(r, 1), out] = (new[1] << 16) | new[0]
                        rows_ref[1, pl.ds(r, 1), out] = new[2]

                    lane_pieces(slice(0, staged), row_piece)

                return carry

            jax.lax.fori_loop(0, num_seqs, new_rows, 0)

        if role == _WRITE:
            for_requests(table.write_slot, "start", write_copies)

    @pl.when(is_decode)
    def _():
        old = state_rows(*decode_words(conv))

        def state_row(k):
            row = old[k]
            if rows < num_tokens:
                pad = jnp.zeros((num_tokens - rows, row.shape[1]), jnp.float32)
                row = jnp.concatenate([row, pad])
            return row

        xf = ext_ref[_HALO:, conv]
        acc = xf
        for lag in range(kernel_size):
            src = xf if lag == 0 else state_row(history - lag)
            acc = acc + weight(lag, slice(0, num_tokens)) * src
        store_y(acc)

    @pl.when(jnp.logical_not(is_decode))
    def _():
        def conv_piece(piece):
            acc = ext_ref[_HALO:, piece]
            for lag in range(kernel_size):
                shifted_x = ext_ref[_HALO - lag : _HALO - lag + num_tokens, piece]
                acc = acc + piece_weight(lag, slice(0, num_tokens), piece) * shifted_x
            acc_ref[:, shifted(piece, conv.start)] = acc

        lane_pieces(conv, conv_piece)

        def heads(r, carry):
            start, query_len = table.start(r), table.query_len(r)
            for offset in range(history):
                t = start + offset

                @pl.when((offset < query_len) & (t < num_tokens))
                def _(offset=offset, t=t):
                    def head_piece(piece):
                        old = [_low_half(w) for w in old_words(r, piece)]
                        row = pl.ds(t, 1)
                        out = ext_ref[pl.ds(_HALO + t, 1), piece]
                        for lag in range(kernel_size):
                            if lag <= offset:
                                src = ext_ref[pl.ds(_HALO + t - lag, 1), piece]
                            else:
                                src = old[history - lag + offset]
                            out = out + piece_weight(lag, row, piece) * src
                        acc_ref[row, shifted(piece, conv.start)] = out

                    lane_pieces(conv, head_piece)

            return carry

        jax.lax.fori_loop(0, num_seqs, heads, 0)

        def y_piece(piece):
            if num_streams > 1:
                store_y(acc_ref[...])
                return
            acc = acc_ref[:, shifted(piece, conv.start)]
            row = jax.lax.broadcasted_iota(jnp.int32, acc.shape, 0)
            y = jnp.where(row < table.total(), acc / norm, 0.0)
            y_refs[0][:, shifted(piece, conv.start)] = y.astype(y_refs[0].dtype)

        lane_pieces(conv, y_piece)

    if role == _WRITE:
        for_requests(table.write_slot, "wait", write_copies)


def _call(
    role: str,
    table: jax.Array,
    xs: Sequence[jax.Array],
    weights: Sequence[jax.Array],
    extra: Sequence[jax.Array],
    any_operands: Sequence[jax.Array],
    out_shape: list[jax.ShapeDtypeStruct],
    num_any_outputs: int,
    scratch: list,
    *,
    num_tap_sets: int,
    chan_offset: int,
    carried_channels: int,
    kv_channels: int,
    interpret: bool,
) -> list[jax.Array]:
    num_seqs = table.shape[0] // 8
    kernel = functools.partial(
        _kernel,
        role=role,
        norm=math.sqrt(num_tap_sets * 4 + 1),
        per_token=weights[0].ndim == 3,
        num_streams=len(xs),
        num_seqs=num_seqs,
        chan_offset=chan_offset,
        carried_channels=carried_channels,
        kv_channels=kv_channels,
    )

    # One block of every block operand; the pool and planes stay where XLA
    # keeps them.
    def whole(shape):
        return pl.BlockSpec(shape, lambda i, *_: (0,) * len(shape))

    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    operands = [*xs, *weights, *extra, *any_operands]
    in_specs = [whole(a.shape) for a in (*xs, *weights, *extra)]
    in_specs += [any_spec] * len(any_operands)
    num_block_outputs = len(out_shape) - num_any_outputs
    out_specs = [whole(o.shape) for o in out_shape[:num_block_outputs]]
    out_specs += [any_spec] * num_any_outputs
    aliases = {}
    if role != _CONV:
        # The pool, the last operand after the table, is the last output.
        aliases = {len(operands): len(out_shape) - 1}
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=scratch,
        ),
        out_shape=out_shape,
        input_output_aliases=aliases,
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
            # Every state DMA goes to a slot in range by construction and is
            # waited on under the predicate that started it.
            disable_bounds_checks=True,
            disable_semaphore_checks=True,
        ),
        interpret=interpret,
    )(table, *operands)


def _check(pool: jax.Array, weights: Sequence[jax.Array], channels: int) -> None:
    _, pool_rows, width = pool.shape
    if (
        pool.dtype != jnp.bfloat16
        or pool_rows != 4
        or weights[0].shape[0] != 4
        or channels > width
    ):
        raise ValueError(
            f"The planes calls do not take pool {pool.shape} {pool.dtype}, "
            f"weights {weights[0].shape} and {channels} channels."
        )


def planes_read_step(
    xs: Sequence[jax.Array],
    pool: jax.Array,
    weights: Sequence[jax.Array],
    table: jax.Array,
    *,
    num_tap_sets: int,
    interpret: bool = False,
) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, jax.Array], jax.Array]:
    """``(ys, planes, rows, pool)`` of a visit's first streams (pool channels from
    0), as ``short_conv_step`` computes them: ``planes`` every request's
    window per token (two ``[T, D]`` uint32), ``rows`` the streams' new
    windows (``[2, S, C]`` uint32 row pairs, rows of requests with no write
    slot undefined), which ``planes_write_step`` writes. Writes nothing to the
    pool, which comes back aliased and unchanged.

    Args:
      xs: per stream ``[T, C_i]``.
      pool: ``[num_slots, 4, D]`` bf16: rows 0..2 of a window hold the state
        (``K == 4``), row 3 is spare.
      weights: per stream taps by lag ``[K, C_i]`` or fp32 per-token weights
        ``[K, T, C_i]``; all one kind.
      table: ``scalar_table``.
    """
    num_tokens = xs[0].shape[0]
    channels = sum(x.shape[1] for x in xs)
    num_seqs = table.shape[0] // 8
    width = pool.shape[2]
    _check(pool, weights, channels)
    plane = jax.ShapeDtypeStruct((num_tokens, width), jnp.uint32)
    out_shape = [jax.ShapeDtypeStruct(x.shape, x.dtype) for x in xs]
    out_shape += [
        plane,
        plane,
        jax.ShapeDtypeStruct((2, num_seqs, channels), jnp.uint32),
    ]
    scratch = [
        pltpu.VMEM((_HALO + num_tokens, channels), jnp.float32),
        pltpu.VMEM((num_tokens, channels), jnp.float32),
        pltpu.VMEM((2, num_tokens, channels), jnp.uint32),
        pltpu.SemaphoreType.DMA((num_seqs,)),
        pltpu.VMEM((2, num_seqs, width), jnp.uint32),
    ]
    out_shape.append(jax.ShapeDtypeStruct(pool.shape, pool.dtype))
    outs = _call(
        _READ, table, xs, weights, (), (pool,), out_shape, 1, scratch,
        num_tap_sets=num_tap_sets, chan_offset=0, carried_channels=0,
        kv_channels=0, interpret=interpret,
    )  # fmt: skip
    n = len(xs)
    return tuple(outs[:n]), (outs[n], outs[n + 1]), outs[n + 2], outs[n + 3]


def planes_conv_step(
    x: jax.Array,
    taps: jax.Array,
    planes: tuple[jax.Array, jax.Array],
    table: jax.Array,
    *,
    chan_offset: int,
    interpret: bool = False,
) -> jax.Array:
    """``y`` of a static-tap stream at pool channels from ``chan_offset``,
    from the visit's planes; writes no state (its new windows are built by
    ``planes_write_step`` from ``x``)."""
    num_tokens, channels = x.shape
    out = _call(
        _CONV, table, (x,), (taps,), (), planes,
        [jax.ShapeDtypeStruct(x.shape, x.dtype)], 0,
        [
            pltpu.VMEM((_HALO + num_tokens, channels), jnp.float32),
            pltpu.VMEM((num_tokens, channels), jnp.float32),
            pltpu.VMEM((2, num_tokens, channels), jnp.uint32),
            pltpu.SemaphoreType.DMA((2,)),
        ],
        num_tap_sets=1, chan_offset=chan_offset, carried_channels=0,
        kv_channels=0, interpret=interpret,
    )  # fmt: skip
    return out[0]


def planes_write_step(
    x: jax.Array,
    taps: jax.Array,
    carried_x: jax.Array,
    kv_rows: jax.Array,
    planes: tuple[jax.Array, jax.Array],
    pool: jax.Array,
    table: jax.Array,
    *,
    chan_offset: int,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """``(y, pool)`` of a visit's last stream (static taps, pool channels
    from ``chan_offset``), with every stream's new window written: the first
    streams' ``kv_rows`` (``planes_read_step``), the stream before this one
    from its input ``carried_x`` and the planes, and this one. The written
    channels, ``kv_rows``' and then ``carried_x``'s, must end at
    ``chan_offset``."""
    num_tokens, channels = x.shape
    carried = carried_x.shape[1]
    kv_channels = kv_rows.shape[2]
    num_seqs = table.shape[0] // 8
    if chan_offset != kv_channels + carried or carried_x.shape[0] != num_tokens:
        raise ValueError(
            f"Rows of {kv_channels} and {carried} channels do not end at {chan_offset}."
        )
    _check(pool, [taps], chan_offset + channels)
    staged = carried + channels
    outs = _call(
        _WRITE, table, (x,), (taps,), (carried_x, kv_rows), (*planes, pool),
        [
            jax.ShapeDtypeStruct(x.shape, x.dtype),
            jax.ShapeDtypeStruct(pool.shape, pool.dtype),
        ],
        1,
        [
            pltpu.VMEM((_HALO + num_tokens, staged), jnp.float32),
            pltpu.VMEM((num_tokens, channels), jnp.float32),
            pltpu.VMEM((2, num_tokens, staged), jnp.uint32),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.VMEM((2, num_seqs, kv_channels + staged), jnp.uint32),
            pltpu.SemaphoreType.DMA((num_seqs,)),
        ],
        num_tap_sets=1, chan_offset=chan_offset, carried_channels=carried,
        kv_channels=kv_channels, interpret=interpret,
    )  # fmt: skip
    return outs[0], outs[1]
