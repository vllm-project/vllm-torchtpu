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
"""A static-tap short conv run inside the direct all-reduce on the device's
reduced piece of columns (``direct_all_reduce.direct_all_reduce_epilogue``).

The all-reduce leaves each device the finished sum of a few lane tiles before
it gathers them. Convolving there, and gathering the conv's output (plus the
layer's residual sum, for the MoE-output conv) instead of the sum, gives every
device the conv of the gathered sum at ``1 / pieces`` of the conv's work and
with no call of its own.

The conv state of those columns stays on their device: the call takes the
carried rows of its piece ``[K - 1, num_slots, piece]`` (read from the pool by
an earlier call) and returns them updated. Tokens and slots meet through
one-hot matrices the call builds from the step's conv metadata: a row picked
by a one-hot matmul is exact for finite inputs (a zero may lose its sign), so
the result is ``ops/sconv.py:ragged_short_conv``'s, bit for bit. The tables
and the matmuls that read only carried rows run while the all-reduce waits for
its scatter; those of the token rows' new state, while it waits for its
gather.
"""

from __future__ import annotations

import dataclasses
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.inkling2_mini.kernels import short_conv

_LANES = 128
# Operands of ``PieceConv`` before its residual terms: taps, carried rows, and
# the conv metadata (state indices, query start locations, sequence lengths,
# request distribution).
_LEADING = 6


def metadata_rows(
    state_indices: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    seq_lens: jax.Array,
) -> tuple[jax.Array, ...]:
    """The conv metadata as ``PieceConv`` takes it: int32 rows ``[1, n]``."""
    rows = (state_indices, query_start_loc, seq_lens, request_distribution)
    return tuple(a.astype(jnp.int32).reshape(1, -1) for a in rows)


@dataclasses.dataclass(frozen=True)
class PieceConv:
    """The ``direct_all_reduce_epilogue`` that convolves the reduced piece.

    Operands after the all-reduce's input: taps ``[K, hidden]`` f32, the
    piece's carried rows ``[K - 1, num_slots, piece]``, the conv metadata
    (``metadata_rows``), then ``residual`` arrays ``[T, hidden]`` summed in
    order in fp32 before the conv output is added (the layer's residual sum).
    Output after the gathered result: the piece's new carried rows.

    The taps, rows, residual terms and new rows stay wherever XLA keeps them
    (``pl.ANY``); the call copies only its piece of them, while it waits for
    its peers. As VMEM operands, XLA staged them around the all-reduce and
    stopped staging the router weight there."""

    kernel_size: int
    num_slots: int
    residual: int = 0

    @property
    def history(self) -> int:
        return self.kernel_size - 1

    @property
    def num_inputs(self) -> int:
        return _LEADING + self.residual

    def in_specs(self) -> list:
        any_, vmem = (
            pl.BlockSpec(memory_space=pl.ANY),
            pl.BlockSpec(memory_space=pltpu.VMEM),
        )
        # The request distribution too is a VMEM row: an SMEM operand is a
        # blocking copy at the call's start, before its peers are signalled.
        return [any_, any_, vmem, vmem, vmem, vmem] + [any_] * self.residual

    def out_shapes(self, piece: int, dtype: jnp.dtype) -> list:
        return [jax.ShapeDtypeStruct((self.history, self.num_slots, piece), dtype)]

    def out_specs(self) -> list:
        return [pl.BlockSpec(memory_space=pl.ANY)]

    def flops(self, rows: int, piece: int) -> int:
        """The decode branch's matmuls and convolution on the piece."""
        matmuls = 2 * self.history * rows * self.num_slots * piece
        matmuls += 2 * self.num_slots * rows * piece
        return matmuls + 2 * (self.kernel_size + self.residual) * rows * piece

    def vmem_bytes(self, rows: int, piece: int, hidden: int) -> int:
        """VMEM of the call's operands, outputs and scratch beyond the
        all-reduce's own, with tiles padded: taps, carried rows in and out,
        metadata rows, residual terms, the f32 sums and the one-hot tables."""
        h, slots = self.history, self.num_slots

        def tile(n: int, size: int) -> int:
            return -(-n // size) * size

        slot_rows, slot_lanes = tile(slots, 16), tile(slots, _LANES)
        token_rows, token_lanes = tile(rows, 16), tile(rows, _LANES)
        operands = 8 * piece * 4 + 2 * h * slot_rows * piece * 2
        operands += 4 * 8 * _LANES * 4 + max(self.residual, 1) * token_rows * piece * 2
        sums = h * (token_rows + slot_rows) * piece * 4
        tables = h * token_rows * token_lanes + h * h * token_rows * slot_lanes
        tables += h * slot_rows * token_lanes + h * h * slot_rows * slot_lanes
        return operands + sums + 2 * tables

    def fits(self, rows: int, piece: int, hidden: int, call_bytes: int) -> bool:
        """Whether the epilogue and its call's own ``call_bytes`` of VMEM fit
        the short-conv kernel's budget."""
        total = self.vmem_bytes(rows, piece, hidden) + call_bytes
        return total <= short_conv.VMEM_BUDGET_BYTES

    def scratch_shapes(self, rows: int, piece: int) -> list:
        h, slots = self.history, self.num_slots
        return [
            # The piece's taps, carried rows (in, then out) and residual terms.
            pltpu.VMEM((self.kernel_size, piece), jnp.float32),
            pltpu.VMEM((h, slots, piece), jnp.bfloat16),
            pltpu.VMEM((h, slots, piece), jnp.bfloat16),
            pltpu.VMEM((max(self.residual, 1), rows, piece), jnp.bfloat16),
            pltpu.SemaphoreType.DMA((3 + self.residual,)),
            pltpu.VMEM((h, rows, piece), jnp.float32),
            pltpu.VMEM((h, slots, piece), jnp.float32),
            # The step's one-hot tables (``_Bound.tables``).
            pltpu.VMEM((h, rows, rows), jnp.bfloat16),
            pltpu.VMEM((h, h, rows, slots), jnp.bfloat16),
            pltpu.VMEM((h, slots, rows), jnp.bfloat16),
            pltpu.VMEM((h, h, slots, slots), jnp.bfloat16),
        ]

    def bind(self, inputs, outputs, scratch, column, piece: int) -> _Bound:
        return _Bound(self, inputs, outputs, scratch, column, piece)


def _iota(shape: tuple[int, ...], dim: int) -> jax.Array:
    return jax.lax.broadcasted_iota(jnp.int32, shape, dim)


def _one_hot(cond: jax.Array) -> jax.Array:
    return jnp.where(cond, 1.0, 0.0).astype(jnp.bfloat16)


def _dot(one_hot: jax.Array, rows: jax.Array) -> jax.Array:
    """``one_hot @ rows`` in f32: exact for finite ``rows``."""
    return jnp.dot(one_hot, rows, preferred_element_type=jnp.float32)


class _Bound:
    """``PieceConv`` inside one call, on the piece of columns starting at
    ``column``: what runs before the reduction, on the reduced piece, and
    after the gather starts."""

    def __init__(self, conv, inputs, outputs, scratch, column, piece) -> None:
        self.conv = conv
        taps_any, rows_any, self.slot_of, self.qsl, self.seq_lens, self.dist = inputs[
            :_LEADING
        ]
        residuals_any = inputs[_LEADING:]
        (new_rows_any,) = outputs
        self.taps, self.rows, self.out_rows, residuals, sems, *rest = scratch
        self.src, self.new, self.x_src, self.w_src, self.x_new, self.w_new = rest
        cols = pl.ds(pl.multiple_of(column, _LANES), piece)
        self.reads = [
            pltpu.make_async_copy(taps_any.at[:, cols], self.taps, sems.at[0]),
            pltpu.make_async_copy(rows_any, self.rows, sems.at[1]),
        ]
        self.reads += [
            pltpu.make_async_copy(term.at[:, cols], residuals.at[i], sems.at[3 + i])
            for i, term in enumerate(residuals_any)
        ]
        self.residuals = [residuals.at[i] for i in range(len(residuals_any))]
        self.write = pltpu.make_async_copy(self.out_rows, new_rows_any, sems.at[2])
        self.x_live: jax.Array | None = None

    def start(self) -> None:
        """Starts the copies of the piece's operands."""
        for copy in self.reads:
            copy.start()

    def finish(self) -> None:
        """Waits for the copy of the new rows out."""
        self.write.wait()

    def tables(self) -> None:
        """Reads the conv metadata as ``ops/sconv.py:ragged_short_conv``
        reads it (``H = K - 1`` carried rows, ``T`` tokens, ``S`` slots, ``R``
        requests): per token its request's slot, offset and state; per slot
        whether a kept request writes it, from which token, with or without
        carried state; and whether the step is a decode step (one token per
        request, each in a slot of its own: ``kernels/short_conv.py``'s
        test). Gathers by index are one-hot sums over the requests' lanes."""
        num_slots = self.conv.num_slots
        num_tokens = self.src.shape[1]
        num_reqs = self.slot_of.shape[1]

        num_valid = jnp.clip(jnp.max(self.dist[:, 2:3]), 0, num_reqs)
        raw = self.qsl[...]
        locs = _iota(raw.shape, 1)
        last = jnp.sum(jnp.where(locs == num_valid, raw, 0), axis=1, keepdims=True)
        qsl = jnp.where(locs <= num_valid, raw, last)
        starts, ends = qsl[:, :num_reqs], qsl[:, 1:]
        query_lens = jnp.maximum(ends - starts, 0)
        total = jnp.minimum(qsl[:, num_reqs:], num_tokens)
        slot_of, seq_lens = self.slot_of[...], self.seq_lens[...]
        req = _iota((1, num_reqs), 1)
        active = (slot_of >= 0) & (slot_of < num_slots) & (req < num_valid)
        use_state = jnp.where(active & (seq_lens > query_lens), 1, 0)
        keep = active & (query_lens > 0) & (ends <= total)

        token = _iota((num_tokens, 1), 0)
        req_t = _iota((num_tokens, num_reqs), 1)
        seq_of = jnp.sum(
            jnp.where((req_t >= 1) & (starts <= token), 1, 0), axis=1, keepdims=True
        )
        of_token = req_t == seq_of

        def per_token(row: jax.Array) -> jax.Array:
            return jnp.sum(jnp.where(of_token, row, 0), axis=1, keepdims=True)

        self.live = token < total
        self.token_offset = token - per_token(starts)
        self.token_slot = per_token(slot_of)
        self.token_state = per_token(use_state) > 0

        # Each slot takes the new rows of the kept request that owns it, if any.
        slot = _iota((num_slots, 1), 0)
        req_s = _iota((num_slots, num_reqs), 1)
        owner = keep & (slot_of == slot)
        self.owned = jnp.max(jnp.where(owner, 1, 0), axis=1, keepdims=True) > 0
        first = jnp.min(jnp.where(owner, req_s, num_reqs), axis=1, keepdims=True)
        of_slot = req_s == first

        def per_slot(row: jax.Array) -> jax.Array:
            return jnp.sum(jnp.where(of_slot, row, 0), axis=1, keepdims=True)

        self.slot_lens, self.slot_starts = per_slot(query_lens), per_slot(starts)
        self.slot_state = per_slot(use_state) > 0
        self.slot_source = per_slot(slot_of)
        self.slot = slot

        end = jnp.minimum(jnp.sum(jnp.where(starts < num_tokens, 1, 0)), num_valid)
        write_slot = jnp.where(keep, slot_of, -1)
        live_req = req < end
        owns = jnp.where(live_req & (write_slot == slot), 1, 0)
        one_token = (write_slot >= 0) & (query_lens == 1)
        self.fast = (
            jnp.all(one_token | jnp.logical_not(live_req))
            & jnp.all(jnp.sum(owns, axis=1, keepdims=True) <= 1)
            & (jnp.min(total) == end)
        )

    def before_reduce(self) -> None:
        """The carried rows' part of every lag's input and of the new rows.

        A decode step (each token its request's only one, in the slot it
        writes) reads lag l from carried row ``K - 1 - l`` of its own slot,
        and each slot's new rows shift its own (or clear them, without
        carried state). Any other step builds the one-hot tables of
        ``_general_tables`` and reads through them."""
        self.tables()
        history, num_slots = self.conv.history, self.conv.num_slots
        num_tokens = self.src.shape[1]
        self.reads[1].wait()

        @pl.when(self.fast)
        def _():
            reads = _one_hot(
                self.live
                & self.token_state
                & (_iota((num_tokens, num_slots), 1) == self.token_slot)
            )
            for lag in range(1, history + 1):
                self.src[lag - 1] = _dot(reads, self.rows[history - lag])
            carried = self.owned & self.slot_state
            cleared = self.owned & jnp.logical_not(self.slot_state)
            for k_new in range(history):
                old = self.rows[k_new].astype(jnp.float32)
                new = jnp.where(self.owned, 0.0, old)
                if k_new + 1 < history:
                    shifted = self.rows[k_new + 1].astype(jnp.float32)
                    new = jnp.where(carried, shifted, jnp.where(cleared, 0.0, old))
                self.new[k_new] = new

        @pl.when(jnp.logical_not(self.fast))
        def _():
            self._general_tables()
            for lag in range(1, history + 1):
                src = _dot(self.w_src[lag - 1, 0], self.rows[0])
                for k in range(1, history):
                    src += _dot(self.w_src[lag - 1, k], self.rows[k])
                self.src[lag - 1] = src
            for k_new in range(history):
                new = _dot(self.w_new[k_new, 0], self.rows[0])
                for k in range(1, history):
                    new += _dot(self.w_new[k_new, k], self.rows[k])
                self.new[k_new] = new

    def _general_tables(self) -> None:
        """The one-hot tables of a step that is not a decode step:

        x_src ``[H, T, T]``: lag ``l + 1`` of token t reads token row j;
        w_src ``[H, H, T, S]``: lag ``l + 1`` of token t reads carried row k
          of slot s;
        x_new ``[H, S, T]``: new carried row k of slot s is token row j;
        w_new ``[H, H, S, S]``: new row k' of slot s is old row k of slot s'.
        """
        history, num_slots = self.conv.history, self.conv.num_slots
        num_tokens = self.src.shape[1]
        token, offset = _iota((num_tokens, 1), 0), self.token_offset
        cols_t = _iota((num_tokens, num_tokens), 1)
        cols_s = _iota((num_tokens, num_slots), 1) == self.token_slot
        for lag in range(1, history + 1):
            from_x = self.live & (offset >= lag)
            self.x_src[lag - 1] = _one_hot(from_x & (cols_t == token - lag))
            row = jnp.clip(history - lag + offset, 0, history - 1)
            from_w = self.live & (offset < lag) & self.token_state
            for k in range(history):
                self.w_src[lag - 1, k] = _one_hot(from_w & (row == k) & cols_s)
        cols_st = _iota((num_slots, num_tokens), 1)
        cols_ss = _iota((num_slots, num_slots), 1)
        own_rows = cols_ss == self.slot_source
        kept = jnp.logical_not(self.owned) & (cols_ss == self.slot)
        for k_new in range(history):
            local = self.slot_lens - history + k_new
            from_x = self.owned & (local >= 0)
            source = jnp.clip(self.slot_starts + local, 0, num_tokens - 1)
            self.x_new[k_new] = _one_hot(from_x & (cols_st == source))
            old = jnp.clip(self.slot_lens + k_new, 0, history - 1)
            from_w = self.owned & (local < 0) & self.slot_state
            for k in range(history):
                taken = from_w & (old == k) & own_rows
                self.w_new[k_new, k] = _one_hot(taken | kept if k == k_new else taken)

    def transform(self, x: jax.Array) -> jax.Array:
        """The conv of the reduced piece ``x`` ``[T, piece]`` plus the
        residual terms, in ``x``'s dtype, in ``ragged_short_conv``'s order."""
        conv = self.conv
        rows, piece = x.shape
        live = jnp.broadcast_to(self.live, (rows, piece))
        # Padding rows are zeroed before any matmul: a zero weight times a
        # non-finite value is not zero.
        self.x_live = jnp.where(live, x, jnp.zeros_like(x))

        @pl.when(jnp.logical_not(self.fast))
        def _():
            for lag in range(1, conv.kernel_size):
                self.src[lag - 1] = self.src[lag - 1] + _dot(
                    self.x_src[lag - 1], self.x_live
                )

        self.reads[0].wait()
        taps = self.taps[...]
        xf = x.astype(jnp.float32)
        acc = xf
        for lag in range(conv.kernel_size):
            src = xf if lag == 0 else self.src[lag - 1]
            acc = acc + jnp.broadcast_to(taps[lag : lag + 1, :], (rows, piece)) * src
        y = jnp.where(live, acc / math.sqrt(conv.kernel_size + 1), 0.0)
        y = y.astype(x.dtype)
        if not self.residuals:
            return y
        for copy in self.reads[2:]:
            copy.wait()
        total = self.residuals[0][...].astype(jnp.float32)
        for term in self.residuals[1:]:
            total = total + term[...].astype(jnp.float32)
        return (total + y.astype(jnp.float32)).astype(x.dtype)

    def after_gather(self) -> None:
        """Adds the token rows' part of the new carried rows and stores them."""
        history = self.conv.history

        @pl.when(self.fast)
        def _():
            num_tokens = self.src.shape[1]
            writes = _one_hot(
                self.owned
                & (_iota((self.conv.num_slots, num_tokens), 1) == self.slot_starts)
            )
            last = history - 1
            self.new[last] = self.new[last] + _dot(writes, self.x_live)

        @pl.when(jnp.logical_not(self.fast))
        def _():
            for k_new in range(history):
                self.new[k_new] = self.new[k_new] + _dot(self.x_new[k_new], self.x_live)

        self.out_rows[...] = self.new[...].astype(self.out_rows.dtype)
        self.write.start()
