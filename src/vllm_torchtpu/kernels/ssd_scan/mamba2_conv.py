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
"""Pallas TPU kernel for the Mamba-2 causal conv1d over a ragged prefill batch.

It reads the conv input straight from the in_proj output transposed,
``(W, T)``: XLA lays a projection out token-minor when its width is not a
multiple of 128 lanes, and then the transpose is a bitcast, so no slice or
relayout copy of the conv input is made. Each grid step transposes one block
of tokens into rows and computes every row from shifted inputs, in the tap
order of ``layers/core/causal_conv1d.py``. The first ``K - 1`` rows of each
sequence are then recomputed with their out-of-sequence taps read from the
sequence's carried window, and each sequence's last ``K - 1`` inputs are
written to its cache slot in place (the cache is aliased).
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_LANES = 128
# Channels per input tile of the conv: its width is whole tiles.
CONV_LANES = _LANES
# Rows of carried inputs above a block: one f32 sublane tile holds the
# previous block's last K - 1 rows.
_CARRY = 8
# Tokens per grid step at most: 2048 ran the 8192-token NemotronH (TP8) conv
# 11% faster than 1024 on a v7x core; more would not fit beside XLA's buffers.
_BLOCK_TOKENS = 2048
# Mosaic's own scratch beside the kernel's buffers.
_VMEM_HEADROOM_BYTES = 4 * 1024 * 1024


def ragged_conv1d_supported(
    width: int,
    num_tokens: int,
    x_offset: int,
    dim: int,
    kernel_size: int,
    dtype: jax.typing.DTypeLike,
    state_dtype: jax.typing.DTypeLike,
) -> bool:
    """Whether ``ragged_conv1d_pallas`` takes these (static) shapes."""
    return (
        jnp.dtype(dtype) == jnp.bfloat16
        and jnp.dtype(state_dtype) == jnp.float32
        and 2 <= kernel_size <= _CARRY + 1
        and x_offset % _LANES == 0
        and dim % _LANES == 0
        and x_offset + dim <= width
        and num_tokens % _LANES == 0
    )


def _vmem_bytes(block_tokens: int, dim: int, num_seqs: int) -> int:
    """VMEM of one call: double-buffered input and output blocks and the
    scratch."""
    io = 2 * (dim * block_tokens * 2 + block_tokens * dim * 2)
    rows = dim * (2 * block_tokens + _CARRY) * 4
    windows = 2 * num_seqs * _CARRY * dim * 4
    return io + rows + windows


def conv_vmem_bytes(block_tokens: int, dim: int, num_seqs: int) -> int:
    """VMEM of ``conv_block`` in a kernel that keeps its rows: the
    double-buffered input blocks, the scratch and a bf16 copy of the rows."""
    return _vmem_bytes(block_tokens, dim, num_seqs) - block_tokens * dim * 2


def ragged_conv1d_block_tokens(
    num_tokens: int, dim: int, num_seqs: int, vmem_capacity_bytes: int
) -> int | None:
    """Tokens per grid step for ``ragged_conv1d_pallas`` on a core with this
    VMEM: the most, a multiple of 128 dividing ``num_tokens`` and at most
    ``_BLOCK_TOKENS``, that fit; None when none does."""
    block = min(_BLOCK_TOKENS, num_tokens) // _LANES * _LANES
    while block >= _LANES:
        if (
            num_tokens % block == 0
            and _vmem_bytes(block, dim, num_seqs) + _VMEM_HEADROOM_BYTES
            <= vmem_capacity_bytes
        ):
            return block
        block -= _LANES
    return None


@dataclasses.dataclass(frozen=True)
class ConvBlockRefs:
    """The refs one grid step of the ragged conv reads and writes, wherever the
    step runs (``_conv_kernel``, or a kernel that consumes the rows in VMEM)."""

    start_ref: Any  # SMEM i32[S + 1] clipped query start locations
    slot_ref: Any  # SMEM i32[S] cache slot per sequence (clipped)
    flag_ref: Any  # SMEM i32[S] bit 0: read the carried window, bit 1: write it
    total_ref: Any  # SMEM i32[1] tokens walked
    range_ref: Any  # SMEM i32[4, n_blocks] per block: sequences [lo, hi) with
    # head rows in it, then those whose last row is in it
    x_refs: tuple[Any, ...]  # VMEM bf16[128, bt] each: x transposed
    w_ref: Any  # VMEM f32[K, D]
    b_ref: Any  # VMEM f32[1, D]
    state_ref: Any  # HBM f32[K - 1, slots, D], aliased with state_out_ref
    state_out_ref: Any
    ext_ref: Any  # VMEM f32[C, _CARRY + bt, 128]: the inputs as rows, the
    # previous block's last rows above
    acc_ref: Any  # VMEM f32[C, bt, 128]: the outputs
    win_ref: Any  # VMEM f32[S, _CARRY, D]: the carried windows
    new_ref: Any  # VMEM f32[S, _CARRY, D]: the outgoing windows
    sem: Any  # DMA[1]


def conv_scratch_shapes(block_tokens: int, dim: int, num_seqs: int) -> list:
    """Scratch of ``ConvBlockRefs``: ``ext_ref`` through ``sem``."""
    num_chunks = dim // _LANES
    return [
        pltpu.VMEM((num_chunks, _CARRY + block_tokens, _LANES), jnp.float32),
        pltpu.VMEM((num_chunks, block_tokens, _LANES), jnp.float32),
        pltpu.VMEM((num_seqs, _CARRY, dim), jnp.float32),
        pltpu.VMEM((num_seqs, _CARRY, dim), jnp.float32),
        pltpu.SemaphoreType.DMA((1,)),
    ]


def _conv_kernel(
    # Scalar prefetch (SMEM, int32): ConvBlockRefs' start_ref ... range_ref.
    start_ref,
    slot_ref,
    flag_ref,
    total_ref,
    range_ref,
    # Inputs.
    *refs,
    num_chunks: int,
    num_seqs: int,
    history: int,
    silu: bool,
    has_bias: bool,
):
    x_refs = refs[:num_chunks]
    w_ref, b_ref, state_ref, out_ref, state_out_ref = refs[num_chunks : num_chunks + 5]
    # out_ref bf16[bt, D].
    ext_ref, acc_ref, win_ref, new_ref, sem = refs[num_chunks + 5 :]
    r = ConvBlockRefs(
        start_ref,
        slot_ref,
        flag_ref,
        total_ref,
        range_ref,
        x_refs,
        w_ref,
        b_ref,
        state_ref,
        state_out_ref,
        ext_ref,
        acc_ref,
        win_ref,
        new_ref,
        sem,
    )

    def write_out(c, rows):
        out_ref[:, c * _LANES : (c + 1) * _LANES] = rows.astype(out_ref.dtype)

    conv_block(
        r,
        write_out,
        num_seqs=num_seqs,
        history=history,
        silu=silu,
        has_bias=has_bias,
    )


def conv_block(
    r: ConvBlockRefs,
    write_out: Callable[[int, jax.Array], None],
    *,
    num_seqs: int,
    history: int,
    silu: bool,
    has_bias: bool,
) -> None:
    """One grid step of the ragged conv: ``write_out(c, rows)`` takes the step's
    output lanes ``[128 c, 128 (c + 1))``, ``rows`` float32 ``(bt, 128)``. The
    grid walks the token blocks in order (the carried rows and windows)."""
    start_ref, slot_ref, flag_ref, total_ref, range_ref = (
        r.start_ref,
        r.slot_ref,
        r.flag_ref,
        r.total_ref,
        r.range_ref,
    )
    x_refs, w_ref, b_ref, state_ref, state_out_ref = (
        r.x_refs,
        r.w_ref,
        r.b_ref,
        r.state_ref,
        r.state_out_ref,
    )
    ext_ref, acc_ref, win_ref, new_ref, sem = (
        r.ext_ref,
        r.acc_ref,
        r.win_ref,
        r.new_ref,
        r.sem,
    )
    num_chunks = len(x_refs)
    blk = pl.program_id(0)
    n_blocks = pl.num_programs(0)
    bt = acc_ref.shape[1]
    base = blk * bt
    total = total_ref[0]
    kernel_size = history + 1

    def lanes(c):
        return slice(c * _LANES, (c + 1) * _LANES)

    def window_copy(s, h, src_ref, dst_ref, *, read):
        hbm = src_ref.at[h, pl.ds(slot_ref[s], 1), :]
        vmem = dst_ref.at[s, pl.ds(h, 1), :]
        return pltpu.make_async_copy(*((hbm, vmem) if read else (vmem, hbm)), sem.at[0])

    @pl.when(blk == 0)
    def _():
        for c in range(num_chunks):
            ext_ref[c, pl.ds(0, _CARRY), :] = jnp.zeros((_CARRY, _LANES), jnp.float32)
        for s in range(num_seqs):

            @pl.when(flag_ref[s] & 1 == 1)
            def _(*, s=s):
                for h in range(history):
                    window_copy(s, h, state_ref, win_ref, read=True).start()

        for s in range(num_seqs):

            @pl.when(flag_ref[s] & 1 == 1)
            def _(*, s=s):
                for h in range(history):
                    window_copy(s, h, state_ref, win_ref, read=True).wait()

    for c in range(num_chunks):
        ext_ref[c, pl.ds(_CARRY, bt), :] = x_refs[c][...].astype(jnp.float32).T

    def activate(acc, c):
        if has_bias:
            acc = acc + b_ref[:, lanes(c)]
        # x / (1 + exp(-x)) as XLA computes jax.nn.silu: bit-exact with
        # causal_conv1d on TPU (lax.logistic lowers differently here).
        return acc * (1.0 / (1.0 + jnp.exp(-acc))) if silu else acc

    # Tap j reads the row `history - j` places behind the current one.
    walked = base + jax.lax.broadcasted_iota(jnp.int32, (bt, 1), 0) < total
    for c in range(num_chunks):
        acc = None
        for j in range(kernel_size):
            tap = (
                ext_ref[c, pl.ds(_CARRY - history + j, bt), :]
                * w_ref[j : j + 1, lanes(c)]
            )
            acc = tap if acc is None else acc + tap
        acc_ref[c] = jnp.where(walked, activate(acc, c), 0.0)

    def window(s):
        return jnp.where(flag_ref[s] & 1 == 1, win_ref[s], 0.0)

    # Head row p of a sequence reads tap j from row p + j of its carried window
    # followed by its first inputs.
    def head_rows(s, carry):
        start = start_ref[s]
        qlen = start_ref[s + 1] - start
        for p in range(history):
            row = start + p

            @pl.when((row >= base) & (row < base + bt) & (p < qlen) & (row < total))
            def _(*, p=p, row=row):
                win = window(s)
                for c in range(num_chunks):
                    acc = None
                    for j in range(kernel_size):
                        if p + j < history:
                            src = win[p + j : p + j + 1, lanes(c)]
                        else:
                            src = ext_ref[
                                c, pl.ds(_CARRY + row - base - history + j, 1), :
                            ]
                        tap = src * w_ref[j : j + 1, lanes(c)]
                        acc = tap if acc is None else acc + tap
                    acc_ref[c, pl.ds(row - base, 1), :] = activate(acc, c)

        return carry

    jax.lax.fori_loop(range_ref[blk], range_ref[n_blocks + blk], head_rows, 0)

    for c in range(num_chunks):
        write_out(c, acc_ref[c])

    # The outgoing window: the sequence's last `history` inputs, keeping the
    # newest carried rows when it has fewer; built in the block of its last row.
    def tail_rows(s, carry):
        start = start_ref[s]
        qlen = start_ref[s + 1] - start
        last = start + qlen - 1

        @pl.when((flag_ref[s] & 2 == 2) & (last >= base) & (last < base + bt))
        def _():
            win = window(s)
            for r in range(history):
                local = qlen - history + r
                old_row = jnp.clip(qlen + r, 0, history - 1)
                old = win[history - 1 : history]
                for h in range(history - 2, -1, -1):
                    old = jnp.where(old_row == h, win[h : h + 1], old)
                x_row = _CARRY + jnp.maximum(start + local - base, -history)
                for c in range(num_chunks):
                    new_ref[s, pl.ds(r, 1), lanes(c)] = jnp.where(
                        local >= 0, ext_ref[c, pl.ds(x_row, 1), :], old[:, lanes(c)]
                    )

        return carry

    jax.lax.fori_loop(
        range_ref[2 * n_blocks + blk], range_ref[3 * n_blocks + blk], tail_rows, 0
    )

    for c in range(num_chunks):
        ext_ref[c, pl.ds(_CARRY - history, history), :] = ext_ref[
            c, pl.ds(_CARRY + bt - history, history), :
        ]

    @pl.when(blk == pl.num_programs(0) - 1)
    def _():
        for s in range(num_seqs):

            @pl.when(flag_ref[s] & 2 == 2)
            def _(*, s=s):
                for h in range(history):
                    window_copy(s, h, state_out_ref, new_ref, read=False).start()

        for s in range(num_seqs):

            @pl.when(flag_ref[s] & 2 == 2)
            def _(*, s=s):
                for h in range(history):
                    window_copy(s, h, state_out_ref, new_ref, read=False).wait()


@dataclasses.dataclass(frozen=True)
class RaggedConvInput:
    """The operands of a ragged causal conv1d (+ SiLU), as
    ``ragged_conv1d_pallas`` takes them: ``projected_t`` ``(W, T)``
    bfloat16 holds the conv input transposed at rows ``[x_offset, x_offset +
    dim)``, ``conv_state`` ``(K - 1, num_slots, dim)`` float32 tap-major
    windows (updated and returned), ``weight`` ``(K, dim)``, ``bias``
    ``(dim,)`` or None, per sequence ``state_slots``, ``read_window`` and
    ``write_window``, and ``total_tokens`` (rows past it are zero)."""

    projected_t: jax.Array
    conv_state: jax.Array
    weight: jax.Array
    bias: jax.Array | None
    state_slots: jax.Array
    read_window: jax.Array
    write_window: jax.Array
    total_tokens: jax.Array
    x_offset: int
    silu: bool


def conv_block_scalars(
    query_start_loc: jax.Array,
    state_slots: jax.Array,
    read_window: jax.Array,
    write_window: jax.Array,
    total_tokens: jax.Array,
    *,
    num_slots: int,
    num_tokens: int,
    block_tokens: int,
    history: int,
) -> tuple[jax.Array, ...]:
    """``ConvBlockRefs``' scalar-prefetch operands, ``start_ref`` through
    ``range_ref``, for grid steps of ``block_tokens``; arguments as for
    ``ragged_conv1d_pallas``."""
    bt = block_tokens
    n_blocks = num_tokens // bt
    starts = query_start_loc.astype(jnp.int32)
    block_start = jnp.arange(n_blocks, dtype=jnp.int32)[:, None] * bt
    # Sequences sort by start: count those before each block's bound. Head rows
    # of a block start in [base - (K - 2), base + bt); last rows in (base, base + bt].
    seq_ranges = jnp.concatenate(
        [
            jnp.sum(starts[None, :-1] < block_start - (history - 1), axis=1),
            jnp.sum(starts[None, :-1] < block_start + bt, axis=1),
            jnp.sum(starts[None, 1:] <= block_start, axis=1),
            jnp.sum(starts[None, 1:] <= block_start + bt, axis=1),
        ]
    ).astype(jnp.int32)
    flags = read_window.astype(jnp.int32) | (write_window.astype(jnp.int32) << 1)
    return (
        starts,
        jnp.clip(state_slots, 0, num_slots - 1).astype(jnp.int32),
        flags,
        jnp.reshape(total_tokens, (1,)).astype(jnp.int32),
        seq_ranges,
    )


def ragged_conv1d_pallas(
    projected_t: jax.Array,
    conv_state: jax.Array,
    weight: jax.Array,
    bias: jax.Array | None,
    query_start_loc: jax.Array,
    state_slots: jax.Array,
    read_window: jax.Array,
    write_window: jax.Array,
    total_tokens: jax.Array,
    *,
    x_offset: int,
    dim: int,
    silu: bool,
    block_tokens: int,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Depthwise causal conv1d (+ SiLU) of a ragged batch, from transposed rows.

    Args:
      projected_t: ``(W, T)`` bfloat16; rows ``[x_offset, x_offset + dim)`` are
        the conv input, transposed.
      conv_state: ``(K - 1, num_slots, dim)`` float32 carried windows,
        tap-major; updated in place.
      weight: ``(K, dim)`` taps; bias: ``(dim,)`` or None.
      query_start_loc: ``(S + 1,)`` row offsets, clipped to the valid
        sequences (``clip_query_start_loc``).
      state_slots: ``(S,)`` cache slot per sequence.
      read_window: ``(S,)`` bool: the sequence continues from its slot's window
        (else zeros).
      write_window: ``(S,)`` bool: write the sequence's outgoing window.
      total_tokens: scalar, rows past it are zero.
      block_tokens: tokens per grid step (``ragged_conv1d_block_tokens``).

    Returns:
      ``(out, new_conv_state)``: ``out`` ``(T, dim)`` bfloat16.
    """
    width, num_tokens = projected_t.shape
    history, num_slots, _ = conv_state.shape
    if not ragged_conv1d_supported(
        width,
        num_tokens,
        x_offset,
        dim,
        history + 1,
        projected_t.dtype,
        conv_state.dtype,
    ):
        raise ValueError(
            f"Unsupported: {projected_t.shape} {projected_t.dtype} rows from "
            f"{x_offset} x {dim}, kernel {history + 1}, {conv_state.dtype} state."
        )
    if conv_state.shape[2] != dim or weight.shape != (history + 1, dim):
        raise ValueError(f"Unexpected {conv_state.shape=} / {weight.shape=}.")
    num_seqs = state_slots.shape[0]
    bt = block_tokens
    if num_tokens % bt or (bt % _LANES and bt != num_tokens):
        raise ValueError(f"{num_tokens} tokens are not blocks of {bt}.")
    num_chunks = dim // _LANES
    has_bias = bias is not None
    bias = jnp.zeros((dim,), jnp.float32) if bias is None else bias
    kernel = functools.partial(
        _conv_kernel,
        num_chunks=num_chunks,
        num_seqs=num_seqs,
        history=history,
        silu=silu,
        has_bias=has_bias,
    )
    x_block = x_offset // _LANES
    out, new_state = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((num_tokens, dim), projected_t.dtype),
            jax.ShapeDtypeStruct(conv_state.shape, conv_state.dtype),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=5,
            grid=(num_tokens // bt,),
            in_specs=[
                pl.BlockSpec(
                    (_LANES, bt),
                    functools.partial(lambda c, i, *_: (c, i), x_block + c),
                )
                for c in range(num_chunks)
            ]
            + [
                pl.BlockSpec((history + 1, dim), lambda i, *_: (0, 0)),
                pl.BlockSpec((1, dim), lambda i, *_: (0, 0)),
                pl.BlockSpec(memory_space=pl.ANY),
            ],
            out_specs=(
                pl.BlockSpec((bt, dim), lambda i, *_: (i, 0)),
                pl.BlockSpec(memory_space=pl.ANY),
            ),
            scratch_shapes=conv_scratch_shapes(bt, dim, num_seqs),
        ),
        input_output_aliases={5 + num_chunks + 2: 1},
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=_vmem_bytes(bt, dim, num_seqs) + (4 << 20),
        ),
        interpret=interpret,
        name="mamba2_conv_pallas",
    )(
        *conv_block_scalars(
            query_start_loc,
            state_slots,
            read_window,
            write_window,
            total_tokens,
            num_slots=num_slots,
            num_tokens=num_tokens,
            block_tokens=bt,
            history=history,
        ),
        *([projected_t] * num_chunks),
        weight.astype(jnp.float32),
        bias.astype(jnp.float32).reshape(1, dim),
        conv_state,
    )
    return out, new_state
