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
"""Causal short convolution ``y = x + conv(x)`` of a ragged batch, one pass.

``y_t = x_t + sum_{lag < K} taps[lag] * x_{t - lag}`` in fp32 for every token,
where the inputs before a request's first token come from its carried state
(``prev``). Each (row block, channel block) tile computes every row from
static shifts of the block and a 16-row halo before it, then recomputes the
first ``K - 1`` rows of each request starting in the tile with the request's
state rows, in VMEM; XLA would instead write an fp32 accumulator per lag.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_HALO = 16
_ROW_BLOCKS = (256, 128, 64, 32, 16)
_COL_BLOCKS = (2048, 1024, 512, 256, 128)


def supports(num_tokens: int, channels: int, kernel_size: int) -> bool:
    """Whether ``short_conv`` tiles these shapes."""
    return num_tokens % _HALO == 0 and channels % 128 == 0 and kernel_size <= _HALO


def _kernel(
    starts_ref: jax.Ref,
    ends_ref: jax.Ref,
    total_ref: jax.Ref,
    x_ref: jax.Ref,
    halo_ref: jax.Ref,
    prev_ref: jax.Ref,
    taps_ref: jax.Ref,
    o_ref: jax.Ref,
    ext_ref: jax.Ref,
    acc_ref: jax.Ref,
    *,
    num_seqs: int,
) -> None:
    rows, _ = x_ref.shape
    kernel_size = taps_ref.shape[0]
    history = kernel_size - 1
    row0 = pl.program_id(0) * rows
    taps = taps_ref[...]
    ext_ref[:_HALO] = halo_ref[...].astype(jnp.float32)
    ext_ref[_HALO:] = x_ref[...].astype(jnp.float32)
    # Rows whose shifts reach before their request are recomputed below, so
    # the halo of the first block (rows 0..15 again) is never used.
    xf = ext_ref[_HALO:]
    acc = xf + taps[0:1] * xf
    for lag in range(1, kernel_size):
        acc = acc + taps[lag : lag + 1] * ext_ref[_HALO - lag : _HALO - lag + rows]
    acc_ref[...] = acc

    def fix_request(r: jax.Array, carry: None) -> None:
        start, end = starts_ref[r], ends_ref[r]
        for offset in range(history):
            t = start + offset

            @pl.when((t < end) & (t >= row0) & (t < row0 + rows))
            def _(offset: int = offset, t: jax.Array = t) -> None:
                local = _HALO + t - row0
                x_t = ext_ref[pl.ds(local, 1)]
                out = x_t + taps[0:1] * x_t
                for lag in range(1, kernel_size):
                    if lag <= offset:
                        src = ext_ref[pl.ds(local - lag, 1)]
                    else:
                        # Row history - lag + offset of the request's state.
                        src = prev_ref[pl.ds(r * history + history - lag + offset, 1)]
                    out = out + taps[lag : lag + 1] * src
                acc_ref[pl.ds(local - _HALO, 1)] = out

        return carry

    jax.lax.fori_loop(0, num_seqs, fix_request, None)
    row = row0 + jax.lax.broadcasted_iota(jnp.int32, acc_ref.shape, 0)
    o_ref[...] = jnp.where(row < total_ref[0], acc_ref[...], 0).astype(o_ref.dtype)


def short_conv(
    x: jax.Array,
    prev: jax.Array,
    taps: jax.Array,
    starts: jax.Array,
    ends: jax.Array,
    total: jax.Array,
    *,
    interpret: bool = False,
) -> jax.Array:
    """Returns ``y [T, C]`` in ``x.dtype``; rows from ``total`` on are 0.

    Args:
      x: ``[T, C]``; see ``supports`` for the tiled shapes.
      prev: fp32 ``[S * (K - 1), C]``: rows ``r * (K - 1) + k`` the inputs
        before request ``r``, oldest first (zeros for no context).
      taps: fp32 ``[K, C]`` by lag (``taps[0]`` on the current token).
      starts, ends: ``[S]`` int32 token range of each request (empty for
        padding requests).
      total: ``[1]`` int32 count of real tokens.
      interpret: run on the host, for tests without a TPU.
    """
    num_tokens, channels = x.shape
    kernel_size = taps.shape[0]
    num_seqs = starts.shape[0]
    if not supports(num_tokens, channels, kernel_size):
        raise ValueError(f"short_conv does not tile x {x.shape}, K {kernel_size}.")
    rows = next(b for b in _ROW_BLOCKS if num_tokens % b == 0)
    cols = next(b for b in _COL_BLOCKS if channels % b == 0)
    halo_blocks = rows // _HALO
    grid = (num_tokens // rows, channels // cols)
    return pl.pallas_call(
        functools.partial(_kernel, num_seqs=num_seqs),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=grid,
            in_specs=[
                pl.BlockSpec((rows, cols), lambda i, j, *_: (i, j)),
                pl.BlockSpec(
                    (_HALO, cols),
                    lambda i, j, *_: (jnp.maximum(i * halo_blocks - 1, 0), j),
                ),
                pl.BlockSpec((prev.shape[0], cols), lambda i, j, *_: (0, j)),
                pl.BlockSpec((kernel_size, cols), lambda i, j, *_: (0, j)),
            ],
            out_specs=pl.BlockSpec((rows, cols), lambda i, j, *_: (i, j)),
            scratch_shapes=[
                pltpu.VMEM((rows + _HALO, cols), jnp.float32),
                pltpu.VMEM((rows, cols), jnp.float32),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel")
        ),
        interpret=interpret,
    )(starts, ends, total, x, x, prev, taps)


# Steps up to this many tokens (decode and small mixed batches) run as one
# row tile, in channel tiles of at most _STEP_TILE_ELEMS elements.
_STEP_MAX_TOKENS = 256
_STEP_TILE_ELEMS = 512 * 1024


def step_supports(num_tokens: int, channels: int, kernel_size: int) -> bool:
    """Whether ``short_conv_step`` takes these shapes (one row tile)."""
    return (
        channels % 128 == 0 and num_tokens <= _STEP_MAX_TOKENS and kernel_size <= _HALO
    )


def _step_kernel(
    starts_ref: jax.Ref,
    ends_ref: jax.Ref,
    read_slots_ref: jax.Ref,
    write_slots_ref: jax.Ref,
    total_ref: jax.Ref,
    x_ref: jax.Ref,
    taps_ref: jax.Ref,
    pool_hbm_ref: jax.Ref,
    o_ref: jax.Ref,
    pool_out_ref: jax.Ref,
    ext_ref: jax.Ref,
    acc_ref: jax.Ref,
    old_ref: jax.Ref,
    new_ref: jax.Ref,
    sem: jax.Ref,
    *,
    num_seqs: int,
    chan_offset: int,
) -> None:
    del pool_out_ref  # Aliases pool_hbm_ref.
    rows, cols = x_ref.shape
    kernel_size = taps_ref.shape[0]
    history = kernel_size - 1
    col0 = chan_offset + pl.program_id(0) * cols

    def window(slot: jax.Array) -> jax.Ref:
        return pool_hbm_ref.at[slot, :, pl.ds(col0, cols)]

    def for_requests(slots_ref: jax.Ref, fn) -> None:
        def body(r: jax.Array, carry: None) -> None:
            slot = slots_ref[r]

            @pl.when(slot >= 0)
            def _() -> None:
                fn(r, slot)

            return carry

        jax.lax.fori_loop(0, num_seqs, body, None)

    def read(r: jax.Array, slot: jax.Array) -> pltpu.AsyncCopyDescriptor:
        return pltpu.make_async_copy(window(slot), old_ref.at[r], sem)

    old_ref[...] = jnp.zeros(old_ref.shape, old_ref.dtype)
    for_requests(read_slots_ref, lambda r, slot: read(r, slot).start())

    # Every row from shifts of x; the first rows of each request are redone
    # below with its state, so the zero halo is never used.
    taps = taps_ref[...]
    ext_ref[:_HALO] = jnp.zeros((_HALO, cols), jnp.float32)
    ext_ref[_HALO:] = x_ref[...].astype(jnp.float32)
    xf = ext_ref[_HALO:]
    acc = xf + taps[0:1] * xf
    for lag in range(1, kernel_size):
        acc = acc + taps[lag : lag + 1] * ext_ref[_HALO - lag : _HALO - lag + rows]
    acc_ref[...] = acc
    for_requests(read_slots_ref, lambda r, slot: read(r, slot).wait())

    def fix_request(r: jax.Array, carry: None) -> None:
        start, end = starts_ref[r], ends_ref[r]
        old = old_ref[r].astype(jnp.float32)  # [history, cols]
        for offset in range(history):
            t = start + offset

            @pl.when((t < end) & (t < rows))
            def _(offset: int = offset, t: jax.Array = t) -> None:
                x_t = ext_ref[pl.ds(_HALO + t, 1)]
                out = x_t + taps[0:1] * x_t
                for lag in range(1, kernel_size):
                    if lag <= offset:
                        src = ext_ref[pl.ds(_HALO + t - lag, 1)]
                    else:
                        k = history - lag + offset
                        src = old[k : k + 1]
                    out = out + taps[lag : lag + 1] * src
                acc_ref[pl.ds(t, 1)] = out

        return carry

    jax.lax.fori_loop(0, num_seqs, fix_request, None)
    row = jax.lax.broadcasted_iota(jnp.int32, acc_ref.shape, 0)
    o_ref[...] = jnp.where(row < total_ref[0], acc_ref[...], 0).astype(o_ref.dtype)

    def new_window(r: jax.Array, slot: jax.Array) -> pltpu.AsyncCopyDescriptor:
        return pltpu.make_async_copy(new_ref.at[r], window(slot), sem)

    def write(r: jax.Array, slot: jax.Array) -> None:
        # The last `history` inputs of [old window, x] of the request.
        start, end = starts_ref[r], ends_ref[r]
        query_len = end - start
        old = old_ref[r].astype(jnp.float32)
        out_rows = []
        for k in range(history):
            local = query_len - history + k
            from_x = ext_ref[pl.ds(_HALO + jnp.clip(start + local, 0, rows - 1), 1)]
            from_old = old[history - 1 : history]
            for kk in range(history - 1):
                from_old = jnp.where(query_len + k == kk, old[kk : kk + 1], from_old)
            out_rows.append(jnp.where(local >= 0, from_x, from_old))
        new_ref[r] = jnp.concatenate(out_rows, axis=0).astype(new_ref.dtype)
        new_window(r, slot).start()

    for_requests(write_slots_ref, write)
    for_requests(write_slots_ref, lambda r, slot: new_window(r, slot).wait())


def short_conv_step(
    x: jax.Array,
    pool: jax.Array,
    taps: jax.Array,
    starts: jax.Array,
    ends: jax.Array,
    read_slots: jax.Array,
    write_slots: jax.Array,
    total: jax.Array,
    *,
    chan_offset: int,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """One step of a stream over a batch in one row tile, state included.

    Reads each request's state rows from ``pool`` and writes its new ones
    (the last ``K - 1`` inputs) back in place, by DMA: no pass over the pool.
    Returns ``(y [T, C] in x.dtype, pool)``; rows from ``total`` on are 0.

    Args:
      x: ``[T, C]``; see ``step_supports``.
      pool: ``[num_slots, K - 1, D_total]``; this stream owns channels
        ``[chan_offset, chan_offset + C)``.
      taps: fp32 ``[K, C]`` by lag.
      starts, ends: ``[S]`` int32 token range of each request.
      read_slots: ``[S]`` int32 slot of each request's state, -1 for none
        (zeros); write_slots: slot to store the new state in, -1 for none.
      total: ``[1]`` int32 count of real tokens.
      interpret: run on the host, for tests without a TPU.
    """
    num_tokens, channels = x.shape
    kernel_size = taps.shape[0]
    history = kernel_size - 1
    num_seqs = starts.shape[0]
    if not step_supports(num_tokens, channels, kernel_size) or pool.shape[1] != history:
        raise ValueError(
            f"short_conv_step does not take x {x.shape}, pool {pool.shape}."
        )
    cols = next(
        b
        for b in _COL_BLOCKS
        if channels % b == 0 and num_tokens * b <= _STEP_TILE_ELEMS
    )
    return pl.pallas_call(
        functools.partial(_step_kernel, num_seqs=num_seqs, chan_offset=chan_offset),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=5,
            grid=(channels // cols,),
            in_specs=[
                pl.BlockSpec((num_tokens, cols), lambda j, *_: (0, j)),
                pl.BlockSpec((kernel_size, cols), lambda j, *_: (0, j)),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=[
                pl.BlockSpec((num_tokens, cols), lambda j, *_: (0, j)),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            scratch_shapes=[
                pltpu.VMEM((num_tokens + _HALO, cols), jnp.float32),
                pltpu.VMEM((num_tokens, cols), jnp.float32),
                pltpu.VMEM((num_seqs, history, cols), pool.dtype),
                pltpu.VMEM((num_seqs, history, cols), pool.dtype),
                pltpu.SemaphoreType.DMA,
            ],
        ),
        out_shape=(
            jax.ShapeDtypeStruct(x.shape, x.dtype),
            jax.ShapeDtypeStruct(pool.shape, pool.dtype),
        ),
        # The pool, after the 5 scalar-prefetch operands, x and taps.
        input_output_aliases={7: 1},
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interpret,
    )(starts, ends, read_slots, write_slots, total, x, taps, pool)
