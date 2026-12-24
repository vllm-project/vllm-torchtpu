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
"""The output rows of ``ops/sconv.py:sharded_short_conv``, same arithmetic.

Per row ``t`` of the token shard and lag ``l`` (fp32, in lag order):

    s_l = x[t - l]                       if offset[t] >= l (rows before the
                                          shard from ``previous``)
        = carried[seq[t], K - 1 - l + offset[t]]   otherwise
    y   = bf16(valid[t] * (x[t] + sum_l taps[l] * s_l) / sqrt(K + 1))

A grid of row tiles over all channels: a tile also reads the 16 rows before it
(the shard's first tile reads ``previous`` instead), so a lag is a sublane roll
of that window, one 128-lane column at a time. Only a tile where a request
starts reads carried rows, picked by a one-hot matmul of the per-request rows
(one nonzero product per output: exact, though a zero may lose its sign).
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_LANES = 128
# Rows before a tile that its lags may read: one bf16 sublane tile.
_HALO = 16
# Rows per grid step: 128-row tiles of all 4608 channels ran 25% faster than
# 64-row tiles of 1152 channels on a 512-row shard (grid-step overhead).
_MAX_TILE_ROWS = 128
_MAX_CHANNELS = 8192


def _tile_rows(rows: int) -> int:
    tile = _MAX_TILE_ROWS
    while rows % tile:
        tile //= 2
    return tile


def supports(rows: int, channels: int, history: int) -> bool:
    """Whether the kernel takes a ``[rows, channels]`` shard."""
    return (
        rows % _HALO == 0
        and channels % _LANES == 0
        and channels <= _MAX_CHANNELS
        and 0 < history < _HALO
    )


def _kernel(
    x_ref,
    before_ref,
    previous_ref,
    carried_ref,
    taps_ref,
    seq_ref,
    offset_ref,
    valid_ref,
    y_ref,
    *,
    history: int,
):
    rows, channels = x_ref.shape
    first = pl.program_id(0) == 0
    seq = seq_ref[:, :1]
    offset = offset_ref[:, :1]
    valid = valid_ref[:, :1] != 0
    num_carried = carried_ref.shape[0]

    def column(c: int, with_state: bool) -> None:
        cols = slice(c * _LANES, (c + 1) * _LANES)
        before = jnp.where(first, previous_ref[:, cols], before_ref[:, cols])
        x = x_ref[:, cols].astype(jnp.float32)
        window = jnp.concatenate([before.astype(jnp.float32), x], axis=0)
        taps = taps_ref[:, cols].astype(jnp.float32)
        acc = x + taps[0:1] * x
        for lag in range(1, history + 1):
            # Rows _HALO .. of the window rolled down by `lag`: no wrap reaches
            # them.
            shifted = pltpu.roll(window, lag, 0)[_HALO:]
            if with_state:
                in_window = offset >= lag
                state = jnp.where(in_window, -1, seq * history + history - lag + offset)
                iota = jax.lax.broadcasted_iota(jnp.int32, (rows, num_carried), 1)
                picked = jnp.dot(
                    (state == iota).astype(carried_ref.dtype),
                    carried_ref[:, cols],
                    preferred_element_type=jnp.float32,
                )
                shifted = jnp.where(in_window, shifted, picked)
            acc = acc + taps[lag : lag + 1] * shifted
        y = acc / math.sqrt(history + 2)
        y_ref[:, cols] = jnp.where(valid, y, 0).astype(y_ref.dtype)

    def run(with_state: bool) -> None:
        for c in range(channels // _LANES):
            column(c, with_state)

    # Most tiles start no request: none of their rows reads a carried row.
    needs_state = jnp.min(offset) < history
    pl.when(needs_state)(functools.partial(run, True))
    pl.when(jnp.logical_not(needs_state))(functools.partial(run, False))


def sharded_conv_rows(
    x: jax.Array,
    previous: jax.Array,
    carried: jax.Array,
    taps: jax.Array,
    seq: jax.Array,
    offset: jax.Array,
    valid: jax.Array,
    *,
    interpret: bool = False,
) -> jax.Array:
    """The conv's output rows ``[R, C]`` in ``x``'s dtype.

    Args:
      x: the shard's inputs ``[R, C]``.
      previous: the ``history`` input rows before the shard ``[history, C]``.
      carried: each request's carried inputs ``[S, history, C]`` (zero for a
        request without state), in ``x``'s dtype.
      taps: ``[history + 1, C]`` by lag.
      seq, offset, valid: per row, its request, its position in the request,
        and whether it is a real token, ``[R]`` int32 / bool.
    """
    rows, channels = x.shape
    num_seqs, history, _ = carried.shape
    if not supports(rows, channels, history):
        raise ValueError(f"Shard {x.shape} with {history} carried rows.")

    def lanes(v: jax.Array) -> jax.Array:
        return jnp.broadcast_to(v.astype(jnp.int32)[:, None], (rows, _LANES))

    prev = jnp.zeros((_HALO, channels), x.dtype).at[_HALO - history :].set(previous)
    tile = _tile_rows(rows)
    halos_per_tile = tile // _HALO
    row_spec = pl.BlockSpec((tile, channels), lambda i: (i, 0))
    int_spec = pl.BlockSpec((tile, _LANES), lambda i: (i, 0))
    return pl.pallas_call(
        functools.partial(_kernel, history=history),
        out_shape=jax.ShapeDtypeStruct((rows, channels), x.dtype),
        grid=(rows // tile,),
        in_specs=[
            row_spec,
            pl.BlockSpec(
                (_HALO, channels),
                lambda i: (jnp.maximum(i * halos_per_tile - 1, 0), 0),
            ),
            pl.BlockSpec((_HALO, channels), lambda i: (0, 0)),
            pl.BlockSpec((num_seqs * history, channels), lambda i: (0, 0)),
            pl.BlockSpec((history + 1, channels), lambda i: (0, 0)),
            int_spec,
            int_spec,
            int_spec,
        ],
        out_specs=row_spec,
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        cost_estimate=pl.CostEstimate(
            flops=rows * channels * (4 * history + 4),
            transcendentals=0,
            bytes_accessed=2 * x.size * x.dtype.itemsize
            + carried.size * carried.dtype.itemsize,
        ),
        interpret=interpret,
    )(
        x,
        x,
        prev,
        carried.reshape(num_seqs * history, channels),
        taps,
        lanes(seq),
        lanes(offset),
        lanes(valid),
    )
