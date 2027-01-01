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

from collections.abc import Sequence

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from vllm_torchtpu.kernels.gdn.v3 import config


def _window_at(lhs: jax.Array, start: jax.Array, num_starts: int, size: int):
    """lhs[s, start[s] : start[s] + size] for start in [0, num_starts).

    A select tree over the bits of start, highest first: each level keeps
    the rows the remaining bits can still reach, so it selects
    O(num_starts + size * log(num_starts)) rows instead of one window per
    candidate start.
    """
    num_bits = max(num_starts - 1, 0).bit_length()
    rows = (1 << num_bits) - 1 + size
    if lhs.shape[1] < rows:
        pad = [(0, 0)] * lhs.ndim
        pad[1] = (0, rows - lhs.shape[1])
        lhs = jnp.pad(lhs, pad)
    window = lhs[:, :rows]
    for bit in reversed(range(num_bits)):
        step = 1 << bit
        rows = step - 1 + size
        window = jnp.where(
            (start >> bit) & 1 == 1, window[:, step : step + rows], window[:, :rows]
        )
    return window


def _window_from_rows(
    prev: jax.Array, rows_ref: jax.Ref, starts: Sequence[jax.Array], size: int
) -> jax.Array:
    """lhs[s, starts[s] : starts[s] + size] for lhs = concat([prev, rows], 1).

    Each row is one load at a dynamic offset of the untiled row axis, or one
    of prev's rows for a window starting inside them.
    """
    num_prev = prev.shape[1]
    windows = []
    for s, start in enumerate(starts):
        rows = []
        for i in range(size):
            idx = start + i
            row = rows_ref[s, pl.ds(jnp.maximum(idx - num_prev, 0), 1)]
            row = row.astype(prev.dtype)
            for j in range(num_prev):
                row = jnp.where(idx == j, prev[s, j : j + 1], row)
            rows.append(row)
        windows.append(jnp.concat(rows, axis=0))
    return jnp.stack(windows)


def causal_conv1d(
    real_sizes: jax.Array,  # [seq]
    lhs: jax.Array,  # [seq, chunk, q, dim_size]
    conv_weight: jax.Array,  # [prev_kernel_size, 1, dim_size]
    conv_bias: jax.Array | None,  # [dim_size]
    cfg: config.GDNConfig,
    rows_ref: jax.Ref | None = None,
    row_counts: Sequence[jax.Array] | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Perform causal Conv1D. Returns Conv1D output and convolution states.

    States are [seq, window_size, prev_kernel_size, q, dim_size]: checkpoint
    w holds the last prev_kernel_size inputs ending at token
    `chunk_size - window_size + w`, clamped to the last real token, i.e. the
    state a sequence resuming right after that token must start from.

    With `rows_ref`, the VMEM rows lhs holds after its prev_kernel_size state
    rows, and `row_counts`, `real_sizes` as one scalar per sequence, each
    checkpoint is read from `rows_ref` at the sequence's row offset rather
    than selected out of lhs.
    """

    assert lhs.ndim == 4

    out_list = []

    for c_idx in range(cfg.chunk_size):
        out = jnp.zeros((cfg.seq_tile_size, 1, cfg.dim_size), jnp.float32)

        end_idx = c_idx + cfg.prev_kernel_size
        start_idx = 1 + end_idx - cfg.kernel_size
        for k in range(cfg.kernel_size):
            lhs_curr = lhs[:, start_idx + k]
            out += lhs_curr * conv_weight[k : k + 1]

        if conv_bias is not None:
            out += conv_bias.reshape(1, 1, -1)

        out_list.append(out)

    # Last prev_kernel_size elements needs to be returned as conv_state. However,
    # real_sizes may be smaller than chunk_size, so the window ends at the
    # last real token instead. NOTE: lhs[:, : prev_kernel_size] can be skipped
    # since they were loaded from previous conv states.
    real_sizes = real_sizes.reshape(-1, 1, 1, 1)
    state_list = []
    for w_idx in range(cfg.window_size):
        last_row = 1 + cfg.chunk_size - cfg.window_size + w_idx
        # Checkpoint of sequences whose last real token is at or past this
        # window position; shorter ones start their window at real_sizes.
        new_conv_state = lhs[:, last_row : last_row + cfg.prev_kernel_size]
        if last_row > 1 and rows_ref is not None:
            assert row_counts is not None
            starts = [
                jnp.where((n >= 1) & (n < last_row), n, last_row) for n in row_counts
            ]
            new_conv_state = _window_from_rows(
                lhs[:, : cfg.prev_kernel_size],
                rows_ref,
                starts,
                cfg.prev_kernel_size,
            )
        elif last_row > 1:
            shorter = (real_sizes >= 1) & (real_sizes < last_row)
            start = jnp.where(shorter, real_sizes, 0)
            window = _window_at(lhs, start, last_row, cfg.prev_kernel_size)
            new_conv_state = jnp.where(shorter, window, new_conv_state)
        state_list.append(new_conv_state)

    return jnp.stack(out_list, axis=1), jnp.stack(state_list, axis=1)


def causal_conv1d_columns(
    real_size: jax.Array,  # scalar
    prev_conv_state: jax.Array,  # [prev_kernel_size, 1, dim_size]
    columns_ref: jax.Ref,  # [dim_size // lanes, rows, lanes]
    first_row: int,
    conv_weight_ref: jax.Ref,  # [kernel_size, 1, dim_size]
    conv_bias: jax.Array | None,  # [dim_size]
    cfg: config.GDNConfig,
) -> tuple[list[jax.Array], jax.Array]:
    """`causal_conv1d` of one sequence tile laid out in columns.

    Column c of tile row r is columns_ref[c, first_row + r]
    (`vmem_ldst.rows_to_columns`). The state rows are stored into the
    prev_kernel_size rows just before them, so each tap is one load at a
    sublane offset, and a checkpoint is one strided load across the columns.

    Returns:
        The output as [chunk_size, lanes] columns, and the conv states as
        [1, window_size, prev_kernel_size, 1, dim_size].
    """
    num_cols, num_rows, lanes = columns_ref.shape
    prev = cfg.prev_kernel_size
    assert first_row >= prev, "the state rows must fit in the row-group headroom"
    assert num_cols * lanes == cfg.dim_size
    flat = columns_ref.reshape(num_cols * num_rows, lanes)
    for j in range(prev):
        state_row = prev_conv_state[j].reshape(num_cols, lanes)
        flat[pl.ds(first_row - prev + j, num_cols, stride=num_rows)] = state_row

    out_list = []
    for col in range(num_cols):
        lane_slice = pl.ds(col * lanes, lanes)
        out = jnp.zeros((cfg.chunk_size, lanes), jnp.float32)
        for k in range(cfg.kernel_size):
            lhs_curr = columns_ref[col, pl.ds(first_row - prev + k, cfg.chunk_size)]
            weight = conv_weight_ref[k, :, lane_slice].astype(jnp.float32)
            out += lhs_curr * weight
        if conv_bias is not None:
            out += conv_bias[col * lanes : (col + 1) * lanes].reshape(1, -1)
        out_list.append(out)

    # As `causal_conv1d`: checkpoint w ends at token
    # chunk_size - window_size + w, or at the last real token before it.
    state_list = []
    for w_idx in range(cfg.window_size):
        last_row = 1 + cfg.chunk_size - cfg.window_size + w_idx
        shorter = (real_size >= 1) & (real_size < last_row)
        start = first_row - prev + jnp.where(shorter, real_size, last_row)
        rows = [
            flat[pl.ds(start + j, num_cols, stride=num_rows)].reshape(1, -1)
            for j in range(prev)
        ]
        state_list.append(jnp.stack(rows))
    return out_list, jnp.stack(state_list)[None]
