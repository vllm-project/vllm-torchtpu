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
"""Row tiles for the Qwen3.5 kernels that tile their token rows in VMEM."""

import jax
import jax.numpy as jnp

from vllm_torchtpu.math_utils import largest_divisor

# Rows per sublane group: a row block other than the full dimension must be a
# multiple of it.
SUBLANE = 8


def row_tile(rows: int, cap: int) -> tuple[int, int]:
    """The row block of a kernel that tiles ``rows`` in VMEM blocks of at most
    ``cap`` rows, and the row count padded to a multiple of it.

    Up to 8 rows take one block of all rows (a block equal to the full
    dimension is always legal). More rows are padded to a multiple of 8, which
    adds nothing when they are one already, and the block is the largest
    multiple of 8 up to ``cap`` that divides the padded count, so no block
    holds more than ``max(cap, 8)`` rows. The caller pads its inputs to the
    padded count (:func:`pad_rows`) and slices its outputs back to ``rows``.
    """
    if rows <= SUBLANE:
        return rows, rows
    padded = -(-rows // SUBLANE) * SUBLANE
    if padded <= cap:
        return padded, padded
    groups = largest_divisor(padded // SUBLANE, max(cap // SUBLANE, 1))
    return SUBLANE * groups, padded


def pad_rows(padded: int, *arrays: jax.Array) -> tuple[jax.Array, ...]:
    """Zero-pad the leading (row) axis of each array to ``padded`` rows."""
    return tuple(
        jnp.pad(a, ((0, padded - a.shape[0]),) + ((0, 0),) * (a.ndim - 1))
        if a.shape[0] != padded
        else a
        for a in arrays
    )


def trim_rows(rows: int, *arrays: jax.Array) -> tuple[jax.Array, ...]:
    """Drop the rows :func:`pad_rows` added: the first ``rows`` of each array."""
    return tuple(a[:rows] if a.shape[0] != rows else a for a in arrays)
