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
"""Pallas kernel for the indexer's token rows: :func:`kpool.expand_packed_pools`
plus the padding-row fill, written in one pass.

Output lane block ``j`` (columns ``[128 j, 128 j + 128)``) holds the
``128 / kpool`` pools from ``128 j / kpool`` on, all in one lane block of the
packed ids (for kpool 4: pools ``[32 j, 32 j + 32)`` of lane block ``j // 4``),
so each block is one in-vreg lane gather of the packed ids and a few vector
ops: no ``[T, P, kpool]`` intermediate and no relayout.

Integer ops of the same values: the output equals the XLA expansion.
"""

import functools

import jax
import jax.experimental.pallas as pl
import jax.experimental.pallas.tpu as pltpu
import jax.numpy as jnp

from vllm_torchtpu.kernels.glm53_dsa import kpool

_LANES = 128
# Rows per grid step.
_BLOCK_ROWS = 256


def supports(num_rows: int, selected: int, width: int, kpool_size: int) -> bool:
    """Whether the kernel takes this shape: whole row blocks and lane blocks,
    and the history fitting the width."""
    return (
        num_rows % _BLOCK_ROWS == 0
        and selected % _LANES == 0
        and width % _LANES == 0
        and _LANES % kpool_size == 0
        and width >= selected * kpool_size + kpool_size - 1
    )


def _expand_kernel(packed_ref, row_ref, out_ref, *, kpool_size: int):
    # packed_ref: i32[rows, selected]; row_ref: i32[rows, 1] (position, or
    # -2 for a padding row); out_ref: i32[rows, width].
    rows, selected = packed_ref.shape
    width = out_ref.shape[1]
    pos = row_ref[...]
    count = jnp.sum(
        (packed_ref[...] != kpool.PACKED_POOL_NONE).astype(jnp.int32),
        axis=1,
        keepdims=True,
    )
    # A padding row keeps no history: `valid` replaces the whole row.
    history_end = jnp.where(pos == -2, 0, count * kpool_size)
    tail_start = jnp.maximum(pos + 1, 0) // kpool_size * kpool_size
    tail_count = jnp.maximum(pos + 1, 0) - tail_start
    lane = jax.lax.broadcasted_iota(jnp.int32, (rows, _LANES), 1)
    pools_per_block = _LANES // kpool_size
    for j in range(width // _LANES):
        column = j * _LANES + lane
        tail_offset = column - history_end
        is_tail = (tail_offset >= 0) & (tail_offset < tail_count)
        value = jnp.where(is_tail, tail_start + tail_offset, -1)
        if j * _LANES < selected * kpool_size:
            src = j * pools_per_block // _LANES * _LANES
            pools = jnp.take_along_axis(
                packed_ref[:, src : src + _LANES],
                j * pools_per_block % _LANES + lane // kpool_size,
                axis=1,
            )
            history = pools * kpool_size + lane % kpool_size
            value = jnp.where(column < history_end, history, value)
        if j == 0:
            # Sparse MLA needs at least one key per row: padding rows read 0.
            value = jnp.where((pos == -2) & (lane == 0), 0, value)
        out_ref[:, j * _LANES : (j + 1) * _LANES] = value


@functools.partial(jax.jit, static_argnames=("kpool_size", "width", "interpret"))
def expand_rows(
    packed: jax.Array,  # i32[T, P] from kpool.pack_pools
    positions: jax.Array,  # i32[T]
    valid: jax.Array,  # bool[T]: rows of the step's real tokens
    *,
    kpool_size: int,
    width: int,
    interpret: bool = False,
) -> jax.Array:
    """``where(valid, expand_packed_pools(packed, positions), [0, -1, ...])``."""
    num_rows, selected = packed.shape
    if not supports(num_rows, selected, width, kpool_size):
        raise ValueError(
            f"expand_rows does not take {num_rows} rows of {selected} pools "
            f"into width {width} (kpool {kpool_size})"
        )
    row_info = jnp.where(valid, jnp.maximum(positions, -1), -2)[:, None]
    return pl.pallas_call(
        functools.partial(_expand_kernel, kpool_size=kpool_size),
        grid=(num_rows // _BLOCK_ROWS,),
        in_specs=[
            pl.BlockSpec((_BLOCK_ROWS, selected), lambda i: (i, 0)),
            pl.BlockSpec((_BLOCK_ROWS, 1), lambda i: (i, 0)),
        ],
        out_specs=pl.BlockSpec((_BLOCK_ROWS, width), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((num_rows, width), jnp.int32),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        name="glm53_dsa_expand_rows",
        interpret=interpret,
    )(packed.astype(jnp.int32), row_info.astype(jnp.int32))
