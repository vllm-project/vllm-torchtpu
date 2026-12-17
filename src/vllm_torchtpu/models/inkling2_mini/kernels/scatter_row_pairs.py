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
"""Overwrite a few row pairs of a large array in place, one DMA per pair.

Pairs, not single rows: a 16-bit array packs two rows per 32-bit sublane
word, the smallest unit a DMA into it can address.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def scatter_row_pairs(
    dst: jax.Array, rows: jax.Array, pairs: jax.Array, *, interpret: bool = False
) -> jax.Array:
    """``dst`` with ``dst[2 * p : 2 * p + 2] = rows[2 * i : 2 * i + 2]`` for
    every ``p = pairs[i] >= 0``.

    The non-negative ``pairs`` must be distinct and below ``len(dst) // 2``
    (not checked at run time: the kernel runs without DMA bounds checks).
    Every other row of ``dst`` is left in place (the output aliases ``dst``),
    so the cost is the ``len(pairs)`` copies, independent of ``len(dst)``.
    """
    num_pairs = pairs.shape[0]
    if (
        dst.ndim != 2
        or dst.shape[0] % 2
        or rows.shape != (2 * num_pairs, dst.shape[1])
        or pairs.ndim != 1
    ):
        raise ValueError(
            f"Rows {rows.shape} and pairs {pairs.shape} do not fit {dst.shape}."
        )

    def kernel(pair_ref, rows_ref, dst_ref, out_ref, sems):
        del dst_ref
        copies = []
        for i in range(num_pairs):
            pair = pair_ref[i]
            copy = pltpu.make_async_copy(
                rows_ref.at[pl.ds(2 * i, 2)],
                out_ref.at[pl.ds(pl.multiple_of(2 * jnp.maximum(pair, 0), 2), 2)],
                sems.at[i],
            )
            pl.when(pair >= 0)(copy.start)
            copies.append((pair >= 0, copy))
        for write, copy in copies:
            pl.when(write)(copy.wait)

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(dst.shape, dst.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=[
                pl.BlockSpec(rows.shape, lambda i, pairs: (0, 0)),
                pl.BlockSpec(memory_space=pl.ANY),
            ],
            out_specs=pl.BlockSpec(memory_space=pl.ANY),
            scratch_shapes=[pltpu.SemaphoreType.DMA((num_pairs,))],
        ),
        input_output_aliases={2: 0},
        # One small DMA per pair, each waited on under the predicate that
        # started it. With the checks off, the contract above (pairs distinct
        # and in range) is not checked at run time.
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True, disable_semaphore_checks=True
        ),
        interpret=interpret,
    )(pairs.astype(jnp.int32), rows, dst)
