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
"""Relative position bias of a run of consecutive queries over a key window.

``bias[s, h, c, k] = rel_states[s, h, c] @ rel_proj[:, shift[s] + c - k]``,
0 where that column is outside ``[0, E)``: query ``c`` of segment ``s`` sits
``shift[s] + c`` positions after key 0 of the segment's window. Per tile, one
matmul against the reversed, zero-padded ``rel_proj`` followed by one strided
``pltpu.roll`` (row ``c`` moved by ``c`` more than row 0, the relative shift of
Transformer-XL) and one uniform roll by the segment offset, in VMEM; in XLA
the row-dependent shift lowers to loops over flattened copies. The bias keeps
the fp32 accumulator of the bf16 inputs, where transformers rounds it to bf16.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _kernel(
    roll_ref: jax.Ref,
    rel_ref: jax.Ref,
    proj_ref: jax.Ref,
    o_ref: jax.Ref,
    *,
    num_keys: int,
) -> None:
    roll = roll_ref[pl.program_id(0)]
    for h in range(rel_ref.shape[0]):
        g = jnp.dot(
            rel_ref[h],
            proj_ref[...],
            preferred_element_type=jnp.float32,
        )
        if g.shape[0] > 1:
            # Mosaic rotates with a stride only by a static amount.
            g = pltpu.roll(g, 0, 1, stride=1, stride_axis=0)
        o_ref[h] = pltpu.roll(g, roll, 1)[:, :num_keys]


def relative_bias(
    rel_states: jax.Array,
    rel_proj: jax.Array,
    shift: jax.Array,
    *,
    num_keys: int,
    max_shift: int,
    interpret: bool = False,
) -> jax.Array:
    """Returns the fp32 bias ``[S, H, C, num_keys]`` of the bf16-rounded
    inputs (HF computes ``rel_states @ rel_proj`` in bf16).

    Args:
      rel_states: ``[S, H, C, R]``.
      rel_proj: ``[R, E]``.
      shift: ``[S]`` int32; rows of segments with ``shift > max_shift`` are
        garbage (for masked segments).
      num_keys: key window size.
      max_shift: upper bound of the live ``shift`` values.
      interpret: run on the host, for tests without a TPU.
    """
    num_segments, num_heads, rows, rank = rel_states.shape
    rel_extent = rel_proj.shape[1]
    # Column x of the padded matrix holds rel_proj[:, pad + E - 1 - x], and
    # bias[c, k] reads column k + pad + E - 1 - shift - c, inside [0, width)
    # for every live (shift, c, k): no wrap-around reaches real columns.
    pad = max(0, max_shift + rows - rel_extent)
    width = -(-(num_keys + pad + rel_extent - 1) // 128) * 128
    proj = jnp.pad(
        rel_proj.astype(jnp.bfloat16)[:, ::-1],
        ((0, 0), (pad, width - pad - rel_extent)),
    )
    roll = jnp.mod(shift - pad - rel_extent + 1, width).astype(jnp.int32)
    return pl.pallas_call(
        functools.partial(_kernel, num_keys=num_keys),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(num_segments,),
            in_specs=[
                pl.BlockSpec((None, num_heads, rows, rank), lambda s, _: (s, 0, 0, 0)),
                pl.BlockSpec((rank, width), lambda s, _: (0, 0)),
            ],
            out_specs=pl.BlockSpec(
                (None, num_heads, rows, num_keys), lambda s, _: (s, 0, 0, 0)
            ),
        ),
        out_shape=jax.ShapeDtypeStruct(
            (num_segments, num_heads, rows, num_keys), jnp.float32
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interpret,
    )(roll, rel_states.astype(jnp.bfloat16), proj)
