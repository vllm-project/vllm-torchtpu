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

"""KDA's gated output norm, `o_norm(o) * sigmoid(gate)`, as one Pallas pass.

The XLA form of the same math (`kda_attention_op._gated_output_norm`) splits
into a sum-of-squares fusion that writes a lane-sparse [T, H] array and a
second pass over o and the gate; at prefill sizes that is ~3x this kernel.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Rows per block, in VMEM bytes of one bf16 operand block (heads padded to
# the 8-sublane tile): 1024 GLM-5.3 TP8 rows (8 heads x 128) are 2 MiB.
_BLOCK_BYTES = 2 * 1024 * 1024
_MAX_ROWS = 1024


def _kernel(total_ref, o_ref, gate_ref, weight_ref, out_ref, *, eps, rows):
    x = o_ref[...].astype(jnp.float32)  # [rows, H, V]
    row = pl.program_id(0) * rows + jax.lax.broadcasted_iota(jnp.int32, x.shape, 0)
    # Rows past the step's tokens hold whatever the buffer held.
    valid = row < total_ref[0]
    x = jnp.where(valid, x, 0.0)
    x = x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + eps)
    normed = (x * weight_ref[...]).astype(out_ref.dtype).astype(jnp.float32)
    gate = jnp.where(valid, gate_ref[...].astype(jnp.float32), 0.0)
    out_ref[...] = (normed * jax.nn.sigmoid(gate)).astype(out_ref.dtype)


def gated_output_norm(
    output: jax.Array,  # [T, H, V]
    output_gate: jax.Array,  # [T, H * V], raw
    norm_weight: jax.Array,  # [V]
    eps: float,
    total_tokens: jax.Array,  # int32 scalar; rows at or past it come out zero
) -> jax.Array:
    """Per-head RMSNorm of `output`, scaled by `norm_weight`, times sigmoid(gate)."""
    num_tokens, num_heads, head_dim = output.shape
    padded_heads = pl.cdiv(num_heads, 8) * 8
    row_bytes = padded_heads * head_dim * jnp.dtype(output.dtype).itemsize
    rows = min(num_tokens, _MAX_ROWS, max(8, _BLOCK_BYTES // row_bytes))
    block = pl.BlockSpec((rows, num_heads, head_dim), lambda i, total: (i, 0, 0))
    return pl.pallas_call(
        functools.partial(_kernel, eps=eps, rows=rows),
        out_shape=jax.ShapeDtypeStruct(output.shape, output.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(pl.cdiv(num_tokens, rows),),
            in_specs=[
                block,
                block,
                pl.BlockSpec((1, 1, head_dim), lambda i, total: (0, 0, 0)),
            ],
            out_specs=block,
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        name="kda_gated_output_norm",
    )(
        jnp.reshape(total_tokens, (1,)).astype(jnp.int32),
        output,
        output_gate.reshape(output.shape),
        norm_weight.astype(jnp.float32).reshape(1, 1, head_dim),
    )
