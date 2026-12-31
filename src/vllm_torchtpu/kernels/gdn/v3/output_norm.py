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


def _kernel(scalars_ref, o_ref, *refs, eps, rows, first_row):
    *below_ref, gate_ref, weight_ref, out_ref = refs
    total = scalars_ref[0]
    below_end = scalars_ref[1] if below_ref else 0
    start = first_row + pl.program_id(0) * rows
    num_heads, head_dim = o_ref.shape[1:]

    def norm(x, gate):
        x = x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + eps)
        normed = (x * weight_ref[...]).astype(out_ref.dtype).astype(jnp.float32)
        return (normed * jax.nn.sigmoid(gate)).astype(out_ref.dtype)

    # The gate comes in [rows, H * V] blocks, the layout its projection writes.
    def gate():
        return gate_ref[...].reshape(rows, num_heads, head_dim).astype(jnp.float32)

    @pl.when(jnp.logical_and(start + rows <= total, below_end <= start))
    def _():
        out_ref[...] = norm(o_ref[...].astype(jnp.float32), gate())

    @pl.when(
        jnp.logical_and(
            start < total, jnp.logical_or(total < start + rows, start < below_end)
        )
    )
    def _():
        row = start + jax.lax.broadcasted_iota(jnp.int32, o_ref.shape, 0)
        x = o_ref[...]
        if below_ref:
            x = jnp.where(row < below_end, below_ref[0][...], x)
        x = x.astype(jnp.float32)
        # Rows past the step's tokens hold whatever the buffer held.
        valid = row < total
        x = jnp.where(valid, x, 0.0)
        out_ref[...] = norm(x, jnp.where(valid, gate(), 0.0))

    @pl.when(total <= start)
    def _():
        # A block of rows past the tokens: what the masked math gives a zero row.
        zeros = jnp.zeros((1, num_heads, head_dim), jnp.float32)
        out_ref[...] = jnp.broadcast_to(norm(zeros, zeros), out_ref.shape)


def gated_output_norm(
    output: jax.Array,  # [T, H, V]
    output_gate: jax.Array,  # [T, H * V], raw
    norm_weight: jax.Array,  # [V]
    eps: float,
    total_tokens: jax.Array,  # int32 scalar; rows at or past it come out zero
    row_window: tuple[int, int] | None = None,
    below: tuple[jax.Array, jax.Array] | None = None,
) -> jax.Array:
    """Per-head RMSNorm of `output`, scaled by `norm_weight`, times sigmoid(gate).

    With `row_window` (lo, hi), only rows [lo, hi) are read, and the result
    holds those rows. With `below` (buffer, end), rows before `end` are read
    from `buffer` (same shape as `output`) instead.
    """
    num_tokens, num_heads, head_dim = output.shape
    lo, hi = (0, num_tokens) if row_window is None else row_window
    padded_heads = pl.cdiv(num_heads, 8) * 8
    row_bytes = padded_heads * head_dim * jnp.dtype(output.dtype).itemsize
    rows = min(hi - lo, _MAX_ROWS, max(8, _BLOCK_BYTES // row_bytes))
    if rows < num_tokens:
        # The [rows, H * V] gate block puts rows on sublanes: whole bf16 tiles.
        rows = max(16, rows - rows % 16)
    if row_window is not None:
        # The window starts on a block: halve the block until it does.
        while lo % rows or (hi - lo) % rows:
            if rows % 32:
                raise ValueError(f"rows [{lo}, {hi}) split into no 16-row blocks")
            rows //= 2
    first_block = lo // rows
    if output_gate.shape != (num_tokens, num_heads * head_dim):
        raise ValueError(f"output_gate {output_gate.shape} is not [T, H * V]")
    block = (rows, num_heads, head_dim)
    in_block = pl.BlockSpec(block, lambda i, scalars: (first_block + i, 0, 0))
    gate_block = pl.BlockSpec(
        (rows, num_heads * head_dim), lambda i, scalars: (first_block + i, 0)
    )
    scalars = [total_tokens]
    below_specs, below_args = [], []
    if below is not None:

        def below_block(i, scalars):
            # Past the last block holding a row below `end`, keep requesting
            # that block, which the pipeline does not fetch again.
            last = jnp.maximum(scalars[1] - 1, 0) // rows - first_block
            return (first_block + jnp.clip(i, 0, jnp.maximum(last, 0)), 0, 0)

        scalars.append(below[1])
        below_specs = [pl.BlockSpec(block, below_block)]
        below_args = [pltpu.with_memory_space_constraint(below[0], pltpu.HBM)]
    if row_window is not None:
        # Left free, XLA staged the whole input of each windowed call in VMEM
        # (a 16 MiB copy per call at 8192 tokens), though the kernel reads only
        # its window's blocks.
        output = pltpu.with_memory_space_constraint(output, pltpu.HBM)
    return pl.pallas_call(
        functools.partial(_kernel, eps=eps, rows=rows, first_row=lo),
        out_shape=jax.ShapeDtypeStruct((hi - lo, num_heads, head_dim), output.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(pl.cdiv(hi - lo, rows),),
            in_specs=[
                in_block,
                *below_specs,
                gate_block,
                pl.BlockSpec((1, 1, head_dim), lambda i, scalars: (0, 0, 0)),
            ],
            out_specs=pl.BlockSpec(block, lambda i, scalars: (i, 0, 0)),
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        name="kda_gated_output_norm",
    )(
        jnp.stack([jnp.asarray(x) for x in scalars]).astype(jnp.int32),
        output,
        *below_args,
        output_gate,
        norm_weight.astype(jnp.float32).reshape(1, 1, head_dim),
    )
