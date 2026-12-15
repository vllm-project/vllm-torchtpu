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
"""Ergo's per-expert output RMSNorm of the computed sorted rows, one Pallas pass.

Computes what `routed_experts.expert_norm_rows` computes over the row blocks
that hold a rank's computed rows, in place, with one read and one write of
each row. Rows are grouped by local expert, so a group of rows usually
belongs to one expert and takes that expert's norm weights with a broadcast
load; a group that straddles an expert boundary selects per row.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_LANES = 128
# Rows normalized together: enough independent vregs per column chunk to keep
# the VPU busy (16 rows ran 1.9x slower per block on tpu7x).
_GROUP_ROWS = 128
# Rows per grid step: a [512, 8192] BF16 block in and out, double-buffered
# (32 MiB), plus the norm weights, single-buffered. Chosen on its own; it need
# not match the XLA loop's block.
BLOCK_ROWS = 512
_VMEM_LIMIT_BYTES = 48 * 1024 * 1024
# The [E, 1, H] FP32 weights pad their unit axis to 8 sublanes in VMEM.
_MAX_SCALE_VMEM_BYTES = 12 * 1024 * 1024


def _kernel(num_rows_ref, ends_ref, y_ref, scale_ref, o_ref, *, eps: float):
    block_rows, hidden = y_ref.shape
    num_experts = scale_ref.shape[0]
    num_chunks = hidden // _LANES
    num_rows = num_rows_ref[0]
    block_start = pl.program_id(0) * block_rows

    def expert_of(row):
        count = jnp.int32(0)
        for g in range(num_experts):
            count += (row >= ends_ref[g]).astype(jnp.int32)
        return jnp.minimum(count, num_experts - 1)

    def group(r, carry):
        r0 = pl.multiple_of(r * _GROUP_ROWS, _GROUP_ROWS)
        first = block_start + r0
        rows = first + jax.lax.broadcasted_iota(jnp.int32, (_GROUP_ROWS, 1), 0)
        valid = rows < num_rows

        def load(c):
            cols = pl.ds(pl.multiple_of(c * _LANES, _LANES), _LANES)
            y = y_ref[pl.ds(r0, _GROUP_ROWS), cols].astype(jnp.float32)
            return cols, jnp.where(valid, y, 0.0)

        def sum_squares(c, acc):
            _, y = load(c)
            return acc + y * y

        acc = jax.lax.fori_loop(
            0,
            num_chunks,
            sum_squares,
            jnp.zeros((_GROUP_ROWS, _LANES), jnp.float32),
            unroll=8,
        )
        mean = jnp.sum(acc, axis=1, keepdims=True) / hidden
        rstd = jax.lax.rsqrt(mean + eps)
        e_first = expert_of(first)
        e_last = expert_of(first + _GROUP_ROWS - 1)

        def weights(e, cols):
            return jnp.broadcast_to(scale_ref[e, :, cols], (_GROUP_ROWS, _LANES))

        def one_expert():
            def body(c, carry):
                cols, y = load(c)
                o_ref[pl.ds(r0, _GROUP_ROWS), cols] = (
                    y * rstd * weights(e_first, cols)
                ).astype(o_ref.dtype)
                return carry

            jax.lax.fori_loop(0, num_chunks, body, 0, unroll=8)

        def several_experts():
            expert = jnp.zeros((_GROUP_ROWS, 1), jnp.int32)
            for g in range(num_experts):
                expert += (rows >= ends_ref[g]).astype(jnp.int32)
            expert = jnp.minimum(expert, num_experts - 1)

            def body(c, carry):
                cols, y = load(c)

                def pick(e, w):
                    return jnp.where(expert == e, weights(e, cols), w)

                w = jax.lax.fori_loop(
                    e_first + 1, e_last + 1, pick, weights(e_first, cols)
                )
                o_ref[pl.ds(r0, _GROUP_ROWS), cols] = (y * rstd * w).astype(o_ref.dtype)
                return carry

            jax.lax.fori_loop(0, num_chunks, body, 0)

        jax.lax.cond(e_first == e_last, one_expert, several_experts)
        return carry

    @pl.when(block_start < num_rows)
    def _():
        jax.lax.fori_loop(0, block_rows // _GROUP_ROWS, group, 0)


def fits(y: jax.Array, norm_scale: jax.Array) -> bool:
    """Whether `expert_norm_rows` takes `y` and `norm_scale`."""
    return (
        y.ndim == 2
        and y.dtype == jnp.bfloat16
        and y.shape[0] % BLOCK_ROWS == 0
        and y.shape[1] % _LANES == 0
        and norm_scale.dtype == jnp.float32
        and norm_scale.shape[1:] == y.shape[1:]
        and norm_scale.size * 4 * 8 <= _MAX_SCALE_VMEM_BYTES
        and 4 * BLOCK_ROWS * y.shape[1] * 2 + _MAX_SCALE_VMEM_BYTES <= _VMEM_LIMIT_BYTES
    )


@functools.partial(jax.jit, static_argnames=("eps",))
def expert_norm_rows(
    y: jax.Array,
    norm_scale: jax.Array,
    group_ends: jax.Array,
    *,
    eps: float,
) -> jax.Array:
    """`routed_experts.expert_norm_rows` of the row blocks of BF16 `y` [R, H]
    that hold its leading `group_ends[-1]` rows, in place; the blocks after
    them keep their contents (with no computed rows, block 0 may not).

    Args:
        y: [R, H] BF16 sorted rows, grouped by local expert.
        norm_scale: [E, H] FP32 per-expert norm weights.
        group_ends: [E] int32 cumulative group sizes.
    """
    assert fits(y, norm_scale), (y.dtype, y.shape, norm_scale.dtype, norm_scale.shape)
    group_ends = group_ends.astype(jnp.int32)
    num_rows = group_ends[-1:]
    # One expert's weights per leading index: a dynamic expert id then never
    # indexes the sublane axis.
    scale = norm_scale.reshape(norm_scale.shape[0], 1, norm_scale.shape[1])

    spec = pl.BlockSpec((BLOCK_ROWS, y.shape[1]), lambda i, *_: (i, 0))
    # Only the blocks that hold computed rows (at least one, for a valid grid).
    num_blocks = jnp.maximum(pl.cdiv(num_rows[0], BLOCK_ROWS), 1)
    return pl.pallas_call(
        functools.partial(_kernel, eps=eps),
        out_shape=jax.ShapeDtypeStruct(y.shape, y.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(num_blocks,),
            in_specs=[
                spec,
                pl.BlockSpec(
                    scale.shape,
                    lambda i, *_: (0, 0, 0),
                    pipeline_mode=pl.Buffered(buffer_count=1),
                ),
            ],
            out_specs=spec,
        ),
        input_output_aliases={2: 0},
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=_VMEM_LIMIT_BYTES),
        name="ergo_expert_norm",
    )(num_rows, group_ends, y, scale)
