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
"""Per-expert output RMSNorm and weighted top-k combine of a few tokens' routes
as one Pallas pass over the computed sorted rows.

For a decode batch the routed rows sit in a [tokens * topk, hidden] buffer of
which one EP rank computes a few dozen. This reads only the row blocks that
hold computed rows and accumulates every token's weighted routes in VMEM,
instead of normalizing, gathering and reducing the whole buffer.

Per-row norm weights and per-token routing weights are applied as MXU
products with BF16 operands: an FP32 operand is split into three BF16 parts
that sum to it exactly, so each partial product is exact in FP32.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Sorted rows copied into VMEM at a time; only blocks holding computed rows
# are copied.
BLOCK_ROWS = 32
# Hidden columns per inner step.
_CHUNK = 512
# The FP32 accumulator holds every token's output in VMEM.
MAX_TOKENS = 64


def fits(num_tokens: int, num_rows: int, hidden: int) -> bool:
    """Whether `expert_norm_combine` takes these shapes."""
    return (
        num_tokens <= MAX_TOKENS
        and num_tokens % 8 == 0
        and num_rows % BLOCK_ROWS == 0
        and hidden % _CHUNK == 0
    )


def _split3(x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """BF16 `(hi, mid, lo)` with `hi + mid + lo == x` exactly, for FP32 `x`."""
    hi = x.astype(jnp.bfloat16)
    rest = x - hi.astype(jnp.float32)
    mid = rest.astype(jnp.bfloat16)
    lo = (rest - mid.astype(jnp.float32)).astype(jnp.bfloat16)
    return hi, mid, lo


def _dot(
    lhs_parts: tuple[jax.Array, ...], rhs_parts: tuple[jax.Array, ...]
) -> jax.Array:
    """`sum(lhs) @ sum(rhs)` in FP32 from BF16 parts, summed in order."""
    total = None
    for lhs in lhs_parts:
        for rhs in rhs_parts:
            part = jnp.dot(lhs, rhs, preferred_element_type=jnp.float32)
            total = part if total is None else total + part
    return total


def _kernel(
    num_rows_ref,
    bounds_ref,
    revert_ref,
    weights_ref,
    y_hbm,
    norm_scale_ref,
    o_ref,
    y_ref,
    acc_ref,
    *,
    eps: float,
):
    block_rows, hidden = y_ref.shape
    num_rows = num_rows_ref[0]
    acc_ref[...] = jnp.zeros_like(acc_ref)

    def block(b, carry):
        start = pl.multiple_of(b * block_rows, block_rows)
        pltpu.sync_copy(y_hbm.at[pl.ds(start, block_rows)], y_ref)
        rows = start + jax.lax.broadcasted_iota(jnp.int32, (block_rows, 1), 0)
        valid = rows < num_rows
        # Rows are grouped by expert: row r belongs to expert e iff
        # starts[e] <= r < ends[e]; rows past the groups match none.
        expert_onehot = (
            (rows >= bounds_ref[0:1, :]) & (rows < bounds_ref[1:2, :])
        ).astype(jnp.bfloat16)
        # combine[t, j] = topk weight of the route of token t at row start + j.
        cols = start + jax.lax.broadcasted_iota(jnp.int32, (1, block_rows), 1)
        revert = revert_ref[...]
        weights = weights_ref[...]
        combine = jnp.zeros((revert.shape[0], block_rows), jnp.float32)
        for k in range(revert.shape[1]):
            combine = jnp.where(
                revert[:, k : k + 1] == cols, weights[:, k : k + 1], combine
            )
        combine_parts = _split3(combine)

        def rows_f32(c):
            # Rows past the computed ones were never written and may hold
            # anything, NaN included.
            y = y_ref[:, pl.ds(pl.multiple_of(c * _CHUNK, _CHUNK), _CHUNK)]
            return jnp.where(valid, y.astype(jnp.float32), 0.0)

        def sum_squares(c, total):
            y = rows_f32(c)
            return total + y * y

        squares = jax.lax.fori_loop(
            0,
            hidden // _CHUNK,
            sum_squares,
            jnp.zeros((block_rows, _CHUNK), jnp.float32),
        )
        mean = jnp.sum(squares, axis=1, keepdims=True) / hidden
        rstd = jax.lax.rsqrt(mean + eps)

        def normalize_and_combine(c, carry):
            cs = pl.ds(pl.multiple_of(c * _CHUNK, _CHUNK), _CHUNK)
            row_scale = _dot((expert_onehot,), _split3(norm_scale_ref[:, cs]))
            routes = (rows_f32(c) * rstd * row_scale).astype(jnp.bfloat16)
            acc_ref[:, cs] += _dot(combine_parts, (routes,))
            return carry

        jax.lax.fori_loop(0, hidden // _CHUNK, normalize_and_combine, 0)
        return carry

    jax.lax.fori_loop(0, pl.cdiv(num_rows, block_rows), block, 0)
    o_ref[...] = acc_ref[...].astype(o_ref.dtype)


@functools.partial(jax.jit, static_argnames=("eps",))
def expert_norm_combine(
    y: jax.Array,
    num_rows: jax.Array,
    group_sizes: jax.Array,
    norm_scale: jax.Array,
    revert: jax.Array,
    topk_weights: jax.Array,
    *,
    eps: float,
) -> jax.Array:
    """Per token, the BF16 `sum_k topk_weights[t, k] * route[revert[t, k]]` in
    FP32 over the routes this rank computed, where
    `route[r] = bf16(y[r] / rms(y[r]) * norm_scale[expert of r])`.

    Args:
        y: [R, H] BF16 sorted rows, grouped by local expert; only the leading
            `num_rows` are read.
        num_rows: 0-d int32, `sum(group_sizes)`.
        group_sizes: [E] int32 rows per local expert.
        norm_scale: [E, H] FP32 per-expert output norm weights.
        revert: [T, topk] int32 sorted row of each route; routes this rank
            does not own sit at rows >= `num_rows`.
        topk_weights: [T, topk] FP32 routing weights.
    """
    num_tokens, topk = revert.shape
    num_sorted, hidden = y.shape
    assert fits(num_tokens, num_sorted, hidden), (revert.shape, y.shape)
    ends = jnp.cumsum(group_sizes).astype(jnp.int32)
    bounds = jnp.stack([ends - group_sizes, ends])

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        functools.partial(_kernel, eps=eps),
        out_shape=jax.ShapeDtypeStruct((num_tokens, hidden), y.dtype),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            vmem,
            vmem,
            vmem,
            pl.BlockSpec(memory_space=pltpu.HBM),
            vmem,
        ],
        out_specs=vmem,
        scratch_shapes=[
            pltpu.VMEM((BLOCK_ROWS, hidden), y.dtype),
            pltpu.VMEM((num_tokens, hidden), jnp.float32),
        ],
        name="ergo_expert_norm_combine",
    )(
        jnp.reshape(num_rows, (1,)).astype(jnp.int32),
        bounds,
        revert.astype(jnp.int32),
        topk_weights.astype(jnp.float32),
        # Left in HBM: only the blocks holding computed rows are copied.
        pltpu.with_memory_space_constraint(y, pltpu.HBM),
        norm_scale,
    )
