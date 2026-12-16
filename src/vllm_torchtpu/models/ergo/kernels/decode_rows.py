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
"""A decode batch's routed-expert glue as Pallas passes over the computed
sorted rows.

For a decode batch the routed rows sit in a [tokens * topk, hidden] buffer of
which one EP rank computes a few dozen. `route_dispatch` sorts this rank's
routes by expert (the counting sort of `prepare_routed_gmm_inputs`) and
writes only the row blocks that hold computed rows (MXFP8-rounded token
rows), and `expert_norm_combine`
reads only those blocks and accumulates every token's weighted routes in
VMEM, instead of normalizing, gathering and reducing the whole buffer.

Per-row norm weights and per-token routing weights are applied as MXU
products with BF16 operands: an FP32 operand is split into three BF16 parts
that sum to it exactly, so each partial product is exact in FP32.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from . import mxfp8

# Sorted rows copied into VMEM at a time; only blocks holding computed rows
# are copied.
BLOCK_ROWS = 32
# Hidden columns per inner step.
_CHUNK = 512
_LANES = 128
# The FP32 accumulator holds every token's output in VMEM.
MAX_TOKENS = 64
# The per-expert norm weights sit whole in VMEM.
_MAX_NORM_SCALE_BYTES = 2 * 1024 * 1024


def fits(num_tokens: int, num_rows: int, hidden: int, num_experts: int) -> bool:
    """Whether `route_dispatch` and `expert_norm_combine` take these shapes."""
    return (
        0 < num_tokens <= MAX_TOKENS
        and num_tokens % 16 == 0  # whole BF16 tiles
        and _LANES % num_tokens == 0
        and num_rows % BLOCK_ROWS == 0
        and hidden % mxfp8.BLOCK_COLS == 0
        and num_experts * hidden * 4 <= _MAX_NORM_SCALE_BYTES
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


def _route_dispatch_kernel(
    experts_start_ref,
    ids_smem,
    ids_ref,
    x_ref,
    rows_hbm,
    group_sizes_ref,
    bounds_ref,
    revert_ref,
    num_rows_ref,
    x_quant_ref,
    rows_ref,
):
    num_tokens, topk = ids_ref.shape
    num_experts = group_sizes_ref.shape[1]
    block_rows, hidden = rows_ref.shape
    experts_start = experts_start_ref[0]

    def is_local(expert):
        return (expert >= 0) & (expert < num_experts)

    def count(t, total):
        for k in range(topk):
            total += is_local(ids_smem[t, k] - experts_start).astype(jnp.int32)
        return total

    num_rows = jax.lax.fori_loop(0, num_tokens, count, 0, unroll=4)
    num_rows_ref[0] = num_rows

    # A stable counting sort of the routes by local expert, routes in
    # (token, k) order; small integers stay exact through the BF16 matmuls.
    local = ids_ref[...] - experts_start
    key = jnp.where(is_local(local), local, -1)
    experts = jax.lax.broadcasted_iota(jnp.int32, (1, num_experts), 1)
    per_token = jnp.zeros((num_tokens, num_experts), jnp.float32)
    for k in range(topk):
        per_token += (key[:, k : k + 1] == experts).astype(jnp.float32)
    t_iota = jax.lax.broadcasted_iota(jnp.int32, (num_tokens, num_tokens), 0)
    earlier_tokens = (t_iota > t_iota.T).astype(jnp.bfloat16)
    before = jnp.dot(
        earlier_tokens,
        per_token.astype(jnp.bfloat16),
        preferred_element_type=jnp.float32,
    )
    counts = jnp.sum(per_token, axis=0, keepdims=True)
    e_iota = jax.lax.broadcasted_iota(jnp.int32, (num_experts, num_experts), 0)
    earlier_experts = (e_iota < e_iota.T).astype(jnp.bfloat16)
    starts = jnp.dot(
        jnp.broadcast_to(counts, (8, num_experts)).astype(jnp.bfloat16),
        earlier_experts,
        preferred_element_type=jnp.float32,
    )[0:1]
    first_row = before + starts
    revert = jnp.zeros((num_tokens, topk), jnp.float32)
    for e in range(num_experts):
        revert = jnp.where(key == e, first_row[:, e : e + 1], revert)
    # A token routed twice to one expert: its later route sorts after.
    k_iota = jax.lax.broadcasted_iota(jnp.int32, (1, topk), 1)
    for k in range(topk):
        revert += ((key == key[:, k : k + 1]) & (k_iota > k)).astype(jnp.float32)
    # Routes of other ranks' experts sort past every computed row.
    revert = jnp.where(key >= 0, revert.astype(jnp.int32), num_tokens * topk)
    revert_ref[...] = revert
    group_sizes_ref[...] = counts.astype(jnp.int32)
    bounds_ref[0:1, :] = starts.astype(jnp.int32)
    bounds_ref[1:2, :] = (starts + counts).astype(jnp.int32)

    mxfp8.quantize_rows(x_ref, x_quant_ref)

    def block(b, carry):
        start = pl.multiple_of(b * block_rows, block_rows)
        cols = start + jax.lax.broadcasted_iota(jnp.int32, (1, block_rows), 1)
        # routed[t, j] = 1 where sorted row start + j is a route of token t.
        routed = jnp.zeros((num_tokens, block_rows), jnp.float32)
        for k in range(topk):
            routed = jnp.where(revert[:, k : k + 1] == cols, 1.0, routed)
        onehot = routed.T.astype(jnp.bfloat16)

        def copy_rows(c, carry):
            cs = pl.ds(pl.multiple_of(c * _CHUNK, _CHUNK), _CHUNK)
            gathered = jnp.dot(
                onehot, x_quant_ref[:, cs], preferred_element_type=jnp.float32
            )
            rows_ref[:, cs] = gathered.astype(rows_ref.dtype)
            return carry

        jax.lax.fori_loop(0, hidden // _CHUNK, copy_rows, 0)
        pltpu.sync_copy(rows_ref, rows_hbm.at[pl.ds(start, block_rows)])
        return carry

    jax.lax.fori_loop(0, pl.cdiv(num_rows, block_rows), block, 0)


@functools.partial(jax.jit, static_argnames=("num_experts",))
def route_dispatch(
    x: jax.Array, topk_ids: jax.Array, experts_start: jax.Array, *, num_experts: int
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """This rank's routing layout and GMM input for a decode batch.

    Routes to this rank's experts `[experts_start, experts_start +
    num_experts)` are sorted by expert, in (token, k) order within one, as
    `prepare_routed_gmm_inputs`' counting sort orders them.

    Args:
        x: [T, H] BF16 tokens.
        topk_ids: [T, topk] int32 global expert ids.
        experts_start: 0-d int32.

    Returns:
        rows: [T * topk, H] sorted rows `mxfp8(x)[token of row]`, written only
            in the row blocks that hold computed rows; the rest unspecified.
        group_sizes: [E] int32 rows per local expert.
        bounds: [2, E] int32 first and past-the-last row of each expert.
        revert: [T, topk] int32 sorted row of each route; `T * topk` for
            routes to other ranks' experts.
        num_rows: [1] int32, `sum(group_sizes)`.
    """
    num_tokens, topk = topk_ids.shape
    hidden = x.shape[1]
    num_sorted = num_tokens * topk
    assert x.dtype == jnp.bfloat16 and x.shape[0] == num_tokens, (x.shape, x.dtype)
    assert fits(num_tokens, num_sorted, hidden, num_experts), (x.shape, topk)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    topk_ids = topk_ids.astype(jnp.int32)
    rows, group_sizes, bounds, revert, num_rows = pl.pallas_call(
        _route_dispatch_kernel,
        out_shape=(
            jax.ShapeDtypeStruct((num_sorted, hidden), x.dtype),
            jax.ShapeDtypeStruct((1, num_experts), jnp.int32),
            jax.ShapeDtypeStruct((2, num_experts), jnp.int32),
            jax.ShapeDtypeStruct((num_tokens, topk), jnp.int32),
            jax.ShapeDtypeStruct((1,), jnp.int32),
        ),
        in_specs=[smem, smem, vmem, vmem],
        out_specs=(pl.BlockSpec(memory_space=pltpu.HBM), vmem, vmem, vmem, smem),
        scratch_shapes=[
            pltpu.VMEM((num_tokens, hidden), x.dtype),
            pltpu.VMEM((BLOCK_ROWS, hidden), x.dtype),
        ],
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=mxfp8.small_vmem_limit(
                (2 * num_tokens + BLOCK_ROWS) * hidden * x.dtype.itemsize
            )
        ),
        name="ergo_route_dispatch",
    )(jnp.reshape(experts_start, (1,)).astype(jnp.int32), topk_ids, topk_ids, x)
    rows = pltpu.with_memory_space_constraint(rows, pltpu.HBM)
    return rows, group_sizes.reshape(num_experts), bounds, revert, num_rows


def _norm_combine_kernel(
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
            routes = jnp.where(valid, routes, 0)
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
    bounds: jax.Array,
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
        num_rows: [1] int32, the rows of all local experts.
        bounds: [2, E] int32 first and past-the-last row of each local expert.
        norm_scale: [E, H] FP32 per-expert output norm weights.
        revert: [T, topk] int32 sorted row of each route; routes this rank
            does not own sit at rows >= `num_rows`.
        topk_weights: [T, topk] FP32 routing weights.
    """
    num_tokens, topk = revert.shape
    num_sorted, hidden = y.shape
    assert fits(num_tokens, num_sorted, hidden, norm_scale.shape[0]), (
        revert.shape,
        y.shape,
        norm_scale.shape,
    )

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        functools.partial(_norm_combine_kernel, eps=eps),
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
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=mxfp8.small_vmem_limit(
                (num_tokens * 6 + BLOCK_ROWS * 2 + norm_scale.shape[0] * 4) * hidden
            )
        ),
        name="ergo_expert_norm_combine",
    )(
        num_rows,
        bounds,
        revert.astype(jnp.int32),
        topk_weights.astype(jnp.float32),
        # Left in HBM: only the blocks holding computed rows are copied.
        pltpu.with_memory_space_constraint(y, pltpu.HBM),
        norm_scale,
    )
