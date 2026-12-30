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
"""The greedy token of an lm_head shard from int8 weights, in one kernel.

A drafter's greedy tokens come from an lm_head pass per draft, each reading
the whole `[vocab, hidden]` shard for a few rows: the pass is HBM-bound
(timings on a v6e). With the shard stored as int8 (`quantize_rows`: a
symmetric scale per vocabulary row), `int8_top_tokens` reads half the bytes
of bf16. The MXU multiplies int8 by int8 on chips that support it (a v6e's
`TpuInfo.is_matmul_supported` has no bf16 x int8 pair, and in timings on a
v6e a conversion of the weight in the kernel cost about what the halved
bytes saved), so the rows are quantized too: each to an int8 part with a
per-row scale plus an int8 residual of the rounding, which keeps about 15
bits of each row. The weight streams through VMEM in row blocks; each block's
logits stay in VMEM, where the running maximum and its first index are kept,
so only the `[rows]` value and index leave the kernel. The two parts go
through the MXU as one matmul of twice the rows: in timings on a v6e, a few
rows cost about what the weight's passage through the MXU did, so a second
matmul would double that.
With `with_second`, the runner-up (its value and first index) is kept the
same way, for a drafter that branches on its second-best token.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.cost_estimate import estimate, nbytes
from vllm_torchtpu.kernels.quantized_matmul.util import quantize_block

_NT = (((1,), (1,)), ((), ()))  # x [m, k] . w [n, k]
_INT8_MAX = 127.0
# The residual of a rounding is within half a step; scaled by this it stays
# within int8 and adds 7 bits.
_RESIDUAL_SCALE = 128.0
# The rows' int8 parts: the rounded value and the residual.
_PARTS = 2
# Rows of int8 a VMEM tile holds (`TpuInfo.get_sublane_tiling` of int8): the
# residual part starts at a multiple.
_INT8_ROWS = 32
# A tile's lanes (`num_lanes` of every chip in `pltpu.get_tpu_info`): a block
# of the `[1, N]` scale is whole tiles.
_LANES = 128


def quantize_rows(w: jax.Array) -> tuple[jax.Array, jax.Array]:
    """`(wq, scale)`: `w [N, K]` as int8 rows times a `[1, N]` f32 scale,
    symmetric, so that `wq[n] * scale[0, n]` is within half a step of `w[n]`
    (up to the f32 division's rounding): `quantize_block` per row."""
    wq, scale = quantize_block(w.astype(jnp.float32), axis=1, target_dtype=jnp.int8)
    return wq, scale.T


def top_tokens_rows(t: int, k: int, n: int, block_rows: int, vmem_capacity: int) -> int:
    """Weight rows per grid step: the double-buffered token, weight and
    scale blocks, the rows' two int8 parts, and the int32 product with its
    f32 logits and masks within the kernel's VMEM limit (half the chip's).
    Halves the block until it fits."""
    limit = vmem_capacity // 2

    def need(rows: int) -> int:
        # A [1, rows] f32 block takes 8 sublanes of each tile.
        return 4 * t * k + 2 * rows * k + 64 * rows + _PARTS * t * k + 32 * t * rows

    rows = min(block_rows, n)
    while need(rows) > limit and rows > _LANES:
        rows = max(_LANES, rows // 2 // _LANES * _LANES)
    if need(rows) > limit:
        raise NotImplementedError(
            f"int8_top_tokens needs {need(rows) / 2**20:.1f} MiB of VMEM for "
            f"{t} rows at {rows} weight rows per block, above its "
            f"{limit / 2**20:.0f} MiB limit"
        )
    return rows


def _kernel(x_ref, w_ref, s_ref, *refs, rows, valid, with_sum, with_second):
    refs = list(refs)
    val_ref, idx_ref = refs.pop(0), refs.pop(0)
    sum_ref = refs.pop(0) if with_sum else None
    val2_ref, idx2_ref = (refs.pop(0), refs.pop(0)) if with_second else (None, None)
    xq_ref, xs_ref = refs
    j = pl.program_id(0)
    t = x_ref.shape[0]

    @pl.when(j == 0)
    def _():
        x = x_ref[...].astype(jnp.float32)
        amax = jnp.max(jnp.abs(x), axis=1, keepdims=True)
        scale = jnp.where(amax > 0, amax / _INT8_MAX, 1.0)
        q = x / scale
        hi = jnp.round(q)
        xq_ref[pl.ds(0, t)] = hi.astype(jnp.int8)
        residual = jnp.round((q - hi) * _RESIDUAL_SCALE)
        xq_ref[pl.ds(t, t)] = residual.astype(jnp.int8)
        xs_ref[...] = scale
        val_ref[...] = jnp.full(val_ref.shape, -jnp.inf, jnp.float32)
        idx_ref[...] = jnp.zeros(idx_ref.shape, jnp.int32)
        if sum_ref is not None:
            sum_ref[...] = jnp.zeros(sum_ref.shape, jnp.float32)
        if val2_ref is not None:
            assert idx2_ref is not None
            val2_ref[...] = jnp.full(val2_ref.shape, -jnp.inf, jnp.float32)
            idx2_ref[...] = jnp.zeros(idx2_ref.shape, jnp.int32)

    acc = lax.dot_general(
        xq_ref[...], w_ref[...], _NT, preferred_element_type=jnp.int32
    ).astype(jnp.float32)
    acc = acc[:t] + acc[t:] * (1.0 / _RESIDUAL_SCALE)
    logits = acc * xs_ref[...] * s_ref[...]
    col = j * rows + lax.broadcasted_iota(jnp.int32, logits.shape, 1)
    # Rows past `valid` (the last block's padding, the shard's vocab
    # padding) never win.
    logits = jnp.where(col < valid, logits, -jnp.inf)
    best = jnp.max(logits, axis=1, keepdims=True)
    first = jnp.min(
        jnp.where(logits == best, col, jnp.iinfo(jnp.int32).max), axis=1, keepdims=True
    )
    if sum_ref is not None:
        # The softmax denominator relative to the running maximum.
        top = jnp.maximum(best, val_ref[...])
        sum_ref[...] = sum_ref[...] * jnp.exp(val_ref[...] - top) + jnp.sum(
            jnp.exp(logits - top), axis=1, keepdims=True
        )
    # Strictly greater: an earlier block keeps a tie, as argmax does.
    better = best > val_ref[...]
    if val2_ref is not None:
        assert idx2_ref is not None
        # The block's runner-up: its best without the first maximum.
        rest = jnp.where(col == first, -jnp.inf, logits)
        best2 = jnp.max(rest, axis=1, keepdims=True)
        first2 = jnp.min(
            jnp.where(rest == best2, col, jnp.iinfo(jnp.int32).max),
            axis=1,
            keepdims=True,
        )
        # A new best demotes the old one unless the block's runner-up beats
        # it; otherwise the block's best competes for second place. Earlier
        # blocks keep ties.
        up = jnp.where(best2 > val_ref[...], best2, val_ref[...])
        up_idx = jnp.where(best2 > val_ref[...], first2, idx_ref[...])
        down = best > val2_ref[...]
        val2_ref[...] = jnp.where(better, up, jnp.where(down, best, val2_ref[...]))
        idx2_ref[...] = jnp.where(better, up_idx, jnp.where(down, first, idx2_ref[...]))
    val_ref[...] = jnp.where(better, best, val_ref[...])
    idx_ref[...] = jnp.where(better, first, idx_ref[...])


@functools.partial(
    jax.jit,
    static_argnames=("valid", "block_rows", "with_sum", "with_second"),
)
def int8_top_tokens(
    x: jax.Array,
    wq: jax.Array,
    scale: jax.Array,
    *,
    valid: int | None = None,
    block_rows: int = 2048,
    with_sum: bool = False,
    with_second: bool = False,
) -> tuple[jax.Array, ...]:
    """Each row's largest logit `x @ (wq * scale).T` and its first index.

    Args:
        x: `[T, K]` bf16 rows.
        wq: `[N, K]` int8 weight rows (`quantize_rows`).
        scale: `[1, N]` f32 per-row weight scales.
        valid: Only the first `valid` weight rows compete (default `N`). A
            static value: the TP caller passes its own shard's count.
        block_rows: Weight rows per grid step at most (`top_tokens_rows`),
            a multiple of 128.
        with_sum: Also return each row's `sum(exp(logits - maximum))` over
            the valid columns, from which a softmax over shards follows.
        with_second: Also return each row's runner-up: the largest logit at
            another index, and its first index.

    Returns:
        `([T, 1] f32, [T, 1] int32)`: the maximum and its index in `[0, N)`;
        with `with_sum`, then the `[T, 1] f32` sum; with `with_second`, then
        the runner-up's `[T, 1] f32` value and `[T, 1] int32` index.
    """
    num_rows, k = x.shape
    n = wq.shape[0]
    t = pl.cdiv(num_rows, _INT8_ROWS) * _INT8_ROWS
    x = jnp.pad(x, ((0, t - num_rows), (0, 0)))
    valid = n if valid is None else valid
    assert wq.dtype == jnp.int8 and wq.shape == (n, k), (wq.dtype, wq.shape, k)
    assert scale.shape == (1, n) and scale.dtype == jnp.float32, scale.shape
    assert 0 < valid <= n and block_rows % _LANES == 0, (valid, n, block_rows)
    info = pltpu.get_tpu_info()
    if not info.is_matmul_supported(jnp.int8, jnp.int8):
        raise NotImplementedError(
            f"int8_top_tokens multiplies int8 by int8 on the MXU, which "
            f"{info.chip_version} doesn't"
        )
    rows = top_tokens_rows(t, k, n, block_rows, info.vmem_capacity_bytes)
    pair = (
        jax.ShapeDtypeStruct((t, 1), jnp.float32),
        jax.ShapeDtypeStruct((t, 1), jnp.int32),
    )
    out_shape = (
        pair
        + ((jax.ShapeDtypeStruct((t, 1), jnp.float32),) if with_sum else ())
        + (pair if with_second else ())
    )
    out = pl.pallas_call(
        functools.partial(
            _kernel,
            rows=rows,
            valid=valid,
            with_sum=with_sum,
            with_second=with_second,
        ),
        grid=(pl.cdiv(n, rows),),
        in_specs=[
            pl.BlockSpec((t, k), lambda j: (0, 0)),
            pl.BlockSpec((rows, k), lambda j: (j, 0)),
            pl.BlockSpec((1, rows), lambda j: (0, j)),
        ],
        out_specs=[pl.BlockSpec((t, 1), lambda j: (0, 0))] * len(out_shape),
        out_shape=out_shape,
        scratch_shapes=[
            pltpu.VMEM((_PARTS * t, k), jnp.int8),
            pltpu.VMEM((t, 1), jnp.float32),
        ],
        cost_estimate=estimate(
            flops=2 * _PARTS * t * k * n,
            transcendentals=t * n if with_sum else 0,
            bytes_accessed=nbytes(x, wq, scale, *out_shape),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=info.vmem_capacity_bytes // 2,
        ),
        name="int8_top_tokens",
    )(x, wq, scale)
    return tuple(o[:num_rows] for o in out)
