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
"""A bf16 linear without bias, `out = x @ w.T`, in one TensorCore kernel.

`dense_matmul` keeps the weight a whole VMEM operand in vLLM's `[out, in]`
layout (in xprof traces on a v6e, XLA prefetched such an operand while
earlier ops ran); token blocks reuse it.
`streamed_dense_matmul` is for a weight too large for VMEM (an lm_head): the
tokens come in blocks of up to 512, and the weight streams through in row
blocks once per token block. Each kernel shrinks its blocks until its
buffers fit its VMEM limit, and raises when the smallest blocks don't. The
product accumulates in f32 and is cast once to the output dtype (f32 for a
router's logits). `dense_matmul` can add a bf16 `addend` to its bf16 result,
as a separate bf16 add would: a latent MoE's up projection adds the shared
expert's output before their one all-reduce.
"""

from __future__ import annotations

import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.cost_estimate import estimate, nbytes

_NT = (((1,), (1,)), ((), ()))  # x [m, k] . w [n, k]
# A tile's lanes and sublanes: `num_lanes` and `num_sublanes` of every chip in
# `pltpu.get_tpu_info`.
_LANES = 128
_SUBLANES = 8


def _fit(block: int, step: int, fits: Callable[[int], bool]) -> int:
    """`block`, or the largest multiple of `step` at most half of it, and so
    on down to `step`, the first that `fits`."""
    while not fits(block) and block > step:
        block = max(step, block // 2 // step * step)
    return block


def dense_block(
    num_tokens: int,
    k: int,
    n: int,
    out_bytes: int,
    with_addend: bool,
    block_tokens: int,
    vmem_capacity: int,
) -> int:
    """`dense_matmul`'s tokens per grid step: the weight, double-buffered
    token, output and addend blocks, and the f32 product within the kernel's
    VMEM limit (3/8 of the chip's)."""
    limit = vmem_capacity * 3 // 8
    per_token = 2 * (2 * k + n * out_bytes + (2 * n if with_addend else 0)) + 4 * n

    def need(block: int) -> int:
        return 2 * n * k + block * per_token

    block = _fit(min(block_tokens, num_tokens), _SUBLANES, lambda b: need(b) <= limit)
    if need(block) > limit:
        raise NotImplementedError(
            f"dense_matmul needs {need(block) / 2**20:.1f} MiB of VMEM at "
            f"{block} tokens per block, above its {limit / 2**20:.0f} MiB limit"
        )
    return block


def streamed_blocks(
    num_tokens: int,
    k: int,
    n: int,
    out_bytes: int,
    block_tokens: int,
    block_rows: int,
    vmem_capacity: int,
) -> tuple[int, int]:
    """`streamed_dense_matmul`'s `(tokens, rows)` per grid step: the
    double-buffered token, weight and output blocks and the f32 product
    within the kernel's VMEM limit (half the chip's). The weight rows shrink
    first: fewer tokens per block read the weight more often."""
    limit = vmem_capacity // 2

    def need(tokens: int, rows: int) -> int:
        return 4 * tokens * k + 4 * rows * k + tokens * rows * (2 * out_bytes + 4)

    tokens, rows = min(block_tokens, num_tokens), min(block_rows, n)
    rows = _fit(rows, _LANES, lambda r: need(tokens, r) <= limit)
    tokens = _fit(tokens, _SUBLANES, lambda t: need(t, rows) <= limit)
    if need(tokens, rows) > limit:
        raise NotImplementedError(
            f"streamed_dense_matmul needs {need(tokens, rows) / 2**20:.1f} MiB "
            f"of VMEM at {tokens} tokens and {rows} weight rows per block, above "
            f"its {limit / 2**20:.0f} MiB limit"
        )
    return tokens, rows


def _kernel(x_ref, w_ref, *refs):
    *addend_ref, out_ref = refs
    out = lax.dot_general(
        x_ref[...], w_ref[...], _NT, preferred_element_type=jnp.float32
    ).astype(out_ref.dtype)
    if addend_ref:
        # Rounded to bf16 first, then added and rounded again: the sum of the
        # two bf16 values a separate add would make, bit for bit.
        out = (out.astype(jnp.float32) + addend_ref[0][...].astype(jnp.float32)).astype(
            out_ref.dtype
        )
    out_ref[...] = out


@functools.partial(jax.jit, static_argnames=("out_dtype", "block_tokens"))
def dense_matmul(
    x: jax.Array,
    w: jax.Array,
    addend: jax.Array | None = None,
    *,
    out_dtype: jnp.dtype = jnp.bfloat16,
    block_tokens: int = 256,
) -> jax.Array:
    """`x @ w.T`, plus `addend` if given.

    Args:
        x: `[T, K]` bf16.
        w: `[N, K]` bf16.
        addend: `[T, N]` bf16, added to the bf16 product. Needs a bf16
            `out_dtype`.
        out_dtype: The output dtype.
        block_tokens: tokens per grid step at most (`dense_block`), a
            multiple of 8.

    Returns:
        `[T, N]` in `out_dtype`.
    """
    num_tokens, k = x.shape
    n = w.shape[0]
    assert x.dtype == w.dtype == jnp.bfloat16, (x.dtype, w.dtype)
    assert w.shape == (n, k), (w.shape, k)
    assert block_tokens % _SUBLANES == 0, block_tokens
    if addend is not None:
        assert addend.shape == (num_tokens, n), (addend.shape, num_tokens, n)
        assert addend.dtype == out_dtype == jnp.bfloat16, (addend.dtype, out_dtype)
    vmem_capacity = pltpu.get_tpu_info().vmem_capacity_bytes
    weight_bytes = w.size * w.dtype.itemsize
    if weight_bytes > vmem_capacity // 4:
        raise NotImplementedError(
            f"dense_matmul keeps its weight in VMEM: {weight_bytes / 2**20:.1f} MiB "
            f"exceed a quarter of the chip's {vmem_capacity / 2**20:.0f} MiB"
        )
    block = dense_block(
        num_tokens,
        k,
        n,
        jnp.dtype(out_dtype).itemsize,
        addend is not None,
        block_tokens,
        vmem_capacity,
    )
    rows = pl.BlockSpec((block, n), lambda i: (i, 0))
    in_specs = [
        pl.BlockSpec((block, k), lambda i: (i, 0)),
        pl.BlockSpec(memory_space=pltpu.VMEM),
    ]
    operands = [x, w]
    if addend is not None:
        in_specs.append(rows)
        operands.append(addend)
    out_shape = jax.ShapeDtypeStruct((num_tokens, n), out_dtype)
    return pl.pallas_call(
        _kernel,
        grid=(pl.cdiv(num_tokens, block),),
        in_specs=in_specs,
        out_specs=rows,
        out_shape=out_shape,
        cost_estimate=estimate(
            flops=2 * num_tokens * k * n, bytes_accessed=nbytes(*operands, out_shape)
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            # The weight (up to a quarter of VMEM) and the token blocks; the
            # rest stays free for the next ops' operands, which XLA
            # prefetched in xprof traces on a v6e.
            vmem_limit_bytes=vmem_capacity * 3 // 8,
        ),
        name="dense_matmul",
    )(*operands)


@functools.partial(jax.jit, static_argnames=("out_dtype", "block_tokens", "block_rows"))
def streamed_dense_matmul(
    x: jax.Array,
    w: jax.Array,
    *,
    out_dtype: jnp.dtype = jnp.bfloat16,
    block_tokens: int = 512,
    block_rows: int = 1024,
) -> jax.Array:
    """`x @ w.T`, reading `w` once per `block_tokens` tokens, in row blocks.

    Args:
        x: `[T, K]` bf16 (a decode or sampling batch is one token block).
        w: `[N, K]` bf16.
        out_dtype: The output dtype.
        block_tokens: tokens per block at most (`streamed_blocks`), a
            multiple of 8.
        block_rows: weight rows per grid step at most, a multiple of 128.

    Returns:
        `[T, N]` in `out_dtype`.
    """
    num_tokens, k = x.shape
    n = w.shape[0]
    assert x.dtype == w.dtype == jnp.bfloat16, (x.dtype, w.dtype)
    assert w.shape == (n, k), (w.shape, k)
    assert block_tokens % _SUBLANES == 0 and block_rows % _LANES == 0
    vmem_capacity = pltpu.get_tpu_info().vmem_capacity_bytes
    tokens, rows = streamed_blocks(
        num_tokens,
        k,
        n,
        jnp.dtype(out_dtype).itemsize,
        block_tokens,
        block_rows,
        vmem_capacity,
    )
    token_blocks = pl.cdiv(num_tokens, tokens)
    out_shape = jax.ShapeDtypeStruct((num_tokens, n), out_dtype)
    return pl.pallas_call(
        _kernel,
        grid=(token_blocks, pl.cdiv(n, rows)),
        in_specs=[
            pl.BlockSpec((tokens, k), lambda i, j: (i, 0)),
            pl.BlockSpec((rows, k), lambda i, j: (j, 0)),
        ],
        out_specs=pl.BlockSpec((tokens, rows), lambda i, j: (i, j)),
        out_shape=out_shape,
        # The weight streams in once per token block.
        cost_estimate=estimate(
            flops=2 * num_tokens * k * n,
            bytes_accessed=nbytes(x, out_shape) + token_blocks * nbytes(w),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            # Double-buffered token, weight and output blocks: 23 MiB at
            # K = 3072 with f32 output (`streamed_blocks`).
            vmem_limit_bytes=vmem_capacity // 2,
        ),
        name="streamed_dense_matmul",
    )(x, w)
