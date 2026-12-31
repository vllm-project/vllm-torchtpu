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
"""Hy4-Flash iHC stream mixing in one pass over the residual streams.

The model keeps `hc` residual streams, `[T, hc * d]` bf16. Around each
attention and MLP block it

1. adds the previous block's output to every stream, scaled per stream by
   that block's post gates: `h_i = bf16(post_i * out + h_i)` (optional),
   after that block's output RMSNorm (optional, numerics as in step 3);
2. computes the iHC gates from the RMS-normalized streams:
   `mixes = (flat(h) @ hc_fn.T) * rsqrt(mean(flat(h)^2) + hc_rms_eps)`, the
   f32 products made without rounding by one bf16 matmul against `hc_fn` split into
   three bf16 parts (the streams are bf16),
   `pre = sigmoid(mixes[:hc] * scale_0 + base[:hc]) + hc_eps`,
   `post = magnitude * sigmoid(mixes[hc:] * scale_1 + base[hc:]) + hc_eps`;
3. reduces the streams, `y = bf16(sum_i pre_i * h_i)`, and applies the
   block's RMSNorm: `x = bf16(y * rsqrt(mean(y^2) + eps) * weight)` in f32.

`hc_mix` returns the updated streams, `x` and `post`, for a grid over
token blocks. `hidden` may also be one stream `[T, d]` standing for `hc`
equal streams (the token embeddings entering the first layer): the kernel
reads it for every stream, so the streams are never materialized before the
first block output is added.

The layer's scales, biases and norm weights come as stacks of every layer's
copies, with their indices (`kernels/layer_stacks.py`).
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.cost_estimate import estimate, nbytes
from vllm_torchtpu.kernels.layer_stacks import pick_row, row_block_bytes, row_spec
from vllm_torchtpu.models.hy_v4_flash.kernels import scoped_vmem_limit

DEFAULT_BLOCK_TOKENS = 64


def _rms_norm(x, weight, eps):
    """RMSNorm of f32 `x` in f32 (f32 `weight`), one cast at the end (the
    TPU RMSNorm)."""
    var = jnp.mean(x * x, axis=1, keepdims=True)
    return x * lax.rsqrt(var + eps) * weight


def _bf16_parts(x):
    """f32 `x` `[r, k]` as three bf16 parts stacked on rows, `[3r, k]`, whose
    sum is `x`: each part holds the next 8 bits of the significand."""
    hi = x.astype(jnp.bfloat16).astype(jnp.float32)
    mid = (x - hi).astype(jnp.bfloat16).astype(jnp.float32)
    lo = x - hi - mid
    return jnp.concatenate([hi, mid, lo], axis=0).astype(jnp.bfloat16)


def _mix(
    streams,
    idx_ref,
    fn_ref,
    scale_ref,
    base_ref,
    w_ref,
    x_ref,
    post_ref,
    *,
    hc_rms_eps,
    hc_eps,
    magnitude,
    norm_eps,
):
    """Gates from f32 `streams` (each `[bt, d]`); writes `x` and `post`."""
    dim = streams[0].shape[1]
    n = fn_ref.shape[0]
    sumsq = jnp.zeros((streams[0].shape[0], 1), jnp.float32)
    # The streams hold bf16 values, so one bf16 pass against the three parts
    # of `hc_fn` makes the f32 products without rounding. On a v6e, an
    # f32 x f32 matmul took six passes for 8 output columns (observed).
    fn_parts = _bf16_parts(fn_ref[...])
    by_part = jnp.zeros((streams[0].shape[0], 3 * n), jnp.float32)
    for i, h in enumerate(streams):
        sumsq += jnp.sum(h * h, axis=1, keepdims=True)
        by_part += lax.dot_general(
            h.astype(jnp.bfloat16),
            fn_parts[:, i * dim : (i + 1) * dim],
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
    mixes = by_part[:, :n] + by_part[:, n : 2 * n] + by_part[:, 2 * n :]
    hc = len(streams)
    rstd = lax.rsqrt(sumsq / (hc * dim) + hc_rms_eps)
    # The scales and biases come as SMEM scalars, the layer's column of
    # each stack: the pre gates take the first scale, the post gates the
    # second.
    lane = lax.broadcasted_iota(jnp.int32, (1, n), 1)
    col = idx_ref[0]
    scale = jnp.where(lane < hc, scale_ref[0, col], scale_ref[1, col])
    base = jnp.zeros((1, n), jnp.float32)
    col = idx_ref[1]
    for j in range(n):
        base = jnp.where(lane == j, base_ref[j, col], base)
    gates = jax.nn.sigmoid(mixes * rstd * scale + base)
    pre = gates[:, :hc] + hc_eps
    post_ref[...] = magnitude * gates[:, hc:] + hc_eps

    y = pre[:, :1] * streams[0]
    for i in range(1, hc):
        y += pre[:, i : i + 1] * streams[i]
    y = y.astype(x_ref.dtype).astype(jnp.float32)
    weight = pick_row(w_ref[...], idx_ref[2])
    x_ref[...] = _rms_norm(y, weight, norm_eps).astype(x_ref.dtype)


def _stream(h_ref, i, dim):
    """Stream `i` of `[bt, hc * d]` streams, or the one stream `[bt, d]`
    that stands for all of them."""
    if h_ref.shape[1] == dim:
        return h_ref[...]
    return h_ref[:, pl.ds(i * dim, dim)]


def _mix_kernel(idx_ref, h_ref, fn_ref, *refs, hc, **kw):
    dim = fn_ref.shape[1] // hc
    streams = [_stream(h_ref, i, dim).astype(jnp.float32) for i in range(hc)]
    _mix(streams, idx_ref, fn_ref, *refs, **kw)


def _add_mix_kernel(
    idx_ref, h_ref, out_ref, post_in_ref, *refs, hc, out_norm_eps, **kw
):
    if out_norm_eps is None:
        out_w_ref = None
        fn_ref, scale_ref, base_ref, w_ref, h_out_ref, x_ref, post_ref = refs
    else:
        out_w_ref, fn_ref, scale_ref, base_ref, w_ref, h_out_ref, x_ref, post_ref = refs
    dim = out_ref.shape[1]
    out = out_ref[...].astype(jnp.float32)
    if out_w_ref is not None:
        out = _rms_norm(out, pick_row(out_w_ref[...], idx_ref[3]), out_norm_eps)
        out = out.astype(out_ref.dtype).astype(jnp.float32)
    gate = post_in_ref[...]
    streams = []
    for i in range(hc):
        h = _stream(h_ref, i, dim)
        h = (gate[:, i : i + 1] * out + h.astype(jnp.float32)).astype(h.dtype)
        h_out_ref[:, pl.ds(i * dim, dim)] = h
        streams.append(h.astype(jnp.float32))
    _mix(streams, idx_ref, fn_ref, scale_ref, base_ref, w_ref, x_ref, post_ref, **kw)


def hc_mix(
    hidden: jax.Array,
    out: jax.Array | None,
    post: jax.Array | None,
    hc_fn: jax.Array,
    hc_scale: jax.Array,
    hc_base: jax.Array,
    norm_weight: jax.Array,
    indices: jax.Array,
    *,
    hc_rms_eps: float,
    hc_eps: float,
    magnitude: float,
    norm_eps: float,
    out_norm_weight: jax.Array | None = None,
    out_norm_eps: float = 0.0,
    block_tokens: int = DEFAULT_BLOCK_TOKENS,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Add the previous block's output (if any), gate and reduce the streams.

    Args:
        hidden: `[T, hc * d]` bf16 residual streams, or `[T, d]` for `hc`
            equal streams.
        out: `[T, d]` previous block output, or None to skip step 1.
        post: `[T, hc]` f32 post gates for `out`.
        hc_fn: `[2 * hc, hc * d]` f32 gate projection.
        hc_scale: `[2, L]` f32 stack of the layers' pre and post scales.
        hc_base: `[2 * hc, L]` f32 stack of the layers' biases.
        norm_weight: `[L, d]` stack of the layers' RMSNorm weights.
        indices: `[3]` int32 (`[4]` with `out_norm_weight`): this layer's
            column of `hc_scale` and of `hc_base`, its row of `norm_weight`
            (and of `out_norm_weight`).
        out_norm_weight: `[L', d]` stack of the RMSNorm weights for `out`, or
            None to add `out` as it is.
        out_norm_eps: That RMSNorm's epsilon.
        interpret: Run the Pallas interpreter (CPU tests).

    Returns:
        (streams `[T, hc * d]` (`hidden` itself without `out`), normalized
        reduction `x` `[T, d]`, post gates `[T, hc]` f32).
    """
    tokens, in_width = hidden.shape
    two_hc, width = hc_fn.shape
    hc = two_hc // 2
    dim = width // hc
    if in_width not in (dim, width) or norm_weight.shape[1] != dim:
        raise ValueError("hc_fn / norm_weight do not match the streams")
    if hc_scale.shape[0] != 2 or hc_base.shape[0] != two_hc:
        raise ValueError("hc_scale / hc_base do not match hc_fn")
    assert indices.shape == (3 if out_norm_weight is None else 4,), indices.shape
    assert indices.dtype == jnp.int32, indices.dtype
    bt = min(block_tokens, tokens)
    grid = (pl.cdiv(tokens, bt),)
    scale = hc_scale.astype(jnp.float32)
    base = hc_base.astype(jnp.float32)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)

    def rows(cols):
        return pl.BlockSpec((bt, cols), lambda t, idx: (t, 0))

    def whole(shape):
        return pl.BlockSpec(shape, lambda t, idx: (0,) * len(shape))

    params = [
        whole((two_hc, width)),
        smem,
        smem,
        row_spec(norm_weight, lambda t, idx: idx[2]),
    ]
    x_shape = jax.ShapeDtypeStruct((tokens, dim), hidden.dtype)
    post_shape = jax.ShapeDtypeStruct((tokens, hc), jnp.float32)
    kw = dict(
        hc=hc,
        hc_rms_eps=hc_rms_eps,
        hc_eps=hc_eps,
        magnitude=magnitude,
        norm_eps=norm_eps,
    )
    compiler_params = pltpu.CompilerParams(
        dimension_semantics=("parallel",),
        vmem_limit_bytes=scoped_vmem_limit(interpret=interpret),
    )
    mode = pltpu.InterpretParams() if interpret else False
    # The gate matmul against hc_fn's three bf16 parts; per stream value a
    # multiply-add for the sum of squares and one for the reduction; per
    # token a sigmoid per gate and the two rsqrt.
    flops = 2 * tokens * width * 3 * two_hc + 4 * tokens * width
    transcendentals = tokens * (two_hc + 2)
    params_bytes = nbytes(
        indices, hidden, hc_fn, scale, base, x_shape, post_shape
    ) + row_block_bytes(norm_weight)
    if out is not None:
        assert post is not None
        out_params = []
        out_specs = []
        out_eps = None
        if out_norm_weight is not None:
            if out_norm_weight.shape[1] != dim:
                raise ValueError("out_norm_weight does not match the streams")
            out_params = [out_norm_weight]
            out_specs = [row_spec(out_norm_weight, lambda t, idx: idx[3])]
            out_eps = out_norm_eps
        streams = jax.ShapeDtypeStruct((tokens, width), hidden.dtype)
        # Plus the multiply-add of `out` into each stream, and its RMSNorm.
        cost = estimate(
            flops=flops + 2 * tokens * width,
            transcendentals=transcendentals + (out_norm_weight is not None) * tokens,
            bytes_accessed=params_bytes
            + nbytes(out, post_shape, streams)
            + sum(row_block_bytes(w) for w in out_params),
        )
        new_hidden, x, new_post = pl.pallas_call(
            functools.partial(_add_mix_kernel, out_norm_eps=out_eps, **kw),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                grid=grid,
                in_specs=[
                    rows(in_width),
                    rows(dim),
                    rows(hc),
                    *out_specs,
                    *params,
                ],
                out_specs=[rows(width), rows(dim), rows(hc)],
            ),
            out_shape=[streams, x_shape, post_shape],
            cost_estimate=cost,
            compiler_params=compiler_params,
            interpret=mode,
            name="hy4_flash_hc_add_mix",
        )(
            indices,
            hidden,
            out,
            post.astype(jnp.float32),
            *out_params,
            hc_fn,
            scale,
            base,
            norm_weight,
        )
        return new_hidden, x, new_post
    x, new_post = pl.pallas_call(
        functools.partial(_mix_kernel, **kw),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=grid,
            in_specs=[rows(in_width), *params],
            out_specs=[rows(dim), rows(hc)],
        ),
        out_shape=[x_shape, post_shape],
        cost_estimate=estimate(
            flops=flops, transcendentals=transcendentals, bytes_accessed=params_bytes
        ),
        compiler_params=compiler_params,
        interpret=mode,
        name="hy4_flash_hc_mix",
    )(indices, hidden, hc_fn, scale, base, norm_weight)
    return hidden, x, new_post
