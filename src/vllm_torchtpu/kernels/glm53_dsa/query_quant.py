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
"""Pallas kernel for the GLM-5.3-Flash indexer query: FWHT-128, ue8m0 FP8, weights.

One pass over ``q`` replaces the XLA program of :func:`kpool.quantize_query`
followed by :func:`kpool.indexer_weights`, which lowers the seven butterfly
stages to about two fusions each plus relayout copies, each a full fp32 round
trip through HBM.

Numerics are those of that XLA program on TPU, bit for bit. XLA's default
``xla_allow_excess_precision`` elides the ``f32 -> bf16 -> f32`` round trip
between the rotation and the quantizer, so the served program quantizes the
fp32 rotation; this kernel does the same (``quantize_query_fp32_reference``).

Layout: each group of 128 query rows (4 tokens x 32 heads) is transposed so
that features sit on sublanes and rows on lanes. A strided re-read of the
transpose puts features ``j + 8 * i + 64 * h`` (sublane ``i``) in vreg
``(h, j)``, so the stride 1, 2 and 4 butterflies pair whole vregs; a contiguous
re-read then puts features ``8 * k + i`` in vreg ``k`` for strides 8 to 64.
Every stage is one add or subtract per vreg, in the reference's fp32 order.
"""

import functools
import math

import jax
import jax.experimental.pallas as pl
import jax.experimental.pallas.tpu as pltpu
import jax.numpy as jnp

from vllm_torchtpu.kernels.glm53_dsa import kpool

_LANES = 128
_SUBLANES = 8
# Tokens per grid step and per inner iteration. Measured at 8192 tokens
# (anvil probe, tpu7x): 32-token iterations 182 us, 16-token 236 us.
_BLOCK_TOKENS = 128
_GROUP_TOKENS = 32


def quantize_query_fp32_reference(
    q: jax.Array, weights: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """What the kernel computes, in plain JAX: no bf16 round after the FWHT."""
    q8, q_scale = kpool.ue8m0_quantize(kpool.fwht128(q.astype(jnp.float32)))
    return q8, kpool.indexer_weights(weights, q_scale)


def _butterfly(tiles: list[jax.Array], stride: int) -> list[jax.Array]:
    out = list(tiles)
    for k in range(len(tiles)):
        if k & stride == 0:
            a, b = tiles[k], tiles[k + stride]
            out[k], out[k + stride] = a + b, a - b
    return out


def _row_scales_to_heads(scale: jax.Array, heads: int) -> jax.Array:
    """``[1, 128]`` scales of rows ``heads * t + h`` -> ``[128 // heads, heads]``."""
    tokens = _LANES // heads
    shape = (tokens, _LANES)
    token = jax.lax.broadcasted_iota(jnp.int32, shape, 0)
    lane = jax.lax.broadcasted_iota(jnp.int32, shape, 1)
    m = jnp.where(lane // heads == token, jnp.broadcast_to(scale, shape), 0.0)
    shift = heads
    while shift < _LANES:  # fold token t's lanes down to lanes [0, heads)
        m = jnp.maximum(m, pltpu.roll(m, shift, 1))
        shift *= 2
    return m[:, :heads]


def _query_quant_kernel(q_ref, w_ref, q8_ref, wout_ref, t_ref, *, group: int):
    block, heads, dim = q_ref.shape
    chunks = group * heads // _LANES
    vregs = dim // _SUBLANES

    def body(i, carry):
        rows = pl.ds(pl.multiple_of(i * group, group), group)
        x = q_ref[rows].astype(jnp.float32).reshape(group * heads, dim)
        # Phases run across all chunks so their scratch accesses stay ordered
        # while the arithmetic of different chunks overlaps.
        for c in range(chunks):
            t_ref[c] = x[c * _LANES : (c + 1) * _LANES].T
        tiles = [
            [
                t_ref.at[c][pl.ds(j + 64 * h, _SUBLANES, stride=_SUBLANES), :]
                for h in range(2)
                for j in range(_SUBLANES)
            ]
            for c in range(chunks)
        ]
        for c in range(chunks):
            for stride in (1, 2, 4):
                tiles[c] = _butterfly(tiles[c], stride)
            for h in range(2):
                for j in range(_SUBLANES):
                    t_ref.at[c][pl.ds(j + 64 * h, _SUBLANES, stride=_SUBLANES), :] = (
                        tiles[c][_SUBLANES * h + j]
                    )
        values, scales = [], []
        for c in range(chunks):
            t = [t_ref[c, pl.ds(_SUBLANES * k, _SUBLANES), :] for k in range(vregs)]
            for stride in (1, 2, 4, 8):
                t = _butterfly(t, stride)
            t = [v * jnp.float32(kpool.FWHT128_SCALE) for v in t]
            amax = jnp.abs(t[0])
            for v in t[1:]:
                amax = jnp.maximum(amax, jnp.abs(v))
            scale, inverse = kpool.ue8m0_scale(jnp.max(amax, axis=0, keepdims=True))
            fmax = kpool.FP8_E4M3_MAX
            v = jnp.concatenate([jnp.clip(u * inverse, -fmax, fmax) for u in t], axis=0)
            values.append(v.T)
            scales.append(_row_scales_to_heads(scale, heads))
        q8 = jnp.concatenate(values, axis=0).reshape(group, heads, dim)
        q8_ref[rows] = q8.astype(q8_ref.dtype)
        head_scale = jnp.concatenate(scales, axis=0)
        w = w_ref[rows] * head_scale
        wout_ref[rows] = w * jnp.float32(kpool.INDEXER_WEIGHT_SCALE)
        return carry

    jax.lax.fori_loop(0, block // group, body, 0)


@functools.partial(
    jax.jit, static_argnames=("block_tokens", "group_tokens", "interpret")
)
def quantize_query_weights(
    q: jax.Array,
    weights: jax.Array,
    *,
    block_tokens: int = _BLOCK_TOKENS,
    group_tokens: int = _GROUP_TOKENS,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """FWHT-128 + ue8m0 FP8 queries and their folded head weights, in one kernel.

    Args:
        q: ``[T, H, 128]`` bf16 indexer queries. ``T`` is padded internally to
            whole 128-row groups (``128 // H`` tokens).
        weights: ``[T, H]`` fp32 head gate ``H_fp32 @ wp_fp32``.

    Returns:
        ``(q_fp8 [T, H, 128] float8_e4m3fn, w [T, H] float32)``, equal to
        :func:`quantize_query_fp32_reference`.
    """
    tokens, heads, dim = q.shape
    if (
        dim != kpool.INDEX_HEAD_DIM
        or _LANES % heads
        or weights.shape != (tokens, heads)
    ):
        raise ValueError(f"unsupported shapes q={q.shape} weights={weights.shape}")
    # A row-sharded indexer quantizes T / TP rows: 2 at the 16-token bucket.
    padded = -(-tokens // (_LANES // heads)) * (_LANES // heads)
    if padded != tokens:
        q = jnp.pad(q, ((0, padded - tokens), (0, 0), (0, 0)))
        weights = jnp.pad(weights, ((0, padded - tokens), (0, 0)))
    block = min(block_tokens, padded)
    group = math.gcd(block, group_tokens)
    if group * heads % _LANES:
        raise ValueError(
            f"{group}-token groups of {heads} heads are not 128-row aligned"
        )
    q8, w = pl.pallas_call(
        functools.partial(_query_quant_kernel, group=group),
        grid=(pl.cdiv(padded, block),),
        in_specs=[
            pl.BlockSpec((block, heads, dim), lambda t: (t, 0, 0)),
            pl.BlockSpec((block, heads), lambda t: (t, 0)),
        ],
        out_specs=[
            pl.BlockSpec((block, heads, dim), lambda t: (t, 0, 0)),
            pl.BlockSpec((block, heads), lambda t: (t, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((padded, heads, dim), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((padded, heads), jnp.float32),
        ],
        scratch_shapes=[
            pltpu.VMEM((group * heads // _LANES, dim, _LANES), jnp.float32)
        ],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interpret,
    )(q, weights.astype(jnp.float32))
    return q8[:tokens], w[:tokens]
