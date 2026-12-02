# SPDX-License-Identifier: Apache-2.0
"""Tile-local PLE normalized BF16 product and FP32 reduction."""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Eight-row tiles bound live operands; neutral padding handles partial tiles.
# Steps of fewer tokens take one tile of their own size (no padding copies).
_TOKEN_TILE = 8
_VECTOR_WIDTH = 128
# Accumulate four 128-lane vectors, reduce the lanes, then add the blocks
# in FP32 before converting the result to BF16.
_REDUCTION_BLOCK = 4 * _VECTOR_WIDTH


def stream_dot(key_f32, query_f32, key_scale, query_scale, key_weight, query_weight):
    """One stream's BF16 [T, 1] normalized gate dot from FP32 [T, H] raw slices,
    FP32 [T, 1] inverse RMS and BF16 [H] norm weights (a multiple of
    ``_REDUCTION_BLOCK`` lanes)."""
    tile, hidden = key_f32.shape
    kw = 1.0 + key_weight.astype(jnp.float32)[None, :]
    qw = 1.0 + query_weight.astype(jnp.float32)[None, :]
    key_bf16 = (key_f32 * key_scale * kw).astype(jnp.bfloat16)
    query_bf16 = (query_f32 * query_scale * qw).astype(jnp.bfloat16)
    product_bf16 = (
        key_bf16.astype(jnp.float32) * query_bf16.astype(jnp.float32)
    ).astype(jnp.bfloat16)
    product_f32 = product_bf16.astype(jnp.float32)

    dot_f32 = jnp.zeros((tile, 1), jnp.float32)
    for block in range(hidden // _REDUCTION_BLOCK):
        start = block * _REDUCTION_BLOCK
        values = product_f32[:, start : start + _REDUCTION_BLOCK]
        lanes = values[:, :_VECTOR_WIDTH]
        for vector in range(1, _REDUCTION_BLOCK // _VECTOR_WIDTH):
            start = vector * _VECTOR_WIDTH
            lanes = lanes + values[:, start : start + _VECTOR_WIDTH]
        partial = jnp.sum(lanes, axis=-1, keepdims=True)
        dot_f32 = dot_f32 + partial
    return dot_f32.astype(jnp.bfloat16)


def _gate_dot_kernel(
    key, query, key_inv, query_inv, key_weight, query_weight, out, *, streams, hidden
):
    tile = out.shape[0]
    # Stream slices use a two-dimensional VMEM layout.
    result = jnp.zeros((tile, streams), jnp.bfloat16)
    column = jnp.arange(streams)[None, :]
    for stream in range(streams):
        start = stream * hidden
        dot = stream_dot(
            key[:, pl.ds(start, hidden)].astype(jnp.float32),
            query[:, pl.ds(start, hidden)].astype(jnp.float32),
            key_inv[:, pl.ds(stream, 1)].astype(jnp.float32),
            query_inv[:, pl.ds(stream, 1)].astype(jnp.float32),
            key_weight[pl.ds(start, hidden)],
            query_weight[pl.ds(start, hidden)],
        )
        result = jnp.where(column == stream, dot, result)
    out[...] = result


def normalized_gate_dot(
    key: jax.Array,
    query: jax.Array,
    key_inv: jax.Array,
    query_inv: jax.Array,
    key_weight: jax.Array,
    query_weight: jax.Array,
    *,
    streams: int,
    interpret: bool = False,
) -> jax.Array:
    """Return BF16 [T, S] normalized gate dots.

    Key and query are BF16 [T, S*H], inverse RMS statistics are FP32 [T, S],
    and weights are BF16 [S*H].
    """
    tokens, channels = key.shape
    if streams <= 0 or channels % streams:
        raise ValueError(f"PLE gate channels={channels} must divide streams={streams}")
    hidden = channels // streams
    if (
        hidden <= 0
        or query.shape != key.shape
        or key_inv.shape != (tokens, streams)
        or query_inv.shape != (tokens, streams)
    ):
        raise ValueError(
            "PLE gate requires matching raw operands and per-stream RMS stats"
        )
    if key.dtype != jnp.bfloat16 or query.dtype != jnp.bfloat16:
        raise ValueError("PLE gate raw operands must be BF16")
    if key_weight.shape != (channels,) or query_weight.shape != (channels,):
        raise ValueError("PLE gate norm weights must cover all stream channels")
    if tokens == 0:
        return jnp.empty((0, streams), jnp.bfloat16)
    tile = min(tokens, _TOKEN_TILE)
    padded_tokens = pl.cdiv(tokens, tile) * tile
    padded_hidden = pl.cdiv(hidden, _REDUCTION_BLOCK) * _REDUCTION_BLOCK

    def raw(x):
        return jnp.pad(
            x.reshape(tokens, streams, hidden),
            ((0, padded_tokens - tokens), (0, 0), (0, padded_hidden - hidden)),
        ).reshape(padded_tokens, streams * padded_hidden)

    def weight(w):
        return jnp.pad(
            w.reshape(streams, hidden), ((0, 0), (0, padded_hidden - hidden))
        ).reshape(streams * padded_hidden)

    key_inv = jnp.pad(key_inv, ((0, padded_tokens - tokens), (0, 0)))
    query_inv = jnp.pad(query_inv, ((0, padded_tokens - tokens), (0, 0)))
    wide = pl.BlockSpec((tile, streams * padded_hidden), lambda row: (row, 0))
    narrow = pl.BlockSpec((tile, streams), lambda row: (row, 0))
    weights = pl.BlockSpec((streams * padded_hidden,), lambda row: (0,))
    dot = pl.pallas_call(
        functools.partial(_gate_dot_kernel, streams=streams, hidden=padded_hidden),
        out_shape=jax.ShapeDtypeStruct((padded_tokens, streams), jnp.bfloat16),
        grid=(padded_tokens // tile,),
        in_specs=(wide, wide, narrow, narrow, weights, weights),
        out_specs=narrow,
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interpret,
        name="ple_normalized_gate_dot",
    )(
        raw(key),
        raw(query),
        key_inv,
        query_inv,
        weight(key_weight),
        weight(query_weight),
    )
    return dot[:tokens]
