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
"""Rotate and quantize a step's K/V heads into 4-bit cache rows in one Pallas
pass: `msa_fp4.quantize(msa_fp4.rotate_keys(x))` of every head of ``k`` and
``v``, written as the cache rows ``[K_0 | V_0 | ... | K_G-1 | V_G-1]``.

As XLA fusions (8K tokens, 4 heads, c64 twin j-9a9fccc2) the rotation wrote
f32 keys and values (16 MB each) for the quantize to read back, and the
interleave of the nibbles into rows was another copy: ~50 us per layer.
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.minimax_m3.kernels import msa_fp4

BLOCK_TOKENS = 512
# Steps of at least this many tokens use the kernel (`msa.write_fp4`); decode
# steps keep the XLA fusions (as `msa_dcp_heads.HEAD_PARALLEL_MIN_TOKENS`).
MIN_TOKENS = 2048


def _quantize(x: jax.Array, h: jax.Array) -> tuple[jax.Array, jax.Array]:
    """`msa_fp4.quantize(msa_fp4.rotate_keys(x))` op for op: (int32 nibbles,
    f32 scales ``[rows, 1]``)."""
    y = jnp.dot(x, h, preferred_element_type=jnp.float32)
    amax = jnp.max(jnp.abs(y), axis=-1, keepdims=True)
    inv = jnp.where(amax > 0, msa_fp4.INT4_MAX / jnp.where(amax > 0, amax, 1.0), 0.0)
    q = jnp.clip(jnp.round(y * inv), -msa_fp4.INT4_MAX, msa_fp4.INT4_MAX)
    return q.astype(jnp.int32) & 0xF, amax / msa_fp4.INT4_MAX


def _kernel(h_ref, k_ref, v_ref, rows_ref, scales_ref, *, heads, head_dim):
    for h in range(heads):
        for i, x_ref in enumerate((k_ref, v_ref)):
            nibbles, scale = _quantize(
                x_ref[:, h * head_dim : (h + 1) * head_dim], h_ref[...]
            )
            col = (2 * h + i) * head_dim
            rows_ref[:, col : col + head_dim] = nibbles.astype(rows_ref.dtype)
            scales_ref[2 * h + i : 2 * h + i + 1, :] = scale.T


def quantize_kv_rows(
    k: jax.Array, v: jax.Array, *, interpret: bool = False
) -> tuple[jax.Array, jax.Array]:
    """bf16 ``k``/``v [T, G, D]`` -> (uint8 nibble rows ``[T, 2 * G * D]``,
    f32 scales ``[T, 2 * G]`` ordered ``[k_0, v_0, ..., k_G-1, v_G-1]``)."""
    num_tokens, heads, head_dim = k.shape
    block_t = min(num_tokens, BLOCK_TOKENS)
    rows, scales = pl.pallas_call(
        lambda *refs: _kernel(*refs, heads=heads, head_dim=head_dim),
        grid=(pl.cdiv(num_tokens, block_t),),
        in_specs=[
            pl.BlockSpec((head_dim, head_dim), lambda i: (0, 0)),
            pl.BlockSpec((block_t, heads * head_dim), lambda i: (i, 0)),
            pl.BlockSpec((block_t, heads * head_dim), lambda i: (i, 0)),
        ],
        out_specs=[
            pl.BlockSpec((block_t, 2 * heads * head_dim), lambda i: (i, 0)),
            pl.BlockSpec((2 * heads, block_t), lambda i: (0, i)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((num_tokens, 2 * heads * head_dim), jnp.uint8),
            jax.ShapeDtypeStruct((2 * heads, num_tokens), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interpret,
        name="minimax_m3_msa_quantize_kv_rows",
    )(
        jnp.asarray(msa_fp4.hadamard(head_dim), jnp.bfloat16),
        k.reshape(num_tokens, -1),
        v.reshape(num_tokens, -1),
    )
    return rows, scales.T


# `pack_kv_rows` words, lane ``i`` of a token: bits 0-15 its index query's
# lane i (bf16), 16-19 / 20-23 its K / V nibble i, 24-31 byte ``i % 4`` of
# its K (lanes 0-3) or V (lanes 4-7) scale.
_K_SHIFT, _V_SHIFT, _SCALE_SHIFT = 16, 20, 24


def _pack_kernel(h_ref, x_ref, o_ref, *, head_dim):
    d = head_dim
    k, k_scale = _quantize(x_ref[:, :d], h_ref[...])
    v, v_scale = _quantize(x_ref[:, d : 2 * d], h_ref[...])
    index_q = jax.lax.bitcast_convert_type(x_ref[:, 2 * d :], jnp.uint16)
    lane = jax.lax.broadcasted_iota(jnp.uint32, k.shape, 1)
    scale = jnp.where(
        lane < 4,
        jax.lax.bitcast_convert_type(k_scale, jnp.uint32),
        jax.lax.bitcast_convert_type(v_scale, jnp.uint32),
    )
    scale_byte = jnp.where(lane < 8, (scale >> (8 * (lane % 4))) & 0xFF, 0)
    words = (
        index_q.astype(jnp.uint32)
        | (k.astype(jnp.uint32) << _K_SHIFT)
        | (v.astype(jnp.uint32) << _V_SHIFT)
        | (scale_byte << _SCALE_SHIFT)
    )
    o_ref[...] = jax.lax.bitcast_convert_type(words, jnp.int32)


def pack_kv_rows(rows: jax.Array, *, interpret: bool = False) -> jax.Array:
    """bf16 ``[T, 3 * D]`` rows ``[k | v | index_q]`` of one KV head -> int32
    ``[T, D]`` words carrying the index queries bit for bit and K / V as the
    nibbles and scales `quantize_kv_rows` makes of them, for a group
    all-gather of 2 / 3 of the bytes (`unpack_group_rows` reverses it)."""
    num_tokens, width = rows.shape
    head_dim = width // 3
    block_t = min(num_tokens, BLOCK_TOKENS)
    return pl.pallas_call(
        lambda *refs: _pack_kernel(*refs, head_dim=head_dim),
        grid=(pl.cdiv(num_tokens, block_t),),
        in_specs=[
            pl.BlockSpec((head_dim, head_dim), lambda i: (0, 0)),
            pl.BlockSpec((block_t, width), lambda i: (i, 0)),
        ],
        out_specs=pl.BlockSpec((block_t, head_dim), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((num_tokens, head_dim), jnp.int32),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interpret,
        name="minimax_m3_msa_pack_kv_rows",
    )(jnp.asarray(msa_fp4.hadamard(head_dim), jnp.bfloat16), rows)


def unpack_group_rows(
    parts: jax.Array, kv_head_replicas: int
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """A DCP group's all-gathered `pack_kv_rows` words ``[dcp, T / R, D]``
    (rank ``h * R + j`` sends part ``j`` of KV head ``h``'s tokens, R =
    `kv_head_replicas`) -> (bf16 index queries ``[T, G, D]``, the uint8
    nibble rows and f32 scales of `quantize_kv_rows`), G = dcp / R."""
    dcp, part, head_dim = parts.shape
    num_tokens = part * kv_head_replicas
    # Head h's tokens in order: its replicas' parts are consecutive ranks.
    # int32 throughout: a bitcast of the gathered words to uint32 was a copy.
    heads = [
        parts[h : h + kv_head_replicas].reshape(num_tokens, head_dim)
        for h in range(0, dcp, kv_head_replicas)
    ]
    index_q = jnp.stack(
        [
            jax.lax.bitcast_convert_type((w & 0xFFFF).astype(jnp.uint16), jnp.bfloat16)
            for w in heads
        ],
        axis=1,
    )
    # Lane blocks concatenated: a stacked [T, G, 2, D] took relayout copies.
    rows = jnp.concatenate(
        [
            ((w >> s) & 0xF).astype(jnp.uint8)
            for w in heads
            for s in (_K_SHIFT, _V_SHIFT)
        ],
        axis=-1,
    )
    shift = 8 * jnp.arange(4, dtype=jnp.int32)
    scales = jnp.concatenate(
        [
            (((w[:, lanes] >> _SCALE_SHIFT) & 0xFF) << shift).sum(
                axis=-1, keepdims=True, dtype=jnp.int32
            )
            for w in heads
            for lanes in (slice(0, 4), slice(4, 8))
        ],
        axis=-1,
    )
    return index_q, rows, jax.lax.bitcast_convert_type(scales, jnp.float32)
