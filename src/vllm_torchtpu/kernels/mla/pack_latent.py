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
"""A step's sparse-MLA cache words straight from the kv_a projection (Pallas).

The SparseCore cache writer takes each token's fp8 latent and fp8 RoPE key
packed into 32-bit words (`kv_cache_utils.pack_tokens`). XLA builds them in
five small fusions per layer (latent norm weight + fp8, latent words, k_pe
rope, rope fp8, rope words), each a few microseconds of fixed cost at
prefill sizes. This kernel reads the latent and k_pe columns of the
projection output once and writes both word arrays.

It keeps the unfused graph's roundings: `rms_norm` rounds `x * rsqrt` and
the weight product to bf16, the NeoX rope rounds each bf16 product, sum and
difference, and the fp8 cast clamps to the format's range first
(`static_per_tensor_quantize_tensor` at scale 1).
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.mla.kv_cache_utils import TILE_LANE_BYTES, WORD_BYTES

FP8_MAX = float(jnp.finfo(jnp.float8_e4m3fn).max)
# Tokens per grid step; buckets that are not a multiple take no kernel.
BLOCK_TOKENS = 512
# Grid step of the buckets that are a multiple: half the rope pack's MXU
# weight pushes per token.
LARGE_BLOCK_TOKENS = 1024
# Latent rows per inner step, sized to stay in vector registers.
SUB_TOKENS = 32
# Rows per rope step.
ROPE_ROWS = 128


def _bf16(x: jax.Array) -> jax.Array:
    """Round an f32 value to bf16 and widen it back (exact)."""
    return x.astype(jnp.bfloat16).astype(jnp.float32)


def _fp8_bytes(x: jax.Array) -> jax.Array:
    """Clamp to the fp8 range, cast, and widen each byte to a uint32 lane."""
    q = jnp.clip(x, -FP8_MAX, FP8_MAX).astype(jnp.float8_e4m3fn)
    return pltpu.bitcast(q, jnp.uint8).astype(jnp.uint32)


def _latent_words(kv_ref, inv_ref, w_ref, nope_ref):
    """The block's latent words. `inv_ref` holds the whole step's rms
    statistic, 128 tokens a row: a transpose puts each token's on its row."""
    lanes = TILE_LANE_BYTES
    first = pl.program_id(0) * (kv_ref.shape[0] // lanes)
    w = w_ref[...]
    for g in range(kv_ref.shape[0] // lanes):
        row = inv_ref[pl.ds(first + g, 1), :]
        col = jnp.transpose(jnp.broadcast_to(row, (lanes, lanes)))
        for r in range(0, lanes, SUB_TOKENS):
            rows = pl.ds(g * lanes + r, SUB_TOKENS)
            x = kv_ref[rows, :].astype(jnp.float32)
            inv = jnp.concatenate([col[r : r + SUB_TOKENS]] * (x.shape[-1] // lanes), 1)
            u = _fp8_bytes((x * inv).astype(jnp.bfloat16) * w)
            band = u.shape[-1] // WORD_BYTES
            words = u[:, :band]
            for b in range(1, WORD_BYTES):
                words = words | (u[:, b * band : (b + 1) * band] << (8 * b))
            nope_ref[rows, :] = words


def _lane_maps(rope_dim: int) -> tuple[np.ndarray, np.ndarray]:
    """0/1 and power-of-two lane maps the kernel applies on the MXU, where
    every output is one bf16 product or an integer sum below 2**24 (exact).

    `rope[0]` takes k_pe `[x1, x2]` to `[x2, x1]`; `rope[1]` / `rope[2]` take
    `[cos | sin]` to `C = [cos, cos]` / `S = [-sin, sin]`. `pack[0]` / `pack[1]` take
    `g` tokens' rope bytes, side by side in `g` 128-lane blocks, to the low
    three / the top byte of their words: token k's word j at lane
    `k * band + j` takes bytes `j + b * band`, b = 0..3, as `pack_tokens`.
    """
    lanes, h, band = TILE_LANE_BYTES, rope_dim // 2, rope_dim // WORD_BYTES
    rope = np.zeros((3, lanes, lanes), np.float32)
    for j in range(rope_dim):
        rope[0, (j + h) % rope_dim, j] = 1
        rope[1, j % h, j] = 1
        rope[2, h + j % h, j] = 1 if j >= h else -1
    g = lanes // band
    pack = np.zeros((2, g * lanes, lanes), np.float32)
    for k in range(g):
        for j in range(band):
            for b in range(WORD_BYTES):
                hi, scale = (1, 1) if b == WORD_BYTES - 1 else (0, 256**b)
                pack[hi, k * lanes + b * band + j, k * band + j] = scale
    return rope, pack


def _dot(x: jax.Array, m: jax.Array) -> jax.Array:
    return jnp.dot(x.astype(jnp.bfloat16), m, preferred_element_type=jnp.float32)


def _rope_bytes(pe_ref, cs_ref, maps_ref, bytes_ref, rows, *, rope_dim):
    # x * C + rot(x) * S with C = [cos, cos], S = [-sin, sin] and
    # rot(x) = [x2, x1] gives lanes [0, h) x1 * c - x2 * s and lanes [h, 2h)
    # x2 * c + x1 * s, with the products and the sum rounded as bf16 ops.
    pe = pe_ref[rows, :]
    lane = jax.lax.broadcasted_iota(jnp.int32, pe.shape, 1)
    pe = jnp.where(lane < rope_dim, pe, 0)  # lanes past the array: undefined
    cs = cs_ref[rows, :]
    c = _dot(cs, maps_ref[1, :rope_dim, :])
    s = _dot(cs, maps_ref[2, :rope_dim, :])
    rot = _dot(pe, maps_ref[0])
    o = _bf16(pe.astype(jnp.float32) * c) + _bf16(rot * s)
    bytes_ref[rows, :] = _fp8_bytes(_bf16(o)).astype(jnp.float32)


def _kernel(
    kv_ref,
    inv_ref,
    pe_ref,
    cs_ref,
    w_ref,
    maps_ref,
    pack_ref,
    nope_ref,
    rope_ref,
    bytes_ref,
    *,
    rope_dim,
):
    # One basic block, so the scheduler overlaps the latent's VPU work with
    # the rope's MXU work.
    _latent_words(kv_ref, inv_ref, w_ref, nope_ref)
    for r in range(0, kv_ref.shape[0], ROPE_ROWS):
        _rope_bytes(
            pe_ref,
            cs_ref,
            maps_ref,
            bytes_ref,
            pl.ds(r, ROPE_ROWS),
            rope_dim=rope_dim,
        )
    # Token t's words go to row t // g, lane block t % g: strided row loads
    # put each lane block's tokens side by side for the pack maps.
    g = pack_ref.shape[1] // TILE_LANE_BYTES
    rows = rope_ref.shape[0]
    x = jnp.concatenate(
        [bytes_ref[pl.ds(k, rows, stride=g), :] for k in range(g)], axis=1
    )
    low = _dot(x, pack_ref[0]).astype(jnp.int32).astype(jnp.uint32)
    top = _dot(x, pack_ref[1]).astype(jnp.int32).astype(jnp.uint32)
    rope_ref[...] = low | (top << 8 * (WORD_BYTES - 1))


def supports(
    num_tokens: int, width: int, kv_offset: int, kv_rank: int, rope_dim: int
) -> bool:
    """Whether `pack_latent` takes this step and projection layout."""
    rope_words = rope_dim // WORD_BYTES
    return (
        num_tokens % BLOCK_TOKENS == 0
        and kv_offset % kv_rank == 0
        and kv_rank % (WORD_BYTES * TILE_LANE_BYTES) == 0
        and (kv_offset + kv_rank) % TILE_LANE_BYTES == 0
        and 2 * rope_dim == TILE_LANE_BYTES
        and BLOCK_TOKENS * rope_words % (8 * TILE_LANE_BYTES) == 0
        and kv_offset + kv_rank + rope_dim <= width
    )


@functools.partial(
    jax.jit, static_argnames=("kv_offset", "kv_rank", "rope_dim", "interpret")
)
def pack_latent(
    qkv: jax.Array,
    inv_rms: jax.Array,
    norm_weight: jax.Array,
    cos_sin: jax.Array,
    *,
    kv_offset: int,
    kv_rank: int,
    rope_dim: int,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """The cache words of a step's MLA latents, from the kv_a projection.

    Args:
      qkv: bf16 `[T, W]` projection output; the latent is columns
        `[kv_offset, kv_offset + kv_rank)` and k_pe the `rope_dim` after it.
      inv_rms: f32 `[T]` or `[T, 1]`, `rsqrt(mean(latent ** 2) + eps)` as
        `rms_norm` computes it (left to XLA: a Pallas sum need not round the
        same).
      norm_weight: bf16 `[kv_rank]` kv_a_layernorm weight.
      cos_sin: bf16 `[T, rope_dim]` per-token `[cos | sin]` rows.
      kv_offset, kv_rank, rope_dim: the column layout above.

    Returns:
      `pack_tokens(fp8(rms_norm(latent)), kv_rank)` `[T, kv_rank // 4]` and
      `pack_tokens(fp8(rope(k_pe)), rope_dim)` `[T, rope_dim // 4]`, uint32.
    """
    tokens, width = qkv.shape
    assert supports(tokens, width, kv_offset, kv_rank, rope_dim), (
        tokens,
        width,
        kv_offset,
        kv_rank,
        rope_dim,
    )
    bt = LARGE_BLOCK_TOKENS if tokens % LARGE_BLOCK_TOKENS == 0 else BLOCK_TOKENS
    rope_words = rope_dim // WORD_BYTES
    rows_per_block = bt * rope_words // TILE_LANE_BYTES
    maps, pack = _lane_maps(rope_dim)
    nope, rope = pl.pallas_call(
        functools.partial(_kernel, rope_dim=rope_dim),
        grid=(tokens // bt,),
        in_specs=[
            pl.BlockSpec((bt, kv_rank), lambda i: (i, kv_offset // kv_rank)),
            pl.BlockSpec(
                (tokens // TILE_LANE_BYTES, TILE_LANE_BYTES), lambda i: (0, 0)
            ),
            pl.BlockSpec(
                (bt, TILE_LANE_BYTES),
                lambda i: (i, (kv_offset + kv_rank) // TILE_LANE_BYTES),
            ),
            pl.BlockSpec((bt, rope_dim), lambda i: (i, 0)),
            pl.BlockSpec((1, kv_rank), lambda i: (0, 0)),
            pl.BlockSpec(maps.shape, lambda i: (0, 0, 0)),
            pl.BlockSpec(pack.shape, lambda i: (0, 0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((bt, kv_rank // WORD_BYTES), lambda i: (i, 0)),
            pl.BlockSpec((rows_per_block, TILE_LANE_BYTES), lambda i: (i, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((tokens, kv_rank // WORD_BYTES), jnp.uint32),
            jax.ShapeDtypeStruct(
                (tokens * rope_words // TILE_LANE_BYTES, TILE_LANE_BYTES), jnp.uint32
            ),
        ],
        scratch_shapes=[pltpu.VMEM((bt, TILE_LANE_BYTES), jnp.float32)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        name="pack_latent",
        interpret=interpret,
    )(
        qkv,
        inv_rms.reshape(tokens // TILE_LANE_BYTES, TILE_LANE_BYTES),
        qkv,
        cos_sin,
        norm_weight.reshape(1, kv_rank),
        jnp.asarray(maps, jnp.bfloat16),
        jnp.asarray(pack, jnp.bfloat16),
    )
    # Row-major, the [T * w / 128, 128] words are the [T, w] token rows.
    return nope, rope.reshape(tokens, rope_words)
