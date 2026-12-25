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
"""Query preparation for MLA and its DSA indexer: GPT-J rope (and, for MLA,
the W_UK absorb) in one kernel.

A q projection writes `[T, H * head_dim]`: per head, its rows are tokens. The
MLA attention kernels read `[T, H, lkv]` and `[T, H, rope]`, the indexer
`[T, H, head_dim]`: per token, their rows are heads. Done as separate XLA ops,
the head-batched absorb and the interleaved rope each move q between those two
layouts and back through HBM. Here each grid step reads a token block of
several heads in the projection's own layout, works on one head at a time, and
swaps tokens and heads in VMEM before the store. The arithmetic is the XLA
ops' (bf16 matmul with f32 accumulation; rope in f32, rounded once), so the
outputs are bit-identical to theirs.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

LANES = 128
# One bf16 sublane tile: of the outputs' head axis, and of q's token axis.
SUBLANE_TILE = 16
HEADS_PER_STEP = SUBLANE_TILE
MAX_BLOCK_TOKENS = 256


def supports_q_prep(num_heads: int, head_dim: int, rope_dim: int) -> bool:
    """Whether `mla_q_prep` takes bf16 q of this layout: whole head tiles, and
    each head's rope inside its last lane tile."""
    return (
        num_heads % HEADS_PER_STEP == 0
        and head_dim % LANES == 0
        and rope_dim % 2 == 0
        and 0 < rope_dim <= LANES
    )


def _block_tokens(num_tokens: int) -> int:
    block = MAX_BLOCK_TOKENS
    while num_tokens % block:
        block //= 2
    return block


def _gptj_rope(cs_ref):
    """`rotate(x)` for f32 `[bt, LANES]` rows whose rope lanes line up with the
    `(cos_i, sin_i)` pairs in `cs_ref`; other lanes come out as garbage.

    out[2i] = x[2i] cos_i - x[2i+1] sin_i;  out[2i+1] = x[2i+1] cos_i + x[2i] sin_i
    """
    even = jax.lax.broadcasted_iota(jnp.int32, cs_ref.shape, 1) % 2 == 0

    def to_odd(x):  # lane 2i + 1 <- lane 2i
        return pltpu.roll(x, 1, 1)

    def to_even(x):  # lane 2i <- lane 2i + 1
        return pltpu.roll(x, LANES - 1, 1)

    cs = cs_ref[...].astype(jnp.float32)
    cos = jnp.where(even, cs, to_odd(cs))
    sin = jnp.where(even, -to_even(cs), cs)

    def rotate(x):
        return x * cos + jnp.where(even, to_even(x), to_odd(x)) * sin

    return rotate


def _q_prep_kernel(q_ref, w_ref, cs_ref, ql_ref, q_pe_ref):
    """One token block x `HEADS_PER_STEP` heads.

    q_ref [bt, heads * head_dim]; w_ref [heads, nope, lkv]; cs_ref [bt, LANES],
    the rope's pairs in the last `rope` lanes, where each head's last lane tile
    holds its rope part; ql_ref [bt, heads, lkv]; q_pe_ref [bt, heads, rope].
    """
    heads, nope, _ = w_ref.shape
    rope = q_pe_ref.shape[-1]
    head_dim = q_ref.shape[-1] // heads
    rotate = _gptj_rope(cs_ref)
    ql, q_pe = [], []
    for h in range(heads):
        start = h * head_dim
        ql.append(
            jnp.dot(
                q_ref[:, start : start + nope],
                w_ref[h],
                preferred_element_type=jnp.float32,
            ).astype(ql_ref.dtype)
        )
        x = q_ref[:, start + head_dim - LANES : start + head_dim]
        q_pe.append(rotate(x.astype(jnp.float32)).astype(q_pe_ref.dtype))
    ql_ref[...] = jnp.swapaxes(jnp.stack(ql), 0, 1)
    q_pe_ref[...] = jnp.swapaxes(jnp.stack(q_pe), 0, 1)[:, :, LANES - rope :]


def _rope_heads_kernel(q_ref, cs_ref, out_ref, *, rope_dim):
    """One token block x `HEADS_PER_STEP` heads: q_ref [bt, heads * LANES], each
    head's rope part in its first `rope_dim` lanes, as in cs_ref [bt, LANES];
    out_ref [bt, heads, LANES]."""
    heads = out_ref.shape[1]
    rotate = _gptj_rope(cs_ref)
    is_rope = jax.lax.broadcasted_iota(jnp.int32, cs_ref.shape, 1) < rope_dim
    out = []
    for h in range(heads):
        x = q_ref[:, h * LANES : (h + 1) * LANES]
        out.append(jnp.where(is_rope, rotate(x.astype(jnp.float32)).astype(x.dtype), x))
    out_ref[...] = jnp.swapaxes(jnp.stack(out), 0, 1)


def _pad_tokens(x: jax.Array) -> jax.Array:
    """`x` with its token axis padded to whole sublane tiles; serving's token
    buckets are whole tiles already."""
    padded = -(-x.shape[0] // SUBLANE_TILE) * SUBLANE_TILE
    return jnp.pad(x, ((0, padded - x.shape[0]), (0, 0)))


@functools.partial(jax.jit, static_argnames=("rope_dim",))
def mla_q_prep(
    q: jax.Array,
    w_uk_t: jax.Array,
    cos_sin: jax.Array,
    *,
    rope_dim: int,
) -> tuple[jax.Array, jax.Array]:
    """Absorbed q_nope and rotated q_pe from the q projection's output.

    Args:
      q: `[T, H * (nope + rope)]`, each head's nope then rope part.
      w_uk_t: `[H, nope, lkv]`, the absorb weight (`W_UK_T`).
      cos_sin: `[T, rope]`, `(cos_i, sin_i)` interleaved per pair, the rope's
        own rows rounded to q's dtype.
      rope_dim: rope width of a head.

    Returns:
      `ql_nope [T, H, lkv]` (q_nope @ W_UK_T per head) and `q_pe [T, H, rope]`
      (GPT-J rope of each head's rope part), both in q's dtype.
    """
    num_tokens = q.shape[0]
    num_heads, nope_dim, lkv_dim = w_uk_t.shape
    head_dim = q.shape[1] // num_heads
    assert head_dim == nope_dim + rope_dim, (q.shape, w_uk_t.shape, rope_dim)
    assert cos_sin.shape == (num_tokens, rope_dim), (cos_sin.shape, q.shape)
    assert q.dtype == w_uk_t.dtype == cos_sin.dtype == jnp.bfloat16, (
        q.dtype,
        w_uk_t.dtype,
        cos_sin.dtype,
    )
    assert supports_q_prep(num_heads, head_dim, rope_dim)
    heads = HEADS_PER_STEP
    q = _pad_tokens(q)
    cos_sin = _pad_tokens(jnp.pad(cos_sin, ((0, 0), (LANES - rope_dim, 0))))
    padded_tokens = q.shape[0]
    block = _block_tokens(padded_tokens)
    ql_nope, q_pe = pl.pallas_call(
        _q_prep_kernel,
        # Head groups outermost: a group's weights stay in VMEM across its
        # token blocks.
        grid=(num_heads // heads, padded_tokens // block),
        in_specs=[
            pl.BlockSpec((block, heads * head_dim), lambda g, i: (i, g)),
            pl.BlockSpec((heads, nope_dim, lkv_dim), lambda g, i: (g, 0, 0)),
            pl.BlockSpec((block, LANES), lambda g, i: (i, 0)),
        ],
        out_specs=[
            pl.BlockSpec((block, heads, lkv_dim), lambda g, i: (i, g, 0)),
            pl.BlockSpec((block, heads, rope_dim), lambda g, i: (i, g, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((padded_tokens, num_heads, lkv_dim), q.dtype),
            jax.ShapeDtypeStruct((padded_tokens, num_heads, rope_dim), q.dtype),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        name="mla_q_prep",
    )(q, w_uk_t, cos_sin)
    return ql_nope[:num_tokens], q_pe[:num_tokens]


def supports_rope_heads(num_heads: int, head_dim: int, rope_dim: int) -> bool:
    """Whether `rope_heads` takes bf16 q of this layout: one lane tile per head,
    whole head tiles."""
    return (
        head_dim == LANES
        and num_heads % HEADS_PER_STEP == 0
        and rope_dim % 2 == 0
        and 0 < rope_dim <= LANES
    )


@functools.partial(jax.jit, static_argnames=("num_heads", "rope_dim"))
def rope_heads(
    q: jax.Array, cos_sin: jax.Array, *, num_heads: int, rope_dim: int
) -> jax.Array:
    """`[T, H, head_dim]` q with each head's leading `rope_dim` lanes rotated.

    Args:
      q: `[T, H * head_dim]`, each head's rope then nope part.
      cos_sin: `[T, rope]`, `(cos_i, sin_i)` interleaved per pair, the rope's
        own rows rounded to q's dtype.
      num_heads: H.
      rope_dim: rope width of a head.
    """
    num_tokens = q.shape[0]
    head_dim = q.shape[1] // num_heads
    assert q.dtype == cos_sin.dtype == jnp.bfloat16, (q.dtype, cos_sin.dtype)
    assert cos_sin.shape == (num_tokens, rope_dim), (cos_sin.shape, q.shape)
    assert supports_rope_heads(num_heads, head_dim, rope_dim)
    q = _pad_tokens(q)
    cos_sin = _pad_tokens(jnp.pad(cos_sin, ((0, 0), (0, LANES - rope_dim))))
    padded_tokens = q.shape[0]
    block = _block_tokens(padded_tokens)
    heads = HEADS_PER_STEP
    out = pl.pallas_call(
        functools.partial(_rope_heads_kernel, rope_dim=rope_dim),
        grid=(num_heads // heads, padded_tokens // block),
        in_specs=[
            pl.BlockSpec((block, heads * head_dim), lambda g, i: (i, g)),
            pl.BlockSpec((block, LANES), lambda g, i: (i, 0)),
        ],
        out_specs=pl.BlockSpec((block, heads, head_dim), lambda g, i: (i, g, 0)),
        out_shape=jax.ShapeDtypeStruct((padded_tokens, num_heads, head_dim), q.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary")
        ),
        name="rope_heads",
    )(q, cos_sin)
    return out[:num_tokens]
