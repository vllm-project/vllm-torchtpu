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
"""MLA query preparation: the W_UK absorb and the GPT-J rope in one kernel.

The q projection writes `[T, H * (nope + rope)]`: per head, its rows are
tokens. The MLA attention kernels read `[T, H, lkv]` and `[T, H, rope]`: per
token, its rows are heads. Done as separate XLA ops, the head-batched absorb
and the interleaved rope each move q between those two layouts and back
through HBM. Here each grid step reads one token block of `HEADS_PER_STEP`
heads in the projection's own layout, absorbs and rotates them per head, and
swaps tokens and heads in VMEM before the store. The arithmetic is the XLA
chain's (bf16 matmul with f32 accumulation; rope in f32, rounded once), so the
outputs are bit-identical to it.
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


def _q_prep_kernel(q_ref, w_ref, cs_ref, ql_ref, q_pe_ref):
    """One token block x `HEADS_PER_STEP` heads.

    q_ref [bt, heads * head_dim]; w_ref [heads, nope, lkv]; cs_ref [bt, LANES],
    the rotated unit pairs `(cos_i, sin_i)` in the last `rope` lanes, aligned
    with each head's rope lanes; ql_ref [bt, heads, lkv]; q_pe_ref
    [bt, heads, rope].
    """
    heads, nope, _ = w_ref.shape
    rope = q_pe_ref.shape[-1]
    head_dim = q_ref.shape[-1] // heads
    even = jax.lax.broadcasted_iota(jnp.int32, cs_ref.shape, 1) % 2 == 0

    def to_odd(x):  # lane 2i + 1 <- lane 2i
        return pltpu.roll(x, 1, 1)

    def to_even(x):  # lane 2i <- lane 2i + 1
        return pltpu.roll(x, LANES - 1, 1)

    # out[2i] = x[2i] cos_i - x[2i+1] sin_i;  out[2i+1] = x[2i+1] cos_i + x[2i] sin_i
    cs = cs_ref[...].astype(jnp.float32)
    cos = jnp.where(even, cs, to_odd(cs))
    sin = jnp.where(even, -to_even(cs), cs)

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
        x = q_ref[:, start + head_dim - LANES : start + head_dim].astype(jnp.float32)
        pair = jnp.where(even, to_even(x), to_odd(x))
        q_pe.append((x * cos + pair * sin).astype(q_pe_ref.dtype))
    ql_ref[...] = jnp.swapaxes(jnp.stack(ql), 0, 1)
    q_pe_ref[...] = jnp.swapaxes(jnp.stack(q_pe), 0, 1)[:, :, LANES - rope :]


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
    # Serving's token buckets are whole tiles already.
    padded_tokens = -(-num_tokens // SUBLANE_TILE) * SUBLANE_TILE
    q = jnp.pad(q, ((0, padded_tokens - num_tokens), (0, 0)))
    cos_sin = jnp.pad(cos_sin, ((0, padded_tokens - num_tokens), (LANES - rope_dim, 0)))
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
