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
the W_UK absorb, optionally after the q_b projection) in one kernel.

A q projection writes `[T, H * head_dim]`: per head, its rows are tokens. The
MLA attention kernels read `[T, H, lkv]` and `[T, H, rope]`, the indexer
`[T, H, head_dim]`: per token, their rows are heads. Done as separate XLA ops,
the head-batched absorb and the interleaved rope each move q between those two
layouts and back through HBM. Here each grid step reads a token block of
several heads in the projection's own layout, works on one head at a time, and
swaps tokens and heads in VMEM before the store. The arithmetic is the XLA
ops' (bf16 matmul with f32 accumulation; rope in f32, rounded once), so the
outputs are bit-identical to theirs.

`mla_qb_q_prep` also runs the per-channel W8A8 FP8 q_b projection in the same
kernel, so its `[T, H * head_dim]` output never goes through HBM. Each step
then projects a whole head group's q for its token block with fp8 MXU dots
(f32 accumulation, scaled by the row and column scales and rounded to bf16 as
XLA's fusion does) before the absorb and rope.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental import xla_metadata
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.quantized_matmul.util import quantize_tensor

LANES = 128
# One bf16 sublane tile: of the outputs' head axis, and of q's token axis.
SUBLANE_TILE = 16
HEADS_PER_STEP = SUBLANE_TILE
MAX_BLOCK_TOKENS = 256
# `mla_qb_q_prep`: 512-token blocks halve the projection weight pushes of 256
# (tpu7x, T=1024: 106 vs 118 us per call with the quantize glue); heads per
# projection dot; and a VMEM limit that holds the weight and output blocks
# double-buffered up to the QB_MAX_* sizes (~58 MiB at 512 tokens).
QB_MAX_BLOCK_TOKENS = 512
QB_DOT_HEADS = 4
QB_MAX_Q_LORA_RANK = 2048
QB_MAX_HEAD_DIM = 256
QB_MAX_LKV_DIM = 512
QB_VMEM_LIMIT_BYTES = 60 * 1024 * 1024


def supports_q_prep(num_heads: int, head_dim: int, rope_dim: int) -> bool:
    """Whether `mla_q_prep` takes bf16 q of this layout: whole head tiles, and
    each head's rope inside its last lane tile."""
    return (
        num_heads % HEADS_PER_STEP == 0
        and head_dim % LANES == 0
        and rope_dim % 2 == 0
        and 0 < rope_dim <= LANES
    )


def _block_tokens(num_tokens: int, max_block: int = MAX_BLOCK_TOKENS) -> int:
    block = max_block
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


def _qb_q_prep_kernel(
    x_ref, x_scale_ref, w_ref, w_scale_ref, w_uk_ref, cs_ref, ql_ref, q_pe_ref
):
    """One token block x `HEADS_PER_STEP` heads, from the quantized latent.

    x_ref [bt, q_lora] fp8 and x_scale_ref [bt, 1] f32 (the rows and their
    scales); w_ref [q_lora, heads * head_dim] fp8 and w_scale_ref
    [1, heads * head_dim] f32 (the q_b weight columns of these heads and their
    scales); the rest as in `_q_prep_kernel`.
    """
    heads, nope, _ = w_uk_ref.shape
    rope = q_pe_ref.shape[-1]
    head_dim = w_ref.shape[-1] // heads
    rotate = _gptj_rope(cs_ref)
    x_scale = x_scale_ref[...]
    # All projections first, then the absorbs, then the ropes: interleaving
    # them per dot schedules worse (T=1024: +5 us).
    q_heads = []
    for d in range(heads // QB_DOT_HEADS):
        cols = slice(d * QB_DOT_HEADS * head_dim, (d + 1) * QB_DOT_HEADS * head_dim)
        acc = jnp.dot(x_ref[...], w_ref[:, cols], preferred_element_type=jnp.float32)
        q = ((acc * x_scale) * w_scale_ref[:, cols]).astype(ql_ref.dtype)
        q_heads += [
            q[:, j * head_dim : (j + 1) * head_dim] for j in range(QB_DOT_HEADS)
        ]
    ql = [
        jnp.dot(q[:, :nope], w_uk_ref[h], preferred_element_type=jnp.float32).astype(
            ql_ref.dtype
        )
        for h, q in enumerate(q_heads)
    ]
    q_pe = [
        rotate(q[:, head_dim - LANES :].astype(jnp.float32)).astype(q_pe_ref.dtype)
        for q in q_heads
    ]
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


def supports_qb_q_prep(
    num_heads: int, head_dim: int, rope_dim: int, q_lora_rank: int, lkv_dim: int
) -> bool:
    """Whether `mla_qb_q_prep` takes this layout: `mla_q_prep`'s, with the
    projection's contraction in whole lane tiles and its blocks inside the
    VMEM limit."""
    return (
        supports_q_prep(num_heads, head_dim, rope_dim)
        and q_lora_rank % LANES == 0
        and q_lora_rank <= QB_MAX_Q_LORA_RANK
        and head_dim <= QB_MAX_HEAD_DIM
        and lkv_dim <= QB_MAX_LKV_DIM
    )


@functools.partial(jax.jit, static_argnames=("rope_dim", "scheduling_group_id"))
def mla_qb_q_prep(
    q_c: jax.Array,
    w_q: jax.Array,
    w_scale: jax.Array,
    w_uk_t: jax.Array,
    cos_sin: jax.Array,
    *,
    rope_dim: int,
    scheduling_group_id: int | None = None,
) -> tuple[jax.Array, jax.Array]:
    """`mla_q_prep` of the per-channel W8A8 FP8 q_b projection of `q_c`.

    Bit-identical to `xla_quantized_matmul(q_c, w_q, w_scale)` followed by
    `mla_q_prep`: the rows are quantized by the same XLA ops, and the kernel
    contracts and scales them as XLA's fusion does.

    Args:
      q_c: `[T, q_lora]` bf16, the normed latent.
      w_q: `[q_lora, H * (nope + rope)]` float8_e4m3fn, the q_b weight in the
        canonical `(k, n)` layout.
      w_scale: `[H * (nope + rope)]` f32, its per-column scales.
      w_uk_t, cos_sin, rope_dim: as in `mla_q_prep`.
      scheduling_group_id: XLA scheduling group of the kernel, to run it while
        an asynchronous op of the same group is in flight. None: ungrouped.

    Returns:
      `ql_nope [T, H, lkv]` and `q_pe [T, H, rope]`, as `mla_q_prep`.
    """
    num_tokens, q_lora_rank = q_c.shape
    num_heads, nope_dim, lkv_dim = w_uk_t.shape
    head_dim = nope_dim + rope_dim
    assert w_q.shape == (q_lora_rank, num_heads * head_dim), (w_q.shape, q_c.shape)
    assert w_scale.shape == (num_heads * head_dim,), w_scale.shape
    assert cos_sin.shape == (num_tokens, rope_dim), (cos_sin.shape, q_c.shape)
    assert q_c.dtype == w_uk_t.dtype == cos_sin.dtype == jnp.bfloat16, (
        q_c.dtype,
        w_uk_t.dtype,
        cos_sin.dtype,
    )
    assert w_q.dtype == jnp.float8_e4m3fn and w_scale.dtype == jnp.float32, (
        w_q.dtype,
        w_scale.dtype,
    )
    assert supports_qb_q_prep(num_heads, head_dim, rope_dim, q_lora_rank, lkv_dim)
    x_q, x_scale = quantize_tensor(q_c, w_q.dtype)
    heads = HEADS_PER_STEP
    x_q = _pad_tokens(x_q)
    x_scale = _pad_tokens(x_scale)
    cos_sin = _pad_tokens(jnp.pad(cos_sin, ((0, 0), (LANES - rope_dim, 0))))
    padded_tokens = x_q.shape[0]
    block = _block_tokens(padded_tokens, QB_MAX_BLOCK_TOKENS)
    group_cols = heads * head_dim
    ql_nope, q_pe = pl.pallas_call(
        _qb_q_prep_kernel,
        # Head groups outermost: a group's weights stay in VMEM across its
        # token blocks.
        grid=(num_heads // heads, padded_tokens // block),
        in_specs=[
            pl.BlockSpec((block, q_lora_rank), lambda g, i: (i, 0)),
            pl.BlockSpec((block, 1), lambda g, i: (i, 0)),
            pl.BlockSpec((q_lora_rank, group_cols), lambda g, i: (0, g)),
            pl.BlockSpec((1, group_cols), lambda g, i: (0, g)),
            pl.BlockSpec((heads, nope_dim, lkv_dim), lambda g, i: (g, 0, 0)),
            pl.BlockSpec((block, LANES), lambda g, i: (i, 0)),
        ],
        out_specs=[
            pl.BlockSpec((block, heads, lkv_dim), lambda g, i: (i, g, 0)),
            pl.BlockSpec((block, heads, rope_dim), lambda g, i: (i, g, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((padded_tokens, num_heads, lkv_dim), q_c.dtype),
            jax.ShapeDtypeStruct((padded_tokens, num_heads, rope_dim), q_c.dtype),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=QB_VMEM_LIMIT_BYTES,
        ),
        name="mla_qb_q_prep",
    )(x_q, x_scale, w_q, w_scale.reshape(1, -1), w_uk_t, cos_sin)
    if scheduling_group_id is not None:
        ql_nope, q_pe = xla_metadata.set_xla_metadata(
            (ql_nope, q_pe), _scheduling_group_id=scheduling_group_id
        )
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
