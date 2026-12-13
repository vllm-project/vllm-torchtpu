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
"""NeoX rotation of a block of qkv rows, written straight into RPA v3's inputs.

`rope_qkv_rows` takes rows of a fused qkv projection (q heads, then one k
head, then one v head, head_dim 128) and the rows' `[cos | sin]`, and writes
the rotated queries in `prepare_inputs`' packed layout
(`[1, T, num_q_heads // 2, 2, 128]`) and the rotated keys with the values as
`merge_kv` packs them (`[T, 1, 2, 128]`), into one block of rows of each. A
row block's call can update buffers that earlier calls filled, in place, so a
layer that projects its tokens in several row chunks fills RPA's inputs chunk
by chunk with no concatenation and no relayout.

The arithmetic is `rope_in_graph._rotate_neox_full_fp32`'s:
`x * [cos | cos] + swap_halves(x) * [-sin | sin]` in float32, rounded to the
output dtype.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

HEAD_DIM = 128
_HALF = HEAD_DIM // 2
# Rows per grid step and per loop iteration in it.
_BLOCK_ROWS = 512
_SLAB_ROWS = 16


def _rotate(x: jax.Array, cos2: jax.Array, sin2: jax.Array) -> jax.Array:
    return x * cos2 + pltpu.roll(x, _HALF, 1) * sin2


def _pack_pair(row0: jax.Array, row1: jax.Array) -> jax.Array:
    """Two float32 rows rounded to bf16 in one word, as bf16 packs a pair of
    rows: row0 in the low half."""
    return pltpu.pack_elementwise([row0, row1], packed_dtype=jnp.bfloat16)


def word_views(q_ref, kv_ref, num_rows: int, num_q_heads: int):
    """u32 views of a block of `num_rows` rows of the packed q
    (`[1, num_rows, num_q_heads // 2, 2, 128]`) and kv (`[num_rows, 1, 2, 128]`)
    refs: a word holds one head pair's element (q) or a row's k and v
    elements."""
    pairs = num_q_heads // 2
    return (
        q_ref.bitcast(jnp.uint32).reshape(num_rows * pairs, HEAD_DIM),
        kv_ref.bitcast(jnp.uint32).reshape(num_rows, HEAD_DIM),
    )


def store_rotated_rows(
    head, cos_sin, first_half, q_words, kv_words, *, row0, num_rows, num_q_heads
):
    """Rotates rows `[row0, row0 + num_rows)` of a qkv block by their float32
    `[cos | sin]` (`cos_sin`) and stores them into `word_views`: `head(h)` is
    head h's float32 rows (q heads, then one k head, then one v head) and
    `first_half` a [num_rows, 128] mask of the lanes below 64."""
    pairs = num_q_heads // 2
    sin_cos = pltpu.roll(cos_sin, _HALF, 1)
    cos2 = jnp.where(first_half, cos_sin, sin_cos)
    sin2 = jnp.where(first_half, -sin_cos, cos_sin)
    for p in range(pairs):
        q_words[pl.ds(row0 * pairs + p, num_rows, stride=pairs), :] = _pack_pair(
            _rotate(head(2 * p), cos2, sin2), _rotate(head(2 * p + 1), cos2, sin2)
        )
    kv_words[pl.ds(row0, num_rows), :] = _pack_pair(
        _rotate(head(num_q_heads), cos2, sin2), head(num_q_heads + 1)
    )


def _rope_qkv_kernel(qkv_ref, cos_sin_ref, *refs, num_q_heads, block_rows):
    q_ref, kv_ref = refs[-2:]
    q_words, kv_words = word_views(q_ref, kv_ref, block_rows, num_q_heads)
    first_half = jax.lax.broadcasted_iota(jnp.int32, (_SLAB_ROWS, HEAD_DIM), 1) < _HALF

    def slab(s, carry):
        r0 = pl.multiple_of(s * _SLAB_ROWS, _SLAB_ROWS)
        rows = pl.ds(r0, _SLAB_ROWS)

        def head(h):
            return qkv_ref[rows, pl.ds(h * HEAD_DIM, HEAD_DIM)].astype(jnp.float32)

        store_rotated_rows(
            head,
            cos_sin_ref[rows, :].astype(jnp.float32),
            first_half,
            q_words,
            kv_words,
            row0=r0,
            num_rows=_SLAB_ROWS,
            num_q_heads=num_q_heads,
        )
        return carry

    jax.lax.fori_loop(0, block_rows // _SLAB_ROWS, slab, 0, unroll=2)


def supports_heads(num_q_heads: int, num_kv_heads: int, head_dim: int) -> bool:
    """Whether the packed layouts `store_rotated_rows` writes take an
    attention of these heads (per rank)."""
    return num_kv_heads == 1 and num_q_heads % 2 == 0 and head_dim == HEAD_DIM


def supports(num_rows: int, num_q_heads: int, num_kv_heads: int, head_dim: int) -> bool:
    """Whether `rope_qkv_rows` takes row blocks of `num_rows` rows of this
    attention's heads."""
    return (
        supports_heads(num_q_heads, num_kv_heads, head_dim)
        and num_rows % _BLOCK_ROWS == 0
    )


def rope_qkv_rows(
    qkv: jax.Array,
    cos_sin: jax.Array,
    q: jax.Array | None = None,
    kv: jax.Array | None = None,
    *,
    block: int,
    num_tokens: int,
) -> tuple[jax.Array, jax.Array]:
    """Rotates `qkv` (`[n, (num_q_heads + 2) * 128]`, bf16) by `cos_sin`
    (`[n, 128]`, `[cos | sin]`) into rows `[block * n, (block + 1) * n)` of
    `q` (`[1, num_tokens, num_q_heads // 2, 2, 128]`) and `kv`
    (`[num_tokens, 1, 2, 128]`), in place. With `q` and `kv` None it returns
    new buffers whose other rows are unset."""
    n, width = qkv.shape
    num_q_heads = width // HEAD_DIM - 2
    assert qkv.dtype == jnp.bfloat16, qkv.dtype
    assert supports(n, num_q_heads, 1, HEAD_DIM), (n, width)
    assert cos_sin.shape == (n, HEAD_DIM), cos_sin.shape
    assert num_tokens % n == 0 and 0 <= block < num_tokens // n
    pairs = num_q_heads // 2
    offset = block * (n // _BLOCK_ROWS)
    in_specs = [
        pl.BlockSpec((_BLOCK_ROWS, width), lambda i: (i, 0)),
        pl.BlockSpec((_BLOCK_ROWS, HEAD_DIM), lambda i: (i, 0)),
    ]
    out_shape = (
        jax.ShapeDtypeStruct((1, num_tokens, pairs, 2, HEAD_DIM), qkv.dtype),
        jax.ShapeDtypeStruct((num_tokens, 1, 2, HEAD_DIM), qkv.dtype),
    )
    args = [qkv, cos_sin]
    aliases = {}
    if q is not None or kv is not None:
        assert q is not None and kv is not None
        assert (q.shape, kv.shape) == (out_shape[0].shape, out_shape[1].shape)
        in_specs += [pl.BlockSpec(memory_space=pl.ANY)] * 2
        args += [q, kv]
        aliases = {2: 0, 3: 1}
    return pl.pallas_call(
        functools.partial(
            _rope_qkv_kernel, num_q_heads=num_q_heads, block_rows=_BLOCK_ROWS
        ),
        grid=(n // _BLOCK_ROWS,),
        in_specs=in_specs,
        out_specs=(
            pl.BlockSpec(
                (1, _BLOCK_ROWS, pairs, 2, HEAD_DIM),
                lambda i: (0, offset + i, 0, 0, 0),
            ),
            pl.BlockSpec(
                (_BLOCK_ROWS, 1, 2, HEAD_DIM), lambda i: (offset + i, 0, 0, 0)
            ),
        ),
        out_shape=out_shape,
        input_output_aliases=aliases,
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        name=f"rope_qkv_rows_{block}",
    )(*args)
