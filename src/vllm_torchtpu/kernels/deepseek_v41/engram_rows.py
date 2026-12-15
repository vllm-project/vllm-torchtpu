# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 Engram: host-staged FP8 rows to BF16 in one Pallas pass.

The host stages a layer's rows as int32 words, all ``[T, cols, dim]`` FP8
bytes (little-endian, four per word) and then the ``[T, cols, dim // block]``
E8M0 scale bytes (``Engram.prepare_embeddings``). This kernel unpacks and
dequantizes them with the arithmetic of ``engram.dequant_fp8_rows``: the exact
FP32 value of each FP8 byte times the exact power of two of its scale, one
BF16 rounding, and +0 under the invalid scale byte 255. The result is bitwise
equal to that function's.

Per 128-word row of a token, the four byte planes are reordered into element
order by one MXU product with a fixed one-hot matrix: the bytes are integers
below 256, exact in BF16, and every output takes exactly one of them.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

LANES = 128
BYTES = 4  # per int32 word
INVALID_SCALE = 255


def supports(cols: int, dim: int, block: int, tokens: int) -> bool:
    """Whether `staged_rows` takes this staging layout and token count."""
    # A 128-element group then spans exactly one scale word.
    return (
        tokens > 0
        and tokens % 8 == 0
        and (cols * dim) % (BYTES * LANES) == 0
        and BYTES * block == LANES
    )


def _token_tile(tokens: int) -> int:
    for tile in (128, 64, 32, 16, 8):
        if tokens % tile == 0:
            return tile
    raise ValueError(f"{tokens=} must be a multiple of 8")


@functools.cache
def _byte_order() -> np.ndarray:
    """One-hot ``[512, 512]``: byte ``j`` of word ``i`` (lane ``128 j + i`` of
    the stacked byte planes) -> element ``4 i + j``."""
    order = np.zeros((BYTES * LANES, BYTES * LANES), np.float32)
    for j in range(BYTES):
        order[j * LANES + np.arange(LANES), BYTES * np.arange(LANES) + j] = 1.0
    return order


def _fp8_e4m3fn_to_f32(b: jax.Array) -> jax.Array:
    """FP8 E4M3FN bytes (int32 0..255) -> their exact FP32 values."""
    magnitude = b & 0x7F
    sign = (b & 0x80) << 24
    # Normal bytes: rebias the exponent (7 -> 127) and widen the mantissa.
    normal = (magnitude << 20) + (120 << 23)
    # Exponent 0: the mantissa times 2**-9, exact in FP32.
    sub = pltpu.bitcast(magnitude.astype(jnp.float32) * (2.0**-9), jnp.int32)
    bits = jnp.where(magnitude < 8, sub, normal) | sign
    nan = jnp.where(magnitude == 0x7F, jnp.int32(0x7FC00000) | sign, bits)
    return pltpu.bitcast(nan, jnp.float32)


def _kernel(raw_ref, scale_ref, order_ref, out_ref, *, word_rows, block):
    tokens = scale_ref.shape[0]
    lane = jax.lax.broadcasted_iota(jnp.int32, (tokens, LANES), 1)
    # Group `word` of 128 elements takes scale word `word`, one byte per block.
    scale_shift = (lane // block) * 8
    order = order_ref[...]
    for k in range(word_rows):
        words = raw_ref[pl.ds(k, tokens, stride=word_rows), :]
        planes = [
            ((words >> (8 * j)) & 0xFF).astype(jnp.float32).astype(jnp.bfloat16)
            for j in range(BYTES)
        ]
        raw = jnp.dot(
            jnp.concatenate(planes, axis=1), order, preferred_element_type=jnp.float32
        ).astype(jnp.int32)
        values = _fp8_e4m3fn_to_f32(raw)
        for q in range(BYTES):
            word = BYTES * k + q
            scale = (scale_ref[:, word : word + 1] >> scale_shift) & 0xFF
            power = pltpu.bitcast(scale << 23, jnp.float32)
            group = values[:, q * LANES : (q + 1) * LANES]
            out_ref[:, pl.ds(word * LANES, LANES)] = jnp.where(
                scale == INVALID_SCALE, 0.0, group * power
            ).astype(out_ref.dtype)


def staged_rows(
    words: jax.Array, *, cols: int, dim: int, block: int, interpret: bool = False
) -> jax.Array:
    """``[T, words_per_token]`` int32 staging -> ``[T, cols * dim]`` BF16 rows.

    Row ``t`` of ``words`` is only a view of the flat buffer: raw words fill its
    first ``T * cols * dim / 4`` words and scale words follow.
    """
    tokens = words.shape[0]
    if not supports(cols, dim, block, tokens):
        raise ValueError(
            f"unsupported Engram staging {cols=} {dim=} {block=} {tokens=}"
        )
    elems = cols * dim
    raw_words = elems // BYTES
    scale_words = elems // block // BYTES
    word_rows = raw_words // LANES
    flat = words.reshape(-1)
    raw = flat[: tokens * raw_words].reshape(tokens * word_rows, LANES)
    scales = flat[tokens * raw_words : tokens * (raw_words + scale_words)].reshape(
        tokens, scale_words
    )
    tile = _token_tile(tokens)
    return pl.pallas_call(
        functools.partial(_kernel, word_rows=word_rows, block=block),
        grid=(tokens // tile,),
        in_specs=[
            pl.BlockSpec((tile * word_rows, LANES), lambda i: (i, 0)),
            pl.BlockSpec((tile, scale_words), lambda i: (i, 0)),
            pl.BlockSpec((BYTES * LANES, BYTES * LANES), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((tile, elems), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((tokens, elems), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interpret,
        name="engram_staged_rows",
    )(raw, scales, jnp.asarray(_byte_order(), jnp.bfloat16))
