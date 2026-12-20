# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 Engram: exchanged HBM-lookup rows to token-major BF16 rows.

The HBM lookup (``engram_hbm``) exchanges prefill-bucket rows head-major:
FP8 bytes ``[ranks, heads, T, dim]`` and E8M0 scale bytes ``[ranks, heads, T,
dim // block]``. This kernel dequantizes them into ``[T, ranks * heads * dim]``
BF16 rows (each token's heads in head-shard order) with the arithmetic of
``engram_hbm.dequant``: the exact FP32 value of each FP8 byte times the exact
power of two of its scale, one BF16 rounding, and +0 under the invalid scale
byte 255. Bitwise equal to it.

Written by a kernel, the rows reach the K/V projection token-major. Left to
XLA, the head-major exchange and the row-wise quantization of the projection
make it lay the tokens out minor, and the projection's FP8 dot then reads a
transposed operand (211 vs 153 us at 1024 tokens on tpu7x).

Each scale's power of two spreads over its ``block`` lanes by a one-hot MXU
product: powers of two and 0/1 flags are exact in BF16, and every output
lane takes exactly one of them.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

INVALID_SCALE = 255
TILE = 128  # tokens per grid step


def supports(dim: int, block: int, tokens: int) -> bool:
    """Whether `exchanged_rows` takes rows of this width, block and count."""
    return dim % 128 == 0 and dim % block == 0 and tokens > 0 and tokens % TILE == 0


@functools.cache
def _block_spread(blocks: int, block: int) -> np.ndarray:
    """One-hot ``[blocks, blocks * block]``: scale ``b`` -> its lanes."""
    spread = np.zeros((blocks, blocks * block), np.float32)
    for b in range(blocks):
        spread[b, b * block : (b + 1) * block] = 1.0
    return spread


def _kernel(raw_ref, scale_ref, spread_ref, out_ref):
    ranks, heads, _, dim = raw_ref.shape
    spread = spread_ref[...]
    for r in range(ranks):
        for h in range(heads):
            scale = scale_ref[r, h].astype(jnp.int32)
            invalid = scale == INVALID_SCALE
            power = jnp.where(
                invalid, 0.0, pltpu.bitcast(scale << 23, jnp.float32)
            ).astype(jnp.bfloat16)
            power = jnp.dot(power, spread, preferred_element_type=jnp.float32)
            dropped = jnp.dot(
                invalid.astype(jnp.bfloat16), spread, preferred_element_type=jnp.float32
            )
            values = pltpu.bitcast(raw_ref[r, h], jnp.float8_e4m3fn).astype(jnp.float32)
            out_ref[:, pl.ds((r * heads + h) * dim, dim)] = jnp.where(
                dropped > 0, 0.0, values * power
            ).astype(out_ref.dtype)


def exchanged_rows(
    raw: jax.Array, scale: jax.Array, *, block: int, interpret: bool = False
) -> jax.Array:
    """u8 ``[ranks, heads, T, dim]`` FP8 bytes and u8 ``[ranks, heads, T,
    dim // block]`` scale bytes -> BF16 ``[T, ranks * heads * dim]``."""
    ranks, heads, tokens, dim = raw.shape
    if not supports(dim, block, tokens):
        raise ValueError(f"unsupported exchanged Engram rows {dim=} {block=} {tokens=}")
    blocks = dim // block
    return pl.pallas_call(
        _kernel,
        grid=(tokens // TILE,),
        in_specs=[
            pl.BlockSpec((ranks, heads, TILE, dim), lambda i: (0, 0, i, 0)),
            pl.BlockSpec((ranks, heads, TILE, blocks), lambda i: (0, 0, i, 0)),
            pl.BlockSpec((blocks, dim), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((TILE, ranks * heads * dim), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((tokens, ranks * heads * dim), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interpret,
        name="engram_exchanged_rows",
    )(raw, scale, jnp.asarray(_block_spread(blocks, block), jnp.bfloat16))
