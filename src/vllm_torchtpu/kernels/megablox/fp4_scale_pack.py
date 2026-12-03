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
"""bf16 fp4 expert block scales, two per int32 word (TPU_MOE_FP4_SCALE_BF16).

The NVFP4 MoE kernel scale is f32 ``[G, K/qb, 1, N]``. Packed, it is int32
``[G, K/qb, 1, N/2]``: in the 256-column block ``b``, word ``b*128 + i`` holds
``bf16(scale[..., b*256 + i])`` in its low half and
``bf16(scale[..., b*256 + 128 + i])`` in its high half.

Why words and not a bf16 array: a bf16 ``[..., 1, N]`` array takes a (2, 128)
tile on TPU (bf16 packs two rows per sublane), so its one row is padded to two
and it keeps the f32 bytes. The int32 words keep the (1, 128) f32 tiling and
halve the scale bytes (decode MoE: -0.885 of 30.08 MB per expert, -2.9%).

A word decodes with one shift or one mask and a bitcast, and the two halves of
a 256-column block are two whole 128-lane vregs, so the streamed decode kernel
decodes in VMEM with no lane shuffles. A bf16 value is exact in f32, so a
kernel fed the packed scales gives bitwise the result of the same kernel fed
``round_bf16(scale)`` in f32.
"""

import jax
import jax.numpy as jnp

COLS = 256  # columns per packed block
HALF = COLS // 2  # words per block (one lane-width of int32)
PACKED_DTYPE = jnp.int32
_HI_MASK = -65536  # 0xFFFF0000 as int32


def round_bf16(scale: jax.Array) -> jax.Array:
    """The f32 scale rounded to the nearest bf16 (what packing keeps)."""
    return scale.astype(jnp.bfloat16).astype(jnp.float32)


def is_packed(scale) -> bool:
    return scale is not None and jnp.dtype(scale.dtype) == jnp.dtype(PACKED_DTYPE)


def supports(n: int) -> bool:
    return n % COLS == 0


def pack(scale: jax.Array) -> jax.Array:
    """f32 ``[..., N]`` -> int32 ``[..., N/2]`` (bf16 round to nearest even)."""
    *lead, n = scale.shape
    assert supports(n), f"packed scales need N % {COLS} == 0, got {n}"
    bits = jax.lax.bitcast_convert_type(scale.astype(jnp.bfloat16), jnp.uint16)
    bits = bits.astype(jnp.uint32).reshape(*lead, n // COLS, 2, HALF)
    words = bits[..., 0, :] | (bits[..., 1, :] << 16)
    return jax.lax.bitcast_convert_type(words.reshape(*lead, n // 2), PACKED_DTYPE)


def decode_words(words: jax.Array) -> tuple[jax.Array, jax.Array]:
    """int32 words -> (low-half scales, high-half scales), each f32 of the
    words' shape. Pallas-safe: a shift, a mask and two same-width bitcasts."""
    lo = jax.lax.bitcast_convert_type(jnp.left_shift(words, 16), jnp.float32)
    hi = jax.lax.bitcast_convert_type(
        jnp.bitwise_and(words, jnp.int32(_HI_MASK)), jnp.float32
    )
    return lo, hi


def unpack(packed: jax.Array) -> jax.Array:
    """int32 ``[..., N/2]`` -> f32 ``[..., N]`` (exact inverse of pack on
    bf16-valued scales)."""
    *lead, m = packed.shape
    assert m % HALF == 0, m
    lo, hi = decode_words(packed.reshape(*lead, m // HALF, 1, HALF))
    return jnp.concatenate([lo, hi], axis=-2).reshape(*lead, 2 * m)


def maybe_unpack(scale):
    """f32 scale for consumers that do not read the packed form."""
    return unpack(scale) if is_packed(scale) else scale


def logical_n(scale) -> int:
    """Output columns the scale covers."""
    return scale.shape[-1] * (2 if is_packed(scale) else 1)
