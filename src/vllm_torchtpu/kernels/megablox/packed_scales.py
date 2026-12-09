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
"""MoE block scales stored as packed bf16 pairs (TPU_MOE_BF16_SCALES).

A scale table [..., N] of bf16-exact values is held as int32 [..., N / 2]:
word j carries bf16(scale[..., j]) in its low half and bf16(scale[..., j + N/2])
in its high half. It is half the bytes of f32 and keeps f32's HBM layout
(32-bit words, T(1,128) over the trailing [1, N/2]), so a kernel DMAs any
range of quant blocks as before; a bf16 [..., 1, N] table would be laid out
with the block axis tiled 16 rows deep instead. Widening a half to f32 is a
shift or a mask and a bitcast, exact.

Readers: gmm_decode_stream (plain and fold) and moe_dense_expert_fp4's
all-rows kernel; other GMM-path readers widen per call (unpack_if_packed).
A new MoE path that reads the layer's scale tables must do one of the two or
be excluded where they are packed (VllmNvfp4MoEMethod._bf16_scales_apply).
"""

import jax
import jax.numpy as jnp
from jax import lax

DTYPE = jnp.int32
_HIGH = -65536  # 0xFFFF0000


def is_packed(scale) -> bool:
    return scale is not None and scale.dtype == DTYPE


def pack(scale: jax.Array) -> jax.Array:
    """[..., N] scales (rounded to bf16) -> packed int32 [..., N / 2]."""
    half = scale.shape[-1] // 2
    assert scale.shape[-1] == 2 * half, scale.shape
    bits = lax.bitcast_convert_type(scale.astype(jnp.bfloat16), jnp.uint16)
    bits = bits.astype(jnp.uint32)
    word = bits[..., :half] | (bits[..., half:] << 16)
    return lax.bitcast_convert_type(word, DTYPE)


def widen(word: jax.Array, high: bool) -> jax.Array:
    """The f32 values of one half of packed words (columns j or j + N/2)."""
    bits = word & _HIGH if high else word << 16
    return lax.bitcast_convert_type(bits, jnp.float32)


def unpack(packed: jax.Array) -> jax.Array:
    """Packed int32 [..., N / 2] -> f32 [..., N]."""
    return jnp.concatenate([widen(packed, False), widen(packed, True)], axis=-1)


def unpack_if_packed(scale):
    return unpack(scale) if is_packed(scale) else scale
