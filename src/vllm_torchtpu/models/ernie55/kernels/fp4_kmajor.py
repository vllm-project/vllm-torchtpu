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
"""Native FP4 K-major quantization at given per-block scales, so the routed
experts keep the checkpoint's own MXFP4 blocks (`adapter/quantization.py`)."""

# Copied from vllm_torchtpu/layers/core/fused_moe_gmm.py at 498a0df735
# (`quantize_to_native_fp4_kmajor`, `_quantize_blocks_to_fp4`); changes: the
# block scales are an input instead of each block's absmax / 6.

import jax
from jax import numpy as jnp


def quantize_to_native_fp4_kmajor_with_scale(
    w: jax.Array, scale: jax.Array, block: int, pack: bool = True
) -> tuple[jax.Array, jax.Array]:
    """``quantize_to_native_fp4_kmajor`` with fixed per-block scales
    ([..., K // block, 1, N] f32) instead of each block's absmax / 6.

    With a checkpoint's own power-of-two (e8m0) scales, its dequantized
    weights round-trip exactly.
    """
    size_k = w.shape[-2]
    num_blocks = size_k // block
    blocked = w.astype(jnp.float32).reshape(
        *w.shape[:-2], num_blocks, block, w.shape[-1]
    )
    fp4_max = float(jnp.finfo(jnp.float4_e2m1fn).max)
    scale_inv = jnp.where(scale == 0, 0.0, 1.0 / scale)
    quantized = jnp.clip(blocked * scale_inv, -fp4_max, fp4_max).astype(
        jnp.float4_e2m1fn
    )
    scale = scale.astype(jnp.float32)
    quantized = quantized.reshape(*w.shape[:-2], size_k, w.shape[-1])  # [..., K, N]
    # scale: [..., num_blocks, 1, N]
    if not pack:
        return quantized, scale

    # Real e2m1 bit-packing (2 values/byte along K), matching gmm_v2's own
    # should_unpack/bitcast(quant_dtype) unpacking convention.
    pairs = quantized.reshape(*w.shape[:-2], size_k // 2, 2, w.shape[-1])
    pairs = jnp.swapaxes(pairs, -1, -2)  # [..., K/2, N, 2] -- pair axis last
    packed = jax.lax.bitcast_convert_type(pairs, jnp.uint8)  # [..., K/2, N]

    return packed, scale
