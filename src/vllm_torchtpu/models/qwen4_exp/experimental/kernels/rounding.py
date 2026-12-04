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

# Provenance: copied from src/vllm_torchtpu/kernels/qwen4_exp/rounding.py
#   at 94aaaf9a11faa401374b80038ee39509f1c8bf2b.
#   Owned by models/qwen4_exp from this copy on.
"""Observable BF16 rounding boundaries used by QSA arithmetic."""

import jax
import jax.numpy as jnp

from vllm_torchtpu.models.qwen4_exp.experimental import envs


def bf16(x: jax.Array) -> jax.Array:
    x = x.astype(jnp.float32)
    if envs.VLLM_TPU_QSA_BF16_REDUCE_PRECISION:
        # reduce_precision is the same RNE, stays a rounding boundary XLA keeps,
        # and is a plain elementwise op that fuses into its neighbours.
        x = jax.lax.reduce_precision(x, exponent_bits=8, mantissa_bits=7)
        return x.astype(jnp.bfloat16)
    # Integer RNE makes otherwise removable BF16 boundaries observable to XLA.
    bits = jax.lax.bitcast_convert_type(x, jnp.uint32)
    bits = (bits + jnp.uint32(0x7FFF) + ((bits >> 16) & 1)) & jnp.uint32(0xFFFF0000)
    return jax.lax.bitcast_convert_type(bits, jnp.float32).astype(jnp.bfloat16)
