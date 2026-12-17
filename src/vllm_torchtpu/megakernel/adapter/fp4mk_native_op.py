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
"""JAX side of `expert_views.fp4mk_native`: load-time native FP4 buffer op.

This module deliberately omits `from __future__ import annotations`:
`torch_tpu`'s `pallas.jax_op` inspects the JAX function's signature and
requires concrete `jax.Array` / POD annotation objects rather than stringified
or `Any` annotations.
"""

import jax
import jax.numpy as jnp


def fp4mk_native_jax(w_u8: jax.Array) -> jax.Array:
    """Convert uint8 e2m1 codes `[..., N // 2]` (2 per byte, low nibble first)
    to native `float4_e2m1fn` `[..., N]` without transposing.

    `torch_tpu` returns `float4_e2m1fn` `[..., N]` as `torch.float4_e2m1fn_x2`
    `[..., N // 2]` backed by its own buffer.
    """
    fp4 = jax.lax.bitcast_convert_type(w_u8, jnp.float4_e2m1fn)  # [..., N // 2, 2]
    return fp4.reshape(*w_u8.shape[:-1], -1)  # [..., N]
