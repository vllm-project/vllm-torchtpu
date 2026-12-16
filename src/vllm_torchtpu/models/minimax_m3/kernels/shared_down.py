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
"""The shared expert's down projection of one rank's own rows over every
rank's intermediate block, added to the residual stream
(models/minimax_m3/sp_local_shared.py)."""

import jax
import jax.numpy as jnp


def down_residual(
    act: jax.Array, w: jax.Array, w_scale: jax.Array, residual: jax.Array
) -> jax.Array:
    """``residual + act @ w * w_scale`` in f32, rounded once to the residual's
    dtype: bf16 ``act [R, B * I]`` (`shared_gate_up.gate_up_act` over ``B``
    blocks), e4m3 ``w [B, I, N]`` on the per-channel power-of-two scale
    ``w_scale [N]`` common to its blocks (the scaled weight is exact in
    bf16), one contraction over the full intermediate width."""
    wb = w.reshape(-1, w.shape[-1]).astype(jnp.bfloat16)
    acc = jnp.dot(act, wb, preferred_element_type=jnp.float32)
    out = residual.astype(jnp.float32) + acc * w_scale.astype(jnp.float32)[None]
    return out.astype(residual.dtype)
