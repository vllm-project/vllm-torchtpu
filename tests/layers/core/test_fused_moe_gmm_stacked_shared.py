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
"""TPU_MINIMAX_M3_MK_BACKBONE_XLA_STACKS=shared: the shared-expert epilogue on the stacked down weight + f32 scale
(read at the layer row) gives the per-layer bits (CPU)."""

import jax
import jax.numpy as jnp
import numpy as np

from vllm_torchtpu.layers.core import fused_moe_gmm as F


def test_stacked_shared_epilogue_is_bitwise():
    rng = np.random.default_rng(0)
    L, T, Ks, H = 4, 8, 32, 128
    w = jnp.asarray(rng.standard_normal((L, Ks, H)) * 0.1, jnp.float32).astype(jnp.float8_e4m3fn)
    s = jnp.asarray(2.0 ** rng.integers(-4, 2, (L, H)), jnp.float32)
    act = jnp.asarray(rng.standard_normal((T, Ks)), jnp.bfloat16)
    routed = jnp.asarray(rng.standard_normal((T, H)), jnp.float32)
    for r in range(L):
        want = F._with_shared(routed, (act, w[r], s[r].astype(jnp.bfloat16).reshape(1, -1), 1.0))
        got = jax.jit(lambda x, a, ww, ss, li: F._with_shared(x, (a, ww, ss, 1.0, li)))(
            routed, act, w, s, jnp.full((1,), r, jnp.int32))
        assert jnp.array_equal(want, got), r
