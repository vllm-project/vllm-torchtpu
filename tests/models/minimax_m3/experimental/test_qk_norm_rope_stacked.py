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
"""The qk norm + rope kernel's heads stacked per MXU pass (`_STACK_ROWS`)
give the bits of one pass per head (interpret)."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.experimental.kernels import qk_norm_rope as K


@pytest.mark.parametrize(
    "tokens,nkv,rotate,q_dtype",
    [
        (16, 4, True, jnp.float8_e4m3fn),
        (64, 4, True, None),
        (48, 1, False, None),
        (24, 4, True, None),
        (512, 4, True, jnp.float8_e4m3fn),
    ],
)
def test_stacked_heads_bit_equal(monkeypatch, tokens, nkv, rotate, q_dtype):
    nq, d = 8, 128
    rng = np.random.default_rng(tokens + nkv)
    qkv = jnp.asarray(
        3 * rng.standard_normal((tokens, (nq + 3 * nkv + 1) * d), np.float32),
        jnp.bfloat16,
    )
    cs = jnp.asarray(rng.uniform(-1, 1, (tokens, 64)).astype(np.float32), jnp.bfloat16)
    w = jnp.asarray(rng.uniform(0.5, 1.5, (nq + 2 * nkv + 1, d)).astype(np.float32))
    kw = dict(
        num_heads=nq,
        num_kv_heads=nkv,
        head_dim=d,
        eps=1e-6,
        q_head_major=True,
        rotate=rotate,
        q_dtype=q_dtype,
        interpret=True,
    )
    stacked = K.qk_norm_rope(qkv, cs, w, **kw)
    monkeypatch.setattr(K, "_STACK_ROWS", 1)  # one head per pass
    K.qk_norm_rope.clear_cache()
    try:
        per_head = K.qk_norm_rope(qkv, cs, w, **kw)
    finally:
        K.qk_norm_rope.clear_cache()  # later tests trace the stacked kernel
    for a, b in zip(stacked, per_head):
        np.testing.assert_array_equal(
            np.asarray(a.astype(jnp.float32)), np.asarray(b.astype(jnp.float32))
        )
