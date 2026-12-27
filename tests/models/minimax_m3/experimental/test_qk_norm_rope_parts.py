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
"""The kv-first split of the fused qk norm + rope kernel
(sp_kv_first_min_tokens, r5 1c0f03f749): its KV-columns and query-columns
calls give the full call's bits (interpret)."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.experimental.kernels import qk_norm_rope as K


@pytest.mark.parametrize("q_head_major", [True, False])
def test_parts_bit_equal(q_head_major):
    nq, nkv, d, tokens = 8, 1, 128, 1024
    rng = np.random.default_rng(int(q_head_major))
    qkv = jnp.asarray(
        rng.standard_normal((tokens, (nq + 3 * nkv + 1) * d), np.float32), jnp.bfloat16
    )
    cs = jnp.asarray(rng.uniform(-1, 1, (tokens, 64)).astype(np.float32), jnp.bfloat16)
    w = jnp.asarray(rng.uniform(0.5, 1.5, (nq + 2 * nkv + 1, d)).astype(np.float32))
    kw = dict(
        num_heads=nq,
        num_kv_heads=nkv,
        head_dim=d,
        eps=1e-6,
        q_head_major=q_head_major,
        interpret=True,
    )
    q_ref, *kv_ref = K.qk_norm_rope(qkv, cs, w, **kw)
    kv = K.qk_norm_rope_kv(qkv[:, nq * d :], cs, w, **kw)
    q = K.qk_norm_rope_q(qkv[:, : nq * d], cs, w, **kw)
    np.testing.assert_array_equal(np.asarray(q), np.asarray(q_ref))
    assert len(kv) == len(kv_ref) == 4
    for a, b in zip(kv, kv_ref):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
