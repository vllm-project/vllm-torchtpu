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
"""Pre-rotated queries (`msa_fp4.queries_prerotated`): the qk norm + rope
kernel's rotated q and index_q equal `msa_fp4.rotate_queries` of its plain
outputs bit for bit, and its other outputs do not change (interpret)."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa_fp4
from vllm_torchtpu.models.minimax_m3.kernels import qk_norm_rope as K


@pytest.mark.parametrize("q_head_major", [False, True])
@pytest.mark.parametrize("tokens,nkv", [(16, 1), (192, 1), (512, 1), (64, 2)])
def test_rotated_queries_bit_equal(tokens, nkv, q_head_major):
    nq, d = 8, 128
    rng = np.random.default_rng(tokens * 10 + nkv)
    width = (nq + 3 * nkv + 1) * d
    qkv = jnp.asarray(
        3 * rng.standard_normal((tokens, width), np.float32), jnp.bfloat16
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
    q, k, v, iq, ik = K.qk_norm_rope(qkv, cs, w, **kw)
    rq, rk, rv, riq, rik = K.qk_norm_rope(qkv, cs, w, rotate=True, **kw)
    by_head = lambda x: x.reshape(*x.shape[:-1], -1, d)  # noqa: E731
    np.testing.assert_array_equal(
        np.asarray(by_head(rq)), np.asarray(msa_fp4.rotate_queries(by_head(q)))
    )
    np.testing.assert_array_equal(
        np.asarray(by_head(riq)), np.asarray(msa_fp4.rotate_queries(by_head(iq)))
    )
    for a, b in ((rk, k), (rv, v), (rik, ik)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_prerotated_gate():
    limit = msa_fp4.PREROTATED_MAX_TOKENS
    assert msa_fp4.queries_prerotated(True, limit)
    assert not msa_fp4.queries_prerotated(True, limit + 1)
    assert not msa_fp4.queries_prerotated(False, 16)
    x = jnp.ones((4, 2, 128), jnp.bfloat16)
    assert msa_fp4.rotate_queries_unless(x, True) is x
