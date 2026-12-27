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
"""e4m3 queries out of the qk norm + rope kernel (``q_dtype``): q equals the
bf16 q cast to e4m3 bit for bit, and the other outputs do not change
(interpret)."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
from vllm_torchtpu.models.minimax_m3.experimental.kernels import qk_norm_rope as K

E4M3 = jnp.float8_e4m3fn


@pytest.fixture(autouse=True)
def _d_tree(monkeypatch):
    """Tests written on the decode tree: its code paths (`d_tree`)."""
    from tests.models.minimax_m3.experimental.d_tree import pin_d_tree

    pin_d_tree(monkeypatch)


def _inputs(tokens, nq, nkv, d=128):
    rng = np.random.default_rng(tokens * 10 + nkv)
    width = (nq + 3 * nkv + 1) * d
    qkv = 3 * rng.standard_normal((tokens, width), np.float32)
    qkv = jnp.asarray(qkv, jnp.bfloat16)
    cs = jnp.asarray(rng.uniform(-1, 1, (tokens, 64)).astype(np.float32), jnp.bfloat16)
    w = jnp.asarray(rng.uniform(0.5, 1.5, (nq + 2 * nkv + 1, d)).astype(np.float32))
    return qkv, cs, w


def _bits(x):
    return np.asarray(x).view(np.uint8)


@pytest.mark.parametrize("q_head_major", [False, True])
@pytest.mark.parametrize("tokens", [16, 48, 192, 512])
def test_e4m3_queries_bit_equal(tokens, q_head_major):
    nq, nkv, d = 8, 1, 128
    qkv, cs, w = _inputs(tokens, nq, nkv, d)
    kw = dict(
        num_heads=nq,
        num_kv_heads=nkv,
        head_dim=d,
        eps=1e-6,
        q_head_major=q_head_major,
        rotate=True,
        interpret=True,
    )
    q, *rest = K.qk_norm_rope(qkv, cs, w, **kw)
    q8, *rest8 = K.qk_norm_rope(qkv, cs, w, q_dtype=E4M3, **kw)
    assert q8.dtype == E4M3 and q8.shape == q.shape
    np.testing.assert_array_equal(_bits(q8), _bits(q.astype(E4M3)))
    for a, b in zip(rest8, rest):
        assert a.dtype == b.dtype
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    q_only = K.qk_norm_rope_q(qkv[:, : nq * d], cs, w, q_dtype=E4M3, **kw)
    np.testing.assert_array_equal(_bits(q_only), _bits(q8))


def test_queries_arrive_e4m3_gate(monkeypatch):
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp_heads as H

    model_plan.pin_value("msa_decode_qk8_min_tokens", "16", monkeypatch)
    model_plan.pin_value("dcp_q_gather_fp8", "1-48,128-512", monkeypatch)
    model_plan.pin_value("dcp4_fused_decode_max_tokens", "0", monkeypatch)
    for tokens, e4m3 in ((16, True), (48, True), (64, False), (96, False), (128, True)):
        assert H.queries_arrive_e4m3(tokens, 8) == e4m3, tokens
    assert H.queries_arrive_e4m3(512, 8)
    # The fused DCP-4 call writes its output in the queries' dtype: bf16 q.
    fused = []
    monkeypatch.setattr(
        H.msa_dcp_fused4, "eligible", lambda t, m, dcp: fused.append(dcp) or dcp == 4
    )
    assert not H.queries_arrive_e4m3(128, 4)
    assert H.queries_arrive_e4m3(128, 8)
    assert fused == [4, 8]
    model_plan.pin_value("msa_decode_qk8_min_tokens", "0", monkeypatch)
    assert not H.queries_arrive_e4m3(128, 8)  # no fp8 QK dot: no e4m3 gather
