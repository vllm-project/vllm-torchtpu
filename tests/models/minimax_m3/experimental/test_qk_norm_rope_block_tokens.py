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
"""The fused qk norm + rope kernel gives the same bits at any token block
(interpret)."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.experimental.kernels import qk_norm_rope as K


@pytest.mark.parametrize("tokens,block", [(1024, 512), (1024, 1024), (1040, 512)])
def test_blocks_bit_equal(tokens, block):
    rng = np.random.default_rng(tokens + block)
    qkv = jnp.asarray(rng.standard_normal((tokens, 12 * 128), np.float32), jnp.bfloat16)
    cs = jnp.asarray(rng.uniform(-1, 1, (tokens, 64)).astype(np.float32), jnp.bfloat16)
    w = jnp.asarray(rng.uniform(0.5, 1.5, (11, 128)).astype(np.float32))
    kw = dict(
        num_heads=8,
        num_kv_heads=1,
        head_dim=128,
        eps=1e-6,
        q_head_major=True,
        interpret=True,
    )
    ref = K.qk_norm_rope(qkv, cs, w, block_tokens=256, **kw)
    got = K.qk_norm_rope(qkv, cs, w, block_tokens=block, **kw)
    for a, b in zip(got, ref):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def _reference(qkv, cos_sin, weight, *, nq, nkv, d, eps):
    """Per-head Gemma RMSNorm (f32, rounded to bf16) then partial NeoX rope
    (f32, rounded once), in NumPy: ``(q [T, nq, D], k, v, index_q [T, nkv, D],
    index_k [T, D])``."""
    x = np.asarray(qkv.astype(jnp.float32)).reshape(qkv.shape[0], -1, d)
    cs = np.asarray(cos_sin.astype(jnp.float32))
    w = np.asarray(weight, np.float32)
    rot = cs.shape[1]
    half = rot // 2
    cos, sin = cs[:, None, :half], cs[:, None, half:]

    def norm_rope(heads, w_rows):
        h = x[:, heads]
        var = np.mean(h * h, axis=-1, keepdims=True)
        n = h / np.sqrt(var + eps) * w[w_rows][None]
        n = np.asarray(jnp.asarray(n).astype(jnp.bfloat16).astype(jnp.float32))
        x1, x2 = n[..., :half], n[..., half:rot]
        out = n.copy()
        out[..., :half] = x1 * cos - x2 * sin
        out[..., half:rot] = x2 * cos + x1 * sin
        return out

    q = norm_rope(slice(0, nq), slice(0, nq))
    k = norm_rope(slice(nq, nq + nkv), slice(nq, nq + nkv))
    v = x[:, nq + nkv : nq + 2 * nkv]
    iq = norm_rope(slice(nq + 2 * nkv, nq + 3 * nkv), slice(nq + nkv, nq + 2 * nkv))
    ik = norm_rope(slice(nq + 3 * nkv, nq + 3 * nkv + 1), slice(nq + 2 * nkv, None))
    return q, k, v, iq, ik[:, 0]


@pytest.mark.parametrize("q_head_major", [True, False])
@pytest.mark.parametrize("tokens", [40, 300])
def test_matches_reference(q_head_major, tokens):
    """Against an independent norm + rope: catches a flipped sin sign, a
    swapped partner lane or a wrong weight row (rotary_dim < head_dim, two KV
    heads, both q layouts)."""
    nq, nkv, d, rot, eps = 4, 2, 128, 64, 1e-6
    rng = np.random.default_rng(tokens)
    qkv = jnp.asarray(
        rng.standard_normal((tokens, (nq + 3 * nkv + 1) * d), np.float32),
        jnp.bfloat16,
    )
    pos = rng.integers(0, 1 << 16, tokens)[:, None]
    inv_freq = 1.0 / (10000.0 ** (np.arange(rot // 2) * 2.0 / rot))
    ang = pos * inv_freq[None]
    cos_sin = jnp.asarray(
        np.concatenate([np.cos(ang), np.sin(ang)], 1).astype(np.float32), jnp.bfloat16
    )
    # Distinct rows, so a wrong weight row shows.
    weight = jnp.asarray(rng.uniform(0.25, 2.0, (nq + 2 * nkv + 1, d)), jnp.float32)
    q, k, v, iq, ik = K.qk_norm_rope(
        qkv,
        cos_sin,
        weight,
        num_heads=nq,
        num_kv_heads=nkv,
        head_dim=d,
        eps=eps,
        q_head_major=q_head_major,
        interpret=True,
    )
    rq, rk, rv, riq, rik = _reference(
        qkv, cos_sin, weight, nq=nq, nkv=nkv, d=d, eps=eps
    )
    f32 = lambda a: np.asarray(a.astype(jnp.float32))  # noqa: E731
    q = f32(q)
    q = q.transpose(1, 0, 2) if q_head_major else q.reshape(tokens, nq, d)
    tol = dict(rtol=1.6e-2, atol=1.6e-2)
    np.testing.assert_allclose(q, rq, **tol)
    np.testing.assert_allclose(f32(k).reshape(tokens, nkv, d), rk, **tol)
    np.testing.assert_array_equal(f32(v).reshape(tokens, nkv, d), rv)
    np.testing.assert_allclose(f32(iq).reshape(tokens, nkv, d), riq, **tol)
    np.testing.assert_allclose(f32(ik), rik, **tol)
