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
"""`qk_norm_rope` against the XLA path and a float64 oracle."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels import qk_norm_rope as kernel

_EPS = 1e-6
_BF16_STEP = 2.0**-7
# Qwen3.5-35B-A3B's full-attention layer at TP4 and Qwen3-Next's partial rotary.
_SIZES = dict(num_heads=4, num_kv_heads=1, head_dim=256, rotary_dim=64, eps=_EPS)


@pytest.fixture(autouse=True)
def _on_cpu():
    """Interpret mode and the oracle bounds hold on the CPU backend."""
    with jax.default_device(jax.devices("cpu")[0]):
        yield


def _inputs(
    seed: int, t: int, num_heads=4, num_kv_heads=1, head_dim=256, rotary_dim=64
):
    rng = np.random.default_rng(seed)
    width = 2 * num_heads * head_dim + 2 * num_kv_heads * head_dim
    qkv = rng.normal(size=(t, width)) * rng.lognormal(size=(t, 1))
    qkv[1] = 0  # a padding row
    q_w = jnp.asarray(rng.normal(size=(head_dim,)) * 0.3 + 1, jnp.float32)
    k_w = jnp.asarray(rng.normal(size=(head_dim,)) * 0.3 + 1, jnp.float32)
    ang = rng.uniform(0, 1e4, size=(t, rotary_dim // 2))
    cos_sin = np.concatenate([np.cos(ang), np.sin(ang)], axis=1)
    return (
        jnp.asarray(qkv, jnp.bfloat16),
        q_w,
        k_w,
        jnp.asarray(cos_sin, jnp.bfloat16),
    )


def _oracle(
    qkv, q_w, k_w, cos_sin, *, num_heads, num_kv_heads, head_dim, rotary_dim, eps
):
    """float64 norms and rotation with the bf16 roundings of the unfused path:
    the normed head is stored in bf16 before it is rotated."""
    t, d, half = qkv.shape[0], head_dim, rotary_dim // 2
    x = np.asarray(qkv.astype(jnp.float32), np.float64)
    cs = np.asarray(cos_sin.astype(jnp.float32), np.float64)
    c, s = cs[:, None, :half], cs[:, None, half:]

    def norm_rope(h, w):
        y = h / np.sqrt((h * h).mean(-1, keepdims=True) + eps) * np.asarray(w)
        y = np.asarray(jnp.asarray(y, jnp.bfloat16).astype(jnp.float32), np.float64)
        x1, x2 = y[..., :half], y[..., half:rotary_dim]
        return np.concatenate(
            (x1 * c - x2 * s, x2 * c + x1 * s, y[..., rotary_dim:]), axis=-1
        )

    q_gate = x[:, : 2 * num_heads * d].reshape(t, num_heads, 2 * d)
    kv = 2 * num_heads * d
    k = x[:, kv : kv + num_kv_heads * d].reshape(t, num_kv_heads, d)
    return (
        norm_rope(q_gate[..., :d], q_w).reshape(t, -1),
        norm_rope(k, k_w).reshape(t, -1),
        q_gate[..., d:].reshape(t, -1),
    )


def _check(out, inputs, sizes):
    """Gate bitwise; q and k equal the XLA path within one bf16 step and the
    oracle within two (normed-head rounding plus the output rounding)."""
    ref = kernel.reference(*inputs, **sizes)
    oracle = _oracle(*inputs, **sizes)
    np.testing.assert_array_equal(np.asarray(out[2]), np.asarray(ref[2]))
    for got, want, exact in zip(out[:2], ref[:2], oracle[:2]):
        got64 = np.asarray(got.astype(jnp.float32), np.float64)
        assert np.isfinite(got64).all()
        want64 = np.asarray(want.astype(jnp.float32), np.float64)
        step = _BF16_STEP * 2.0 ** np.floor(np.log2(np.maximum(np.abs(exact), 1e-30)))
        assert (np.abs(got64 - want64) <= step).all()
        assert (np.abs(got64 - exact) <= 2 * step + 1e-6).all()


@pytest.mark.parametrize("t", [16, 32, 64, 128])
def test_pallas_path(t):
    inputs = _inputs(t, t)
    out = kernel.qk_norm_rope(*inputs, max_rows=128, interpret=True, **_SIZES)
    _check(out, inputs, _SIZES)


def test_pallas_path_more_kv_heads_and_full_lane_rotary():
    sizes = dict(num_heads=8, num_kv_heads=2, head_dim=128, rotary_dim=128, eps=_EPS)
    inputs = _inputs(7, 32, 8, 2, 128, 128)
    out = kernel.qk_norm_rope(*inputs, max_rows=64, interpret=True, **sizes)
    _check(out, inputs, sizes)


@pytest.mark.parametrize("t,max_rows", [(8, 64), (24, 64), (128, 64), (512, 1024)])
def test_other_steps_take_the_xla_path(t, max_rows):
    inputs = _inputs(t, t)
    assert not kernel.supports(t, 2560, 256, 64, max_rows)
    out = kernel.qk_norm_rope(*inputs, max_rows=max_rows, **_SIZES)
    for got, want in zip(out, kernel.reference(*inputs, **_SIZES)):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def test_check_rejects_a_rotation_with_the_wrong_sign():
    """Fault arm: rotating by -sin must fail `_check`."""
    inputs = _inputs(0, 64)
    qkv, q_w, k_w, cos_sin = inputs
    flipped = jnp.concatenate((cos_sin[:, :32], -cos_sin[:, 32:]), axis=1)
    bad = kernel.reference(qkv, q_w, k_w, flipped, **_SIZES)
    with pytest.raises(AssertionError):
        _check(bad, inputs, _SIZES)


def test_check_rejects_rotating_the_unrounded_norm():
    """Fault arm: rotating the f32 normed head (no bf16 store between the norm
    and the rotation) must fail `_check` somewhere."""
    inputs = _inputs(3, 64)
    qkv, q_w, k_w, cos_sin = inputs
    xf = qkv.astype(jnp.float32)
    q = xf[:, :2048].reshape(64, 4, 512)[..., :256]
    y = q * jax.lax.rsqrt(jnp.mean(q * q, -1, keepdims=True) + _EPS) * q_w
    c, s = (
        cos_sin[:, None, :32].astype(jnp.float32),
        cos_sin[:, None, 32:].astype(jnp.float32),
    )
    rot = (
        jnp.concatenate(
            (
                y[..., :32] * c - y[..., 32:64] * s,
                y[..., 32:64] * c + y[..., :32] * s,
                y[..., 64:],
            ),
            -1,
        )
        .astype(jnp.bfloat16)
        .reshape(64, -1)
    )
    ref = kernel.reference(*inputs, **_SIZES)
    with pytest.raises(AssertionError):
        _check((rot, ref[1], ref[2]), inputs, _SIZES)
