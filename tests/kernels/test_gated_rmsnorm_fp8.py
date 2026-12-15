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
"""Tests for `kernels.gated_rmsnorm_fp8` against a float64 oracle."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels import gated_rmsnorm_fp8 as kernel

_EPS = 1e-6
_H, _D = 8, 128
# One FP8 E4M3 step at the top of a row's range, relative to the row's max.
_FP8_STEP = 2.0**-3


def _inputs(seed: int, t: int, h: int = _H):
    rng = np.random.default_rng(seed)
    o = jnp.asarray(rng.normal(size=(t, h, _D)) * 3, jnp.bfloat16)
    z = jnp.asarray(rng.normal(size=(t, h * _D)) * 2, jnp.bfloat16)
    w = jnp.asarray(rng.normal(size=(_D,)) * 0.5 + 1, jnp.float32)
    # A zero row (padding) must quantize with scale 1, not divide by zero.
    return o.at[1].set(0), z, w


def _oracle(o, z, w):
    """Gated RMSNorm in float64 on the bf16 inputs; per-row max-abs."""
    t, h, _ = o.shape
    x = np.asarray(o, np.float64)
    g = np.asarray(z, np.float64).reshape(t, h, _D)
    y = x / np.sqrt((x * x).mean(-1, keepdims=True) + _EPS) * np.asarray(w)
    y = (y * g / (1.0 + np.exp(-g))).reshape(t, h * _D)
    return y, np.abs(y).max(axis=1, keepdims=True)


def _check(q, scale, o, z, w):
    y, amax = _oracle(o, z, w)
    deq = np.asarray(q, np.float64) * np.asarray(scale, np.float64)
    assert np.isfinite(deq).all()
    err = np.abs(deq - y) / np.maximum(amax, 1e-30)
    assert err.max() <= _FP8_STEP, err.max()
    assert np.asarray(scale)[1, 0] == 1.0


def test_xla_path_matches_oracle_cpu():
    """Steps the Pallas call does not take (rows not a multiple of 8)."""
    o, z, w = _inputs(0, 12)
    q, scale = kernel.gated_rmsnorm_fp8(o, z, w, _EPS)
    assert q.dtype == jnp.float8_e4m3fn and scale.shape == (12, 1)
    _check(q, scale, o, z, w)


@pytest.mark.parametrize("t,h", [(8, 8), (64, 8), (128, 16)])
def test_kernel_matches_xla_path_interpret_cpu(t, h):
    """In interpret mode the kernel's rows and scales are the XLA path's."""
    o, z, w = _inputs(t, t, h)
    q, scale = kernel.gated_rmsnorm_fp8(o, z, w, _EPS, interpret=True)
    q_ref, scale_ref = kernel.reference(o, z, w, _EPS)
    np.testing.assert_array_equal(np.asarray(scale), np.asarray(scale_ref))
    np.testing.assert_array_equal(
        np.asarray(q, np.float32), np.asarray(q_ref, np.float32)
    )
    _check(q, scale, o, z, w)


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "t,h", [(8, 8), (16, 8), (64, 8), (128, 8), (256, 8), (128, 16)]
)
def test_kernel_matches_xla_path_and_oracle(t, h):
    if jax.default_backend() != "tpu":
        pytest.skip("requires a TPU")
    o, z, w = _inputs(t, t, h)
    q, scale = jax.jit(kernel.gated_rmsnorm_fp8, static_argnums=3)(o, z, w, _EPS)
    _check(q, scale, o, z, w)
    q_ref, scale_ref = jax.jit(kernel.reference, static_argnums=3)(o, z, w, _EPS)
    # Scales are computed as the XLA path computes them; a row's amax can move
    # by at most one bf16 step where its head sums reduce in another order.
    np.testing.assert_allclose(np.asarray(scale), np.asarray(scale_ref), rtol=2**-7)
    # Rows may differ by a rounding step where the per-head sums reduce in
    # another order; most elements are bit-identical.
    same = np.asarray(q, np.float32) == np.asarray(q_ref, np.float32)
    assert same.mean() > 0.99
    # Must-fail control: heads paired with the wrong gate columns.
    z_wrong = jnp.roll(z, _D, axis=1)
    q_bad, scale_bad = jax.jit(kernel.gated_rmsnorm_fp8, static_argnums=3)(
        o, z_wrong, w, _EPS
    )
    with pytest.raises(AssertionError):
        _check(q_bad, scale_bad, o, z, w)
