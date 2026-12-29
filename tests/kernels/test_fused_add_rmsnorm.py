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
"""`fused_add_rmsnorm` against the XLA path and a float64 oracle."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels import fused_add_rmsnorm as kernel
from vllm_torchtpu.kernels.quantized_matmul.util import quantize_tensor

_EPS = 1e-6
# bf16 keeps 8 significant bits: one step is 2**-7 of the leading power of two.
_BF16_STEP = 2.0**-7


@pytest.fixture(autouse=True)
def _on_cpu():
    """Interpret mode and the float64-oracle bounds hold on the CPU backend; in a
    TPU process the interpreted kernel and XLA's reductions run on the TPU and
    round differently."""
    with jax.default_device(jax.devices("cpu")[0]):
        yield


def _inputs(seed: int, t: int, h: int):
    rng = np.random.default_rng(seed)
    x = jnp.asarray(rng.normal(size=(t, h)) * 3, jnp.bfloat16)
    r = jnp.asarray(rng.normal(size=(t, h)) * rng.lognormal(size=(t, 1)), jnp.bfloat16)
    w = jnp.asarray(rng.normal(size=(h,)) * 0.3 + 1, jnp.float32)
    # A padding row: both inputs zero.
    return x.at[1].set(0), r.at[1].set(0), w


def _oracle(x, r, w):
    """float64 RMSNorm of the bf16-rounded sum (the IR provider's rounding)."""
    s = np.asarray((x.astype(jnp.float32) + r.astype(jnp.float32)).astype(jnp.bfloat16))
    s = s.astype(np.float64)
    return (
        s / np.sqrt((s * s).mean(-1, keepdims=True) + _EPS) * np.asarray(w, np.float64)
    )


def _check(y, s, x, r, w):
    """`s` equals the XLA path bitwise and `y` is within one bf16 step of the
    oracle everywhere. (On TPU, XLA's own `y` misses that bound: its sum of
    squares is less accurate than the kernel's.)"""
    _, s_ref = kernel.reference(x, r, w, _EPS)
    np.testing.assert_array_equal(np.asarray(s), np.asarray(s_ref))
    y64 = np.asarray(y, np.float64)
    assert np.isfinite(y64).all()
    oracle = _oracle(x, r, w)
    step = _BF16_STEP * 2.0 ** np.floor(np.log2(np.maximum(np.abs(oracle), 1e-30)))
    assert (np.abs(y64 - oracle) <= step).all()


@pytest.mark.parametrize("t", [16, 32, 64, 128])
@pytest.mark.parametrize("h", [2048, 1024, 384])
def test_pallas_path(t, h):
    x, r, w = _inputs(t + h, t, h)
    y, s = kernel.fused_add_rms_norm(x, r, w, _EPS, max_rows=128, interpret=True)
    _check(y, s, x, r, w)


@pytest.mark.parametrize("t,max_rows", [(8, 64), (24, 64), (128, 64)])
def test_other_steps_take_the_xla_path(t, max_rows):
    x, r, w = _inputs(t, t, 2048)
    assert not kernel.supports(t, 2048, max_rows)
    y, s = kernel.fused_add_rms_norm(x, r, w, _EPS, max_rows=max_rows)
    y_ref, s_ref = kernel.reference(x, r, w, _EPS)
    np.testing.assert_array_equal(np.asarray(y), np.asarray(y_ref))
    np.testing.assert_array_equal(np.asarray(s), np.asarray(s_ref))


def test_check_rejects_normalizing_the_unrounded_sum():
    """Fault arm: the upstream native rounding (normalize the f32 sum, store
    its bf16 copy) must fail `_check`."""
    x, r, w = _inputs(0, 64, 2048)
    sf = x.astype(jnp.float32) + r.astype(jnp.float32)
    var = jnp.mean(jnp.square(sf), axis=-1, keepdims=True)
    y_bad = (sf * (1.0 / jnp.sqrt(var + _EPS)) * w).astype(jnp.bfloat16)
    with pytest.raises(AssertionError):
        _check(y_bad, sf.astype(jnp.bfloat16), x, r, w)


def _bits(a):
    return np.asarray(a.view(jnp.uint8 if a.dtype.itemsize == 1 else jnp.uint32))


@pytest.mark.parametrize("t,max_rows", [(16, 64), (64, 64), (128, 64), (24, 64)])
def test_fp8_variant_quantizes_its_normed_rows(t, max_rows):
    """The quantized rows and scales are `quantize_tensor` of the returned
    normed rows bit for bit, on the Pallas and the XLA path alike."""
    x, r, w = _inputs(t, t, 2048)
    y, s, q, scale = kernel.fused_add_rms_norm_fp8(
        x, r, w, _EPS, jnp.float8_e4m3fn, max_rows=max_rows, interpret=True
    )
    y2, s2 = kernel.fused_add_rms_norm(x, r, w, _EPS, max_rows=max_rows, interpret=True)
    np.testing.assert_array_equal(np.asarray(y), np.asarray(y2))
    np.testing.assert_array_equal(np.asarray(s), np.asarray(s2))
    q_ref, scale_ref = quantize_tensor(y, jnp.float8_e4m3fn)
    assert scale.shape == (t, 1)
    np.testing.assert_array_equal(_bits(q), _bits(q_ref))
    np.testing.assert_array_equal(_bits(scale), _bits(scale_ref))
    assert float(scale[1, 0]) == 1.0


@pytest.mark.parametrize("t,max_rows", [(16, 64), (64, 64), (24, 64)])
def test_fp8_variant_without_normed_rows(t, max_rows):
    """`write_y=False` returns the residual, rows and scales of the full
    variant bit for bit, on the Pallas and the XLA path alike."""
    x, r, w = _inputs(t, t, 2048)
    full = kernel.fused_add_rms_norm_fp8(
        x, r, w, _EPS, jnp.float8_e4m3fn, max_rows=max_rows, interpret=True
    )
    part = kernel.fused_add_rms_norm_fp8(
        x,
        r,
        w,
        _EPS,
        jnp.float8_e4m3fn,
        max_rows=max_rows,
        write_y=False,
        interpret=True,
    )
    assert len(part) == 3
    for got, want in zip(part, full[1:]):
        np.testing.assert_array_equal(_bits(got), _bits(want))
