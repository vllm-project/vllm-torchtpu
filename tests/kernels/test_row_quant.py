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
"""`row_quant.quantize_rows` against `util.quantize_tensor`, bit for bit."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.quantized_matmul import row_quant
from vllm_torchtpu.kernels.quantized_matmul.util import quantize_tensor

_FP8 = jnp.float8_e4m3fn


def _rows(seed: int, t: int, k: int) -> jnp.ndarray:
    """Rows whose magnitudes span decades, with a zero (padding) row."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(t, k)) * rng.lognormal(sigma=2.0, size=(t, 1))
    return jnp.asarray(x, jnp.bfloat16).at[1].set(0)


def _bits(a: jnp.ndarray) -> np.ndarray:
    return np.asarray(a.view(jnp.uint8 if a.dtype.itemsize == 1 else jnp.uint32))


@pytest.mark.parametrize("t", [16, 32, 64, 128])
@pytest.mark.parametrize("k", [2048, 1024, 384])
def test_matches_quantize_tensor_bitwise(t, k):
    x = _rows(t + k, t, k)
    q, scale = row_quant.quantize_rows(x, _FP8, interpret=True)
    q_ref, scale_ref = quantize_tensor(x, _FP8)
    assert q.shape == (t, k) and scale.shape == (t, 1)
    np.testing.assert_array_equal(_bits(scale), _bits(scale_ref))
    np.testing.assert_array_equal(_bits(q), _bits(q_ref))
    assert float(scale[1, 0]) == 1.0


def test_bitwise_check_catches_a_divided_scale():
    """Fault arm: scales from a true division by the FP8 max (instead of the
    multiply by its reciprocal XLA compiles) must not compare equal, or the
    bitwise test above cannot tell the two apart."""
    x = _rows(0, 16, 2048)
    _, scale_ref = quantize_tensor(x, _FP8)
    amax = np.abs(np.asarray(x, np.float64)).max(axis=1, keepdims=True)
    divided = np.where(amax == 0, 1.0, amax / 448.0).astype(np.float32)
    assert (divided.view(np.uint32) != _bits(scale_ref)).any()


@pytest.mark.parametrize("t,k", [(8, 2048), (24, 2048), (48, 2048), (16, 200)])
def test_unsupported_shapes_are_refused(t, k):
    assert not row_quant.supports(t, k)
    with pytest.raises(ValueError):
        row_quant.quantize_rows(jnp.zeros((t, k), jnp.bfloat16), _FP8, interpret=True)
