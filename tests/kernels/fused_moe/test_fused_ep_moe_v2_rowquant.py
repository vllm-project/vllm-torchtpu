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
"""The one-pass activation row quantization against rowquant_fp8.

A row's scale and its reciprocal depend only on the row's bf16 maximum, so
one row per positive bf16 value (plus inf, NaN and all-zero rows) covers every
scale the quantization can produce. On TPU the kernel must equal rowquant_fp8
compiled on its own bit for bit: that fusion multiplies in bf16 on the vector
unit and rounds the product to bf16 before the fp8 convert, as the served
program's does (fused with other ops, XLA may instead convert the f32 product
straight to fp8, which differs). On CPU
(interpret) it must equal the same arithmetic in XLA's CPU lowering: the scale
as a multiply by the f32 reciprocal of 448, the product in bf16.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.fused_moe.v2.host import FP8, FP8_MAX
from vllm_torchtpu.kernels.fused_moe.v2.kernel import (
    rowquant_fp8,
    rowquant_fp8_pass,
    rowquant_fp8_pass_fits,
)


def _every_maximum_rows(width, rng):
    """One row per positive bf16 maximum, then NaN, inf-only and zero rows."""
    bits = np.arange(1, 0x7F80, dtype=np.uint16)  # every positive finite bf16
    amax = jax.lax.bitcast_convert_type(jnp.asarray(bits), jnp.bfloat16)
    amax = np.asarray(amax.astype(jnp.float32))
    rows = -(-(amax.size + 3) // 256) * 256
    u = rng.uniform(-1, 1, (rows, width)).astype(np.float32)
    x = np.zeros((rows, width), np.float32)
    x[: amax.size] = u[: amax.size] * amax[:, None]
    x[np.arange(amax.size), rng.integers(0, width, amax.size)] = -amax
    x[amax.size] = np.nan
    x[amax.size + 1, 0] = np.inf
    x[amax.size + 2 :] = -0.0
    return jnp.asarray(x).astype(jnp.bfloat16)


def _hidden_rows(tokens, width, rng):
    scale = np.exp(rng.normal(0, 2.0, (tokens, 1)))
    x = rng.standard_t(4, (tokens, width)) * scale
    x[3 * tokens // 4 :] = 0.0  # padding rows
    return jnp.asarray(x.astype(np.float32)).astype(jnp.bfloat16)


def _reference_arithmetic(x):
    amax = jnp.max(jnp.abs(x), axis=-1, keepdims=True).astype(jnp.float32)
    scale = amax * jnp.float32(1.0 / FP8_MAX)
    usable = jnp.isfinite(scale) & (scale > 0)
    scale = jnp.where(usable, scale, 0.0)
    sinv = jnp.where(usable, 1.0 / jnp.where(usable, scale, 1.0), 0.0)
    q = jnp.where(usable, x * sinv.astype(jnp.bfloat16), 0.0).astype(FP8)
    return q, scale


def _bits(a, dtype):
    return np.asarray(jax.lax.bitcast_convert_type(a, dtype))


def _check(x, q_ref, s_ref, *, interpret):
    tokens, width = x.shape
    assert rowquant_fp8_pass_fits(tokens, width)
    q, s = rowquant_fp8_pass(x, interpret=interpret)
    assert q.shape == (tokens, width // 128, 128) and s.shape == (tokens, 1)
    np.testing.assert_array_equal(
        _bits(q.reshape(tokens, width), jnp.uint8), _bits(q_ref, jnp.uint8)
    )
    np.testing.assert_array_equal(_bits(s, jnp.uint32), _bits(s_ref, jnp.uint32))


def _on_tpu():
    # Asked inside a test, not at import: building the backend during
    # collection claims the TPU for the pytest process (tests/conftest.py).
    return jax.default_backend() == "tpu"


@pytest.mark.cpu_test
@pytest.mark.parametrize("cells", ["every_maximum", "hidden"])
def test_rowquant_pass_matches_tpu_arithmetic_interpret(cells):
    if _on_tpu():
        pytest.skip("the Pallas interpreter shares jit caches with a TPU")
    rng = np.random.default_rng(0)
    x = (
        _every_maximum_rows(128, rng)
        if cells == "every_maximum"
        else (_hidden_rows(256, 512, rng))
    )
    q_ref, s_ref = _reference_arithmetic(x)
    _check(x, q_ref, s_ref, interpret=True)


@pytest.mark.parametrize("cells", ["every_maximum", "hidden_1024", "hidden_256"])
def test_rowquant_pass_matches_xla_bitwise(cells):
    if not _on_tpu():
        pytest.skip("XLA's own rowquant_fp8 lowering is TPU's")
    rng = np.random.default_rng(1)
    if cells == "every_maximum":
        x = _every_maximum_rows(5120, rng)
    else:
        x = _hidden_rows(int(cells.split("_")[1]), 5120, rng)
    q_ref, s_ref = jax.jit(rowquant_fp8)(x)
    _check(x, q_ref, s_ref, interpret=False)


@pytest.mark.cpu_test
def test_rowquant_pass_refuses_decode_buckets():
    assert not rowquant_fp8_pass_fits(16, 5120)
    assert not rowquant_fp8_pass_fits(384, 5120)
    assert rowquant_fp8_pass_fits(1024, 5120)
