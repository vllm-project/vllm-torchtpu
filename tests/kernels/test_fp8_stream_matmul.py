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
"""Tests for the weight-streaming per-channel FP8 matmul (fp8_stream)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.megablox.gmm_v2 import silu_and_mul_bf16
from vllm_torchtpu.kernels.quantized_matmul import fp8_stream, util


def _operands(m, k, n, seed=0):
    rng = np.random.default_rng(seed)
    x = jnp.asarray(rng.standard_normal((m, k)), jnp.bfloat16)
    w = np.clip(rng.standard_normal((k, n)) * 64.0, -448.0, 448.0)
    w_q = jnp.asarray(w, jnp.float8_e4m3fn)
    w_s = jnp.asarray(rng.uniform(0.5, 1.5, n) * 1e-3, jnp.float32)
    return x, w_q, w_s


def _oracle(x, w_q, w_s):
    """float64 product of util.quantize_tensor's FP8 rows and the weight."""
    x_q, x_s = util.quantize_tensor(x, jnp.float8_e4m3fn)
    acc = np.asarray(x_q, np.float64) @ np.asarray(w_q, np.float64)
    return acc * np.asarray(x_s, np.float64) * np.asarray(w_s, np.float64)[None]


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "k,n,rows",
    [(12288, 7168, 256), (3584, 12288, 128), (1536, 12288, 128), (384, 256, 384)],
)
def test_tile_rows_divide_k_within_tile_bytes(k, n, rows):
    assert fp8_stream._tile_rows(k, n) == rows


@pytest.mark.cpu_test
def test_supports():
    x, w_q, w_s = _operands(16, 256, 128)
    assert fp8_stream.supports(x, w_q, w_s)
    assert not fp8_stream.supports(jnp.zeros((33, 256), jnp.bfloat16), w_q, w_s)
    assert not fp8_stream.supports(x.astype(jnp.float32), w_q, w_s)
    assert not fp8_stream.supports(x, w_q.astype(jnp.bfloat16), w_s)
    assert not fp8_stream.supports(x[:, :200], w_q[:200], w_s)
    with pytest.raises(ValueError, match="does not take"):
        fp8_stream.fp8_stream_matmul(x[:, :200], w_q[:200], w_s)


@pytest.mark.tpu_test
@pytest.mark.parametrize("m", [1, 8, 16, 32])
@pytest.mark.parametrize(
    "k,n", [(12288, 7168), (3584, 12288), (1536, 12288), (512, 384)]
)
def test_matches_xla_quantized_matmul(m, k, n):
    x, w_q, w_s = _operands(m, k, n, seed=m)
    out = jax.jit(fp8_stream.fp8_stream_matmul)(x, w_q, w_s)
    ref = jax.jit(util.xla_quantized_matmul)(x, w_q, w_s)
    oracle = _oracle(x, w_q, w_s)
    assert out.shape == (m, n) and out.dtype == jnp.bfloat16
    scale = np.abs(oracle).max()
    err = np.abs(np.asarray(out, np.float64) - oracle).max() / scale
    ref_err = np.abs(np.asarray(ref, np.float64) - oracle).max() / scale
    # The FP8 MXU accumulation is not float32-exact on either path; the
    # kernel must stay as close to the float64 product as XLA's fusion.
    assert err <= max(2 * ref_err, 1e-2), (err, ref_err)


@pytest.mark.tpu_test
@pytest.mark.parametrize("m", [1, 16, 32])
@pytest.mark.parametrize("h,inter,n", [(12288, 3584, 12288), (512, 256, 384)])
def test_gated_mlp_matches_unfused_streams(m, h, inter, n):
    x, w1, s1 = _operands(m, h, 2 * inter, seed=m)
    _, w2, s2 = _operands(m, inter, n, seed=m + 1)
    out = jax.jit(fp8_stream.fp8_stream_gated_mlp)(x, w1, s1, w2, s2)
    gate_up = jax.jit(fp8_stream.fp8_stream_matmul)(x, w1, s1)
    act = silu_and_mul_bf16(gate_up[:, :inter], gate_up[:, inter:])
    ref = jax.jit(fp8_stream.fp8_stream_matmul)(act, w2, s2)
    assert out.shape == (m, n) and out.dtype == jnp.bfloat16
    # Same arithmetic as the two calls; only the requantized activation may
    # flip FP8 codes where the fused epilogue rounds differently.
    err = np.abs(np.asarray(out, np.float32) - np.asarray(ref, np.float32)).max()
    assert err <= 5e-2 * np.abs(np.asarray(ref, np.float32)).max()
