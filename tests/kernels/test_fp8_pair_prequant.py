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
"""Tests for the byte-pair FP8 pre-quantized matmul (fp8_pair_prequant)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.quantized_matmul import fp8_pair_prequant, util

FP8 = jnp.float8_e4m3fn


def _operands(m, k, n, seed=0):
    """Residual-like rows (a few outlier channels) quantized per row and packed
    as `fp8_linear_op._pack_fp8_pairs` packs them; a per-channel FP8 weight."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((m, k)).astype(np.float32)
    x[:, rng.choice(k, 16, replace=False)] *= 30.0
    x_q, x_s = util.quantize_tensor(jnp.asarray(x, jnp.bfloat16), FP8)
    u = jax.lax.bitcast_convert_type(x_q, jnp.uint8).astype(jnp.uint16)
    pairs = (u[:, : k // 2] | (u[:, k // 2 :] << 8)) + fp8_pair_prequant.PAIR_OFFSET
    x_p = jax.lax.bitcast_convert_type(pairs, jnp.bfloat16)
    w = np.clip(rng.standard_normal((k, n)) * 64.0, -448.0, 448.0)
    w_q = jnp.asarray(w, FP8)
    w_s = jnp.asarray(rng.uniform(0.5, 1.5, n) * 1e-3, jnp.float32)
    return x_p, x_s.astype(jnp.float32), w_q, w_s


def _xla(x_p, x_s, w_q, w_s):
    """The XLA path the kernel replaces: unpack fusion + prequantized matmul."""
    u = jax.lax.bitcast_convert_type(x_p, jnp.uint16) - fp8_pair_prequant.PAIR_OFFSET
    x_q = jnp.concatenate([(u & 0xFF).astype(jnp.uint8), (u >> 8).astype(jnp.uint8)], 1)
    x_q = jax.lax.bitcast_convert_type(x_q, FP8)
    return util.xla_prequantized_matmul(x_q, x_s, w_q, w_s, out_dtype=jnp.bfloat16)


# A tpu7x TensorCore's VMEM.
_VMEM_BYTES = 64 * 1024 * 1024


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "m,k,n,plan",
    [
        # Mistral 3 sequence-parallel chunks at TP8: qkv_proj, gate_up_proj.
        (2048, 12288, 1792, fp8_pair_prequant.Plan(512, 1792, False)),
        (2048, 12288, 7168, fp8_pair_prequant.Plan(1024, 512, True)),
        (2048, 5376, 5376, fp8_pair_prequant.Plan(512, 5376, False)),
        (512, 1024, 256, fp8_pair_prequant.Plan(512, 256, False)),
        # Not aligned to the lanes or to a row block, or too large for VMEM.
        (2048, 12288, 1800, None),
        (2048, 12160, 1792, None),
        (100, 1024, 256, None),
        (8192, 12288, 7168, None),
    ],
)
def test_plan_for(m, k, n, plan):
    assert fp8_pair_prequant.plan_for(m, k, n, _VMEM_BYTES) == plan


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "m,k,n",
    [
        (2048, 12288, 1792),
        (2048, 12288, 7168),
        # Another sequence-parallel model's gate_up_proj (Gemma 4 31B at TP8).
        (2048, 5376, 5376),
        (512, 1024, 256),
    ],
)
def test_matches_xla_bitwise(m, k, n):
    """Bit for bit the XLA unpack + matmul program, each jitted alone."""
    args = _operands(m, k, n)
    out = jax.jit(fp8_pair_prequant.pair_prequantized_matmul)(*args)
    ref = jax.jit(_xla)(*args)
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(out, jnp.uint16)),
        np.asarray(jax.lax.bitcast_convert_type(ref, jnp.uint16)),
    )


@pytest.mark.tpu_test
def test_rejects_unplanned_shape():
    m, k, n = 2048, 12288, 1800
    assert not fp8_pair_prequant.supports(m, k, n)
    with pytest.raises(ValueError, match="does not take"):
        fp8_pair_prequant.pair_prequantized_matmul(
            jnp.zeros((m, k // 2), jnp.bfloat16),
            jnp.ones((m, 1), jnp.float32),
            jnp.zeros((k, n), FP8),
            jnp.ones((n,), jnp.float32),
        )
