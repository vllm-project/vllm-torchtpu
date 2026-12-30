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
"""Tests for the GLM-5.3-Flash indexer query quantizer kernel (`query_quant.py`).

The CPU tests run the kernel in interpret mode against the plain-JAX fp32
reference; the TPU test checks it against the XLA program of
``kpool.quantize_query`` + ``kpool.indexer_weights`` that it replaces.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.glm53_dsa import kpool
from vllm_torchtpu.kernels.glm53_dsa.query_quant import (
    quantize_query_fp32_reference,
    quantize_query_weights,
)

H = kpool.INDEX_N_HEADS
D = kpool.INDEX_HEAD_DIM


def _inputs(tokens: int, seed: int) -> tuple[jax.Array, jax.Array]:
    rng = np.random.default_rng(seed)
    magnitude = np.exp(rng.normal(0.0, 3.0, size=(tokens, H, 1)))
    q = rng.standard_normal((tokens, H, D)) * magnitude
    # Quantizer edges: zero rows, a single spike, a scale boundary, tiny rows.
    q[0, 0] = 0.0
    q[0, 1] = np.eye(D)[9] * 448.0
    q[0, 2] = np.full(D, 1e-30)
    q[-1, -1] = np.linspace(-1.0, 1.0, D)
    q[-1, 3] = rng.standard_normal(D) * 3e30
    weights = rng.standard_normal((tokens, H)).astype(np.float32)
    return jnp.asarray(q, jnp.float32).astype(jnp.bfloat16), jnp.asarray(weights)


def _assert_same(got, want):
    got_q8, got_w = got
    want_q8, want_w = want
    assert got_q8.dtype == jnp.float8_e4m3fn and got_q8.shape == want_q8.shape
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(got_q8, jnp.uint8)),
        np.asarray(jax.lax.bitcast_convert_type(want_q8, jnp.uint8)),
    )
    np.testing.assert_array_equal(
        np.asarray(got_w).view(np.uint32), np.asarray(want_w).view(np.uint32)
    )


@pytest.mark.parametrize("tokens", [1, 2, 4, 16, 48, 160])
def test_query_quant_interpret_bit_exact(tokens):
    q, weights = _inputs(tokens, tokens)
    got = quantize_query_weights(q, weights, block_tokens=64, interpret=True)
    _assert_same(got, quantize_query_fp32_reference(q, weights))


def test_query_quant_reference_is_unrounded_rotation():
    q, weights = _inputs(4, 0)
    q8, w = quantize_query_fp32_reference(q, weights)
    values, scales = kpool.ue8m0_quantize(kpool.fwht128(q))
    _assert_same((q8, w), (values, kpool.indexer_weights(weights, scales)))


@pytest.mark.tpu_test
@pytest.mark.parametrize("tokens", [2, 4, 16, 32, 1024, 8192])
def test_tpu_query_quant_matches_xla(tokens):
    if jax.default_backend() != "tpu":
        pytest.skip("requires TPU")

    @jax.jit
    def xla(q, weights):
        q8, q_scale = kpool.quantize_query(q)
        return q8, kpool.indexer_weights(weights, q_scale)

    q, weights = _inputs(tokens, 1)
    _assert_same(quantize_query_weights(q, weights), xla(q, weights))
