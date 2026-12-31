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
"""Hy4-Flash IndexPool's projection kernel against the model's per-op math:
three bf16 linears and vLLM's RMSNorm of the token keys."""

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest

from tests.utils.cost_estimates import kernel_cost_estimates
from vllm_torchtpu.models.hy_v4_flash.kernels import indexer_projections as kernel

Q_LORA, HIDDEN, HEADS, DIM = 1024, 3072, 16, 128
EPS = 1e-6


def _interpret():
    """The Pallas interpreter off a TPU (called in tests, not at import)."""
    return jax.default_backend() != "tpu"


def _bf16(x):
    return np.asarray(x, np.float32).astype(ml_dtypes.bfloat16).astype(np.float32)


def _reference(q_c, x, w_query, w_head, w_key, key_norm):
    def project(a, w):
        return _bf16(a.astype(np.float64) @ w.T.astype(np.float64))

    keys = project(x, w_key).astype(np.float64)
    keys = keys / np.sqrt((keys**2).mean(-1, keepdims=True) + EPS)
    keys = _bf16(_bf16(keys) * key_norm)
    return project(q_c, w_query), project(x, w_head), keys


@pytest.mark.parametrize("num_tokens", [16, 264])  # decode; a partial block
def test_indexer_projections_match_reference(num_tokens):
    rng = np.random.default_rng(num_tokens)

    def array(*shape, scale=1.0):
        return _bf16(rng.standard_normal(shape) * scale)

    args = (
        array(num_tokens, Q_LORA),
        array(num_tokens, HIDDEN),
        array(HEADS * DIM, Q_LORA, scale=Q_LORA**-0.5),
        array(HEADS, HIDDEN, scale=HIDDEN**-0.5),
        array(DIM, HIDDEN, scale=HIDDEN**-0.5),
        array(DIM, scale=0.5) + 1.0,
    )
    got = kernel.indexer_projections(
        *(jnp.asarray(a, jnp.bfloat16) for a in args),
        eps=EPS,
        interpret=_interpret(),
    )
    # The keys round twice more after the norm's rsqrt, so fewer of them
    # match bit for bit.
    exact = {"query": 0.9, "head_weights": 0.9, "keys": 0.6}
    for name, g, want in zip(exact, got, _reference(*args)):
        g = np.asarray(g, np.float32)
        assert g.shape == want.shape, name
        # The f32 sum rounded to bf16 the other way near a tie: one ulp.
        np.testing.assert_allclose(g, want, rtol=2.0**-7, atol=1e-6, err_msg=name)
        assert np.mean(g == want) > exact[name], f"{name}: too few bit-exact values"


@pytest.mark.tpu_test
def test_indexer_projections_estimate_three_projections():
    shapes = ((16, Q_LORA), (16, HIDDEN), (HEADS * DIM, Q_LORA))
    shapes += ((HEADS, HIDDEN), (DIM, HIDDEN), (DIM,))
    args = [jnp.zeros(shape, jnp.bfloat16) for shape in shapes]
    got = kernel_cost_estimates(
        lambda *args: kernel.indexer_projections(*args, eps=EPS), *args
    )["hy4_flash_indexer_projections"]
    assert got["flops"] == 2 * 16 * (Q_LORA * HEADS * DIM + HIDDEN * (HEADS + DIM))
    assert got["transcendentals"] == 16
    inputs = sum(np.prod(shape) for shape in shapes)
    outputs = 16 * (HEADS * DIM + HEADS + DIM)
    assert got["bytes_accessed"] == 2 * (inputs + outputs)
