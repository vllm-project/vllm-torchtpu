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
"""Unit tests for Pallas direct-ICI VMEM AllReduce + fused epilogue."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.collectives.direct_ici_allreduce_epilogue import (
    DIRECT_ICI_MAX_TOKENS,
    direct_ici_allreduce_epilogue,
    direct_ici_allreduce_epilogue_reference,
    is_direct_ici_ar_epilogue_supported,
)


@pytest.mark.parametrize("num_tokens", [1, 8, 16, 32, 64])
@pytest.mark.parametrize("hidden_size", [2816, 5376])
@pytest.mark.parametrize("tp_size", [2, 4, 8])
def test_direct_ici_gate_admits_valid_low_batch_configs(
    num_tokens: int, hidden_size: int, tp_size: int
):
    assert is_direct_ici_ar_epilogue_supported(num_tokens, hidden_size, tp_size)


@pytest.mark.parametrize(
    ("num_tokens", "hidden_size", "tp_size"),
    [
        (0, 5376, 8),
        (DIRECT_ICI_MAX_TOKENS + 1, 5376, 8),
        (128, 5376, 8),
        (256, 2816, 8),
        (16, 5376, 1),
        (16, 5376, 3),
        (16, 5376, 6),
        (16, 5000, 8),
    ],
)
def test_direct_ici_gate_rejects_large_payloads_and_invalid_shapes(
    num_tokens: int, hidden_size: int, tp_size: int
):
    assert not is_direct_ici_ar_epilogue_supported(num_tokens, hidden_size, tp_size)
    with pytest.raises(ValueError, match="direct_ici_allreduce_epilogue"):
        direct_ici_allreduce_epilogue(
            jnp.zeros((num_tokens, hidden_size), jnp.bfloat16),
            jnp.zeros((num_tokens, hidden_size), jnp.bfloat16),
            jnp.ones((hidden_size,), jnp.bfloat16),
            jnp.ones((hidden_size,), jnp.bfloat16),
            tp_size=tp_size,
        )


@pytest.mark.parametrize("hidden_size", [2816, 5376])
def test_direct_ici_reference_matches_manual_epilogue(hidden_size: int):
    key = jax.random.PRNGKey(0)
    partial = jax.random.normal(key, (8, hidden_size), jnp.bfloat16) * 0.1
    residual = jax.random.normal(key, (8, hidden_size), jnp.bfloat16) * 0.5
    post_w = jnp.ones((hidden_size,), jnp.bfloat16) * 1.1
    next_w = jnp.ones((hidden_size,), jnp.bfloat16) * 0.9

    new_res, xq, xs = direct_ici_allreduce_epilogue_reference(
        partial, residual, post_w, next_w, tp_axis_name=None
    )
    assert new_res.shape == (8, hidden_size) and new_res.dtype == jnp.bfloat16
    assert xq.shape == (8, hidden_size) and xq.dtype == jnp.float8_e4m3fn
    assert xs.shape == (8, 1) and xs.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(new_res)))
    assert bool(jnp.all(jnp.isfinite(xs)))
    # Dequantized FP8 output should closely match post-normed residual.
    deq = xq.astype(jnp.float32) * xs
    nr_f32 = new_res.astype(jnp.float32)
    ref_norm = (
        nr_f32
        * jax.lax.rsqrt(jnp.mean(nr_f32 * nr_f32, axis=-1, keepdims=True) + 1e-6)
        * next_w.astype(jnp.float32)[None, :]
    )
    cos = float(
        np.dot(np.asarray(deq).ravel(), np.asarray(ref_norm).ravel())
        / (np.linalg.norm(np.asarray(deq)) * np.linalg.norm(np.asarray(ref_norm)))
    )
    assert cos > 0.998
