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
"""CPU interpret-mode tests for the VMEM-resident fused GeGLU-MoE kernel."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.fused_moe.vmem_geglu_moe import (
    align_geglu_moe_weights,
    vmem_geglu_moe,
    vmem_geglu_moe_reference,
)


@pytest.mark.parametrize(
    ("batch", "hidden", "inter", "skewed"),
    [
        (8, 128, 128, False),
        (16, 128, 176, False),  # Unaligned F (mirrors Gemma 4 F=704 -> 768)
        (12, 128, 176, True),  # Skewed routing with empty experts (SMEM skip)
    ],
)
def test_vmem_geglu_moe_matches_reference(
    batch: int, hidden: int, inter: int, skewed: bool
):
    key = jax.random.PRNGKey(batch + inter + int(skewed))
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    num_experts, top_k = 8, 2
    x = jax.random.normal(k1, (batch, hidden), jnp.bfloat16) * 0.2
    wg = jax.random.normal(k2, (num_experts, hidden, inter), jnp.bfloat16) * 0.1
    wu = jax.random.normal(k3, (num_experts, hidden, inter), jnp.bfloat16) * 0.1
    wd = jax.random.normal(k4, (num_experts, inter, hidden), jnp.bfloat16) * 0.1

    if skewed:
        topk_ids = jnp.tile(jnp.array([[0, 2]], dtype=jnp.int32), (batch, 1))
    else:
        topk_ids = jax.random.randint(k5, (batch, top_k), 0, num_experts, jnp.int32)
    topk_weights = jnp.full((batch, top_k), 0.5, dtype=jnp.float32)

    ref = vmem_geglu_moe_reference(x, wg, wu, wd, topk_ids, topk_weights)
    wg_a, wu_a, wd_a, h_orig, f_orig = align_geglu_moe_weights(wg, wu, wd)
    got = vmem_geglu_moe(
        x,
        wg_a,
        wu_a,
        wd_a,
        topk_ids,
        topk_weights,
        h_orig=h_orig,
        f_orig=f_orig,
        interpret=True,
    )

    assert got.shape == ref.shape and got.dtype == jnp.bfloat16
    af = np.asarray(ref, dtype=np.float32).ravel()
    bf = np.asarray(got, dtype=np.float32).ravel()
    cos = float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))
    assert cos > 0.9999


def test_vmem_geglu_moe_handles_all_inactive_tokens():
    x = jnp.ones((8, 128), jnp.bfloat16)
    wg = jnp.ones((4, 128, 128), jnp.bfloat16)
    wu = jnp.ones((4, 128, 128), jnp.bfloat16)
    wd = jnp.ones((4, 128, 128), jnp.bfloat16)
    topk_ids = jnp.full((8, 2), -1, dtype=jnp.int32)
    topk_weights = jnp.zeros((8, 2), dtype=jnp.float32)

    got = vmem_geglu_moe(x, wg, wu, wd, topk_ids, topk_weights, interpret=True)
    np.testing.assert_array_equal(np.asarray(got), np.zeros((8, 128), dtype=np.float32))
