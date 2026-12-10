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
"""The router matmul + biased top-k kernel vs the unfused composition.

``interpret=True`` runs the kernel body on the host; it does not gate Mosaic
lowering.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.router_topk import select_routed, select_values

EXPERTS = 128
HIDDEN = 6144
TOPK = 4


def _operands(rows: int):
    rng = np.random.default_rng(rows)
    x = jnp.asarray(rng.standard_normal((rows, HIDDEN), dtype=np.float32))
    gate = jnp.asarray(rng.standard_normal((EXPERTS, HIDDEN), dtype=np.float32) * 0.02)
    bias = jnp.asarray(rng.standard_normal((EXPERTS,), dtype=np.float32) * 0.05)
    return x.astype(jnp.bfloat16), gate, bias


@pytest.mark.parametrize("rows", [16, 64, 96, 192, 512])
def test_matches_unfused_router(rows):
    x, gate, bias = _operands(rows)
    w, ids = select_routed(x, gate, bias, TOPK, interpret=True)
    # The unfused router: f32 logits of bf16-rounded operands, sigmoid,
    # top-k of the biased scores returning the unbiased ones.
    logits = jnp.dot(
        x.astype(jnp.float32),
        gate.astype(jnp.bfloat16).astype(jnp.float32).T,
        precision="highest",
    )
    scores = jax.nn.sigmoid(logits)
    ref_w, ref_ids = select_values(scores + bias[None], scores, TOPK, interpret=True)
    assert w.shape == ids.shape == (rows, TOPK)
    np.testing.assert_array_equal(np.asarray(ids), np.asarray(ref_ids))
    np.testing.assert_allclose(np.asarray(w), np.asarray(ref_w), rtol=0, atol=1e-6)


def test_ties_go_to_the_lowest_expert():
    x = jnp.zeros((16, HIDDEN), jnp.bfloat16)
    gate = jnp.zeros((EXPERTS, HIDDEN), jnp.float32)
    w, ids = select_routed(x, gate, jnp.zeros((EXPERTS,)), TOPK, interpret=True)
    np.testing.assert_array_equal(np.asarray(ids), np.tile(np.arange(TOPK), (16, 1)))
    np.testing.assert_array_equal(np.asarray(w), 0.5)


def test_refuses_more_rows_than_vmem_holds():
    x, gate, bias = _operands(16)
    with pytest.raises(ValueError):
        select_routed(jnp.zeros((1024, HIDDEN), jnp.bfloat16), gate, bias, TOPK)
