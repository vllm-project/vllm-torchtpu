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
"""PR-gated tests for fused_ep_moe_v2's 512-row pallas_select block selection."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.fused_moe.v2 import router_ops
from vllm_torchtpu.kernels.fused_moe.v2.layer import _select_block_rows

TOPK = 8


def _reference(scores, weight_scores, topk=TOPK):
    idx = np.argsort(-scores, axis=1, kind="stable")[:, :topk]
    return np.take_along_axis(weight_scores, idx, axis=1), idx


@pytest.mark.parametrize(
    "t_local,generation,want",
    [
        (8, 7, 8),
        (64, 7, 64),
        (256, 7, 256),
        (384, 7, 128),
        (512, 7, 512),
        (768, 7, 256),
        (1024, 7, 512),
        (1536, 7, 512),
        (512, 6, 256),
        (1024, 6, 256),
        (512, 8, 256),
        (1024, 8, 256),
        (1024, None, 256),
    ],
)
def test_select_block_rows_uses_512_for_prefill(t_local, generation, want):
    assert _select_block_rows(t_local, generation=generation) == want


@pytest.mark.tpu_test
@pytest.mark.parametrize("experts", [256, 512])
@pytest.mark.parametrize("rows", [512, 1024])
@pytest.mark.parametrize("two_table", [False, True], ids=["one_table", "two_table"])
def test_pallas_select_block_512_on_tpu(experts, rows, two_table):
    """Verify Mosaic lowering and bit-exactness of block_rows=512 on TPU."""
    if not any(d.platform == "tpu" for d in jax.local_devices()):
        pytest.skip("requires a local TPU device")
    rng = np.random.default_rng(rows + experts)
    scores = rng.random((rows, experts), dtype=np.float32)
    weights = rng.random((rows, experts), dtype=np.float32) if two_table else None
    w, i = router_ops.pallas_select(
        jnp.asarray(scores),
        topk=TOPK,
        block_rows=512,
        weight_scores=None if weights is None else jnp.asarray(weights),
        interpret=False,
    )
    ref_w, ref_i = _reference(scores, scores if weights is None else weights)
    np.testing.assert_array_equal(np.asarray(i), ref_i)
    np.testing.assert_array_equal(np.asarray(w), ref_w)
