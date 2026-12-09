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
"""`msa_dcp.merge_head_candidates` picks `merge_candidates`' selection at every
row-block size it chooses: lane-major blocks below 128 tokens, one transposed
block of whole 128-row tiles for 128..512 tokens, 256-row blocks above (Pallas
interpret mode, DCP 8 x 4 KV heads, ties and missing candidates)."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp

DCP, HEADS, TOPK = 8, 4, 16


def _candidates(num_tokens, seed):
    rng = np.random.default_rng(seed)
    c = np.zeros((DCP, num_tokens, HEADS * 2 * TOPK), np.float32)
    for r in range(DCP):
        for g in range(HEADS):
            base = g * 2 * TOPK
            # A coarse grid: many exact ties across ranks.
            s = np.sort(
                np.round(rng.standard_normal((num_tokens, TOPK)) * 2) / 2, axis=1
            )
            real = rng.integers(0, TOPK + 1, num_tokens)
            real[rng.random(num_tokens) < 0.7] = TOPK
            missing = np.arange(TOPK)[None] >= real[:, None]
            cols = np.stack([rng.permutation(64)[:TOPK] for _ in range(num_tokens)])
            c[r, :, base : base + TOPK] = np.where(missing, -np.inf, s[:, ::-1])
            c[r, :, base + TOPK : base + 2 * TOPK] = np.where(
                missing, -1, cols * DCP + r
            )
    return jnp.asarray(c)


@pytest.mark.parametrize("num_tokens", [96, 128, 192, 300, 512, 520])
def test_merge_blocks_match_reference(num_tokens):
    c = _candidates(num_tokens, num_tokens)
    got = msa_dcp.merge_head_candidates(c, TOPK, interpret=True)
    rows = c.reshape(DCP, num_tokens * HEADS, 2 * TOPK)
    want = msa_dcp.merge_candidates(rows, TOPK).reshape(num_tokens, HEADS, TOPK)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def test_merge_block_sizes():
    assert [msa_dcp._merge_block_tokens(t) for t in (96, 128, 192, 300, 512, 520)] == [
        96,
        128,
        256,
        384,
        512,
        256,
    ]
