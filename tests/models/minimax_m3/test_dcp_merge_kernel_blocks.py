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
"""`msa_dcp.merge_head_candidates`' Pallas merge (DCP * topk >= 64) at token
counts that are not whole 128-lane blocks (decode buckets, a partial last
block past T) against the dense XLA ranking `merge_candidates`, in Pallas
interpret mode, with ties, missing candidates and several KV heads."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp

TOPK = 16


def _candidates(rng, dcp, rows, heads, ties, missing):
    """[dcp, rows, heads * 2 * TOPK]: each head's `pack_candidates`, rank r
    holding blocks = r mod dcp, sorted as a rank's picks are."""
    parts = []
    for _ in range(heads):
        scores = -np.sort(-rng.standard_normal((dcp, rows, TOPK)), axis=-1)
        if ties:
            scores = np.round(scores * 2) / 2
        blocks = np.empty((dcp, rows, TOPK), np.int32)
        for r in range(dcp):
            for t in range(rows):
                blocks[r, t] = rng.choice(2048, TOPK, replace=False) * dcp + r
        # Missing picks trail a rank's list as (-inf, -1).
        miss = np.arange(TOPK)[None, None] >= TOPK - rng.integers(
            0, TOPK + 1, (dcp, rows, 1)
        ) * (rng.random((dcp, rows, 1)) < missing)
        scores = np.where(miss, -np.inf, scores).astype(np.float32)
        blocks = np.where(miss, -1, blocks)
        parts.append(np.concatenate([scores, blocks.astype(np.float32)], axis=-1))
    return np.concatenate(parts, axis=-1)


@pytest.mark.parametrize("rows", [1, 16, 64, 96, 128, 192, 300])
@pytest.mark.parametrize("dcp,heads", [(4, 2), (4, 1), (8, 1)])
@pytest.mark.parametrize("ties,missing", [(False, 0.0), (True, 0.5)])
def test_kernel_merge_matches_dense(rows, dcp, heads, ties, missing):
    rng = np.random.default_rng(rows * 13 + dcp + heads + int(ties))
    c = _candidates(rng, dcp, rows, heads, ties, missing)
    assert dcp * TOPK >= msa_dcp._KERNEL_MERGE_MIN_CANDIDATES
    got = np.asarray(msa_dcp.merge_head_candidates(jnp.asarray(c), TOPK, True))
    width = 2 * TOPK
    want = np.stack(
        [
            np.asarray(
                msa_dcp.merge_candidates(
                    jnp.asarray(c[..., h * width : (h + 1) * width]), TOPK
                )
            )
            for h in range(heads)
        ],
        axis=1,
    )
    assert got.shape == (rows, heads, TOPK)
    np.testing.assert_array_equal(got, want)
