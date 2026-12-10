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


@pytest.mark.parametrize("rows", [8, 64, 96, 192, 300])
@pytest.mark.parametrize("dcp,heads", [(4, 2), (8, 1)])
@pytest.mark.parametrize("rank", [0, 3])
def test_kernel_merge_keys_match_mapped_selection(rows, dcp, heads, rank):
    """`merge_head_keys` = the merged selection mapped to this rank's page
    keys as `_attend_selected` maps it (invalid tokens have base -1)."""
    rng = np.random.default_rng(rows * 7 + dcp + heads + rank)
    c = jnp.asarray(_candidates(rng, dcp, rows, heads, True, 0.5))
    base = rng.integers(0, 48, rows).astype(np.int32) * 2048
    base[rng.random(rows) < 0.2] = -1
    got = msa_dcp.merge_head_keys(
        c, jnp.asarray(base), rank, topk=TOPK, dcp=dcp, interpret=True
    )
    sel = np.asarray(msa_dcp.merge_head_candidates(c, TOPK, True))  # [T, G, K]
    mine = (sel >= 0) & (sel % dcp == rank) & (base >= 0)[:, None, None]
    want = np.where(mine, base[:, None, None] + sel // dcp, -1).transpose(1, 0, 2)
    assert got.shape == (heads, rows, TOPK)
    np.testing.assert_array_equal(np.asarray(got), want)
    assert (want >= 0).any()


def test_kernel_merge_keys_none_below_kernel_merge():
    c = jnp.zeros((2, 8, 2 * TOPK), jnp.float32)  # DCP 2: the dense merge
    base = jnp.zeros(8, jnp.int32)
    assert msa_dcp.merge_head_keys(c, base, 0, topk=TOPK, dcp=2) is None
