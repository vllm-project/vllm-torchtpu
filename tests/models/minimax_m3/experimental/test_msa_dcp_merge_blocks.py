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
row-block size it chooses: one transposed block of whole 128-row tiles up to
512 tokens, 256-row blocks above (Pallas
interpret mode, DCP 8 x 4 KV heads, ties and missing candidates)."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp

DCP, HEADS, TOPK = 8, 4, 16


@pytest.fixture(autouse=True)
def _d_tree(monkeypatch):
    """Tests written on the decode tree: its code paths (`d_tree`)."""
    from tests.models.minimax_m3.experimental.d_tree import pin_d_tree

    pin_d_tree(monkeypatch)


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


@pytest.mark.parametrize("num_tokens", [16, 96, 128, 192, 300, 512, 520])
def test_merge_blocks_match_reference(num_tokens):
    c = _candidates(num_tokens, num_tokens)
    got = msa_dcp.merge_head_candidates(c, TOPK, interpret=True)
    rows = c.reshape(DCP, num_tokens * HEADS, 2 * TOPK)
    want = msa_dcp.merge_candidates(rows, TOPK).reshape(num_tokens, HEADS, TOPK)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def _pick_order(c):
    """Each rank's list sorted as the rank's pick kernels list it: score
    descending, ties to the lower block, missing (-inf, -1) last."""
    c = np.array(c)
    for r in range(DCP):
        for t in range(c.shape[1]):
            for g in range(HEADS):
                s = c[r, t, g * 2 * TOPK : g * 2 * TOPK + TOPK]
                b = c[r, t, g * 2 * TOPK + TOPK : (g + 1) * 2 * TOPK]
                order = np.lexsort((np.where(b < 0, np.inf, b), -s))
                c[r, t, g * 2 * TOPK : (g + 1) * 2 * TOPK] = np.concatenate(
                    [s[order], b[order]]
                )
    return jnp.asarray(c)


@pytest.mark.parametrize("num_tokens", [16, 96, 128, 192, 512, 520])
def test_merge_pick_order_matches_reference(num_tokens):
    # The bitonic merge (one row block, lists in pick order) and the max /
    # min kernels above it pick the same blocks, ties and missing included.
    c = _pick_order(_candidates(num_tokens, 7 + num_tokens))
    got = msa_dcp.merge_head_candidates(c, TOPK, interpret=True, in_pick_order=True)
    rows = c.reshape(DCP, num_tokens * HEADS, 2 * TOPK)
    want = msa_dcp.merge_candidates(rows, TOPK).reshape(num_tokens, HEADS, TOPK)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    assert msa_dcp._net_merge_applies(num_tokens, DCP, TOPK) == (num_tokens <= 512)


def test_merge_pick_order_catches_unsorted_lists():
    # The net needs sorted lists: one rank's list reversed breaks its picks,
    # so the test above can fail.
    c = np.array(_pick_order(_candidates(128, 11)))
    c[3, :, :TOPK] = c[3, :, :TOPK][:, ::-1]
    c[3, :, TOPK : 2 * TOPK] = c[3, :, TOPK : 2 * TOPK][:, ::-1]
    c = jnp.asarray(c)
    got = msa_dcp.merge_head_candidates(c, TOPK, interpret=True, in_pick_order=True)
    rows = c.reshape(DCP, 128 * HEADS, 2 * TOPK)
    want = msa_dcp.merge_candidates(rows, TOPK).reshape(128, HEADS, TOPK)
    assert not np.array_equal(np.asarray(got), np.asarray(want))


def test_merge_block_sizes():
    assert [msa_dcp._merge_block_tokens(t) for t in (16, 96, 128, 192, 300, 512, 520)] == [
        128,
        128,
        128,
        256,
        384,
        512,
        256,
    ]
