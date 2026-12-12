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
"""Candidate block scores: per-block maxima of visible keys, newest block wins."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.deepseek_v41.experimental.kernels.index_selection import (
    publication,
)


def _reference(scores, lengths, block):
    rows, width = scores.shape
    blocks = -(-width // block)
    out = np.full((rows, blocks), -np.inf, np.float32)
    for r in range(rows):
        visible = min(max(int(lengths[r]), 0), width)
        for b in range(blocks):
            part = scores[r, b * block : min((b + 1) * block, visible)]
            if part.size:
                out[r, b] = part.max()
        if visible:
            out[r, (visible - 1) // block] = np.inf
    return out


def test_rows_reduce_visible_keys_and_force_the_newest_block():
    rng = np.random.default_rng(0)
    scores = rng.normal(size=(4, 70)).astype(np.float32)
    lengths = np.array([70, 1, 33, 0], np.int32)
    got = publication.candidate_block_scores(
        jnp.asarray(scores), jnp.asarray(lengths), block_size=8
    )
    np.testing.assert_array_equal(np.asarray(got), _reference(scores, lengths, 8))


@pytest.mark.tpu_test
def test_tuned_kernel_matches_the_xla_reduction():
    if jax.default_backend() != "tpu":
        pytest.skip("Pallas block-max kernel requires a TPU")
    rng = np.random.default_rng(1)
    scores = rng.normal(size=(96, 98816)).astype(np.float32)
    lengths = rng.integers(0, 98817, 96).astype(np.int32)
    got = publication.candidate_block_scores(
        jnp.asarray(scores), jnp.asarray(lengths), block_size=8
    )
    np.testing.assert_array_equal(np.asarray(got), _reference(scores, lengths, 8))
