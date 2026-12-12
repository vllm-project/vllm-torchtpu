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
"""Candidate metadata on the host path: pairing, union order and windows."""

import jax.numpy as jnp
import numpy as np

from vllm_torchtpu.models.deepseek_v41.experimental.kernels.index_selection.fp8 import (
    candidates,
)
from vllm_torchtpu.models.deepseek_v41.experimental.kernels.index_selection.fp8.cache import (
    PackedFP8Layout,
)

BLOCK = 128  # one candidate block per 128-record page
WIDTH = 8 * BLOCK


def _metadata(requests, cands, pages):
    return candidates.prepare_candidate_metadata(
        jnp.asarray(pages, jnp.int32),
        jnp.asarray(cands, jnp.int32),
        jnp.asarray(requests, jnp.int32),
        PackedFP8Layout(64),
        block=BLOCK,
        width=WIDTH,
    )


def test_even_requests_pair_and_odd_requests_stay_single():
    requests = [0, 0, 1, 1, 1, 2, 2]
    cands = np.full((7, 4), -1, np.int32)
    pages = np.arange(3 * 8, dtype=np.int32).reshape(3, 8)
    meta = _metadata(requests, cands, pages)
    # Groups: {0,1} {2} {3} {4} {5,6}; trailing offsets stay at the end.
    np.testing.assert_array_equal(np.asarray(meta.offsets), [0, 2, 3, 4, 5, 7, 7, 7])
    assert np.asarray(meta.valid_queries).all()


def test_pair_union_is_a_only_then_shared_then_b_only():
    requests = [0, 0]
    cands = [[5, 1, 3, -1], [3, 4, 4, -1]]
    pages = (10 + np.arange(8, dtype=np.int32))[None]
    meta = _metadata(requests, cands, pages)
    # Union: A-only [1, 5], shared [3], B-only [4]; each query reads one window.
    ids = np.asarray(meta.candidate_block_ids)
    np.testing.assert_array_equal(ids[0], [1, 5, 3, -1])
    np.testing.assert_array_equal(ids[1], [3, 4, -1, -1])
    np.testing.assert_array_equal(np.asarray(meta.block_spans), [[0, 2], [2, 1]])
    physical = np.asarray(meta.physical_block_ids)[0]
    np.testing.assert_array_equal(physical[:4], [11, 15, 13, 14])
    assert (physical[4:] == -1).all()


def test_out_of_range_candidates_are_dropped():
    requests = [0]
    cands = [[2, 8, -1, 2]]  # 8 is past WIDTH; 2 repeats
    pages = np.arange(8, dtype=np.int32)[None]
    meta = _metadata(requests, cands, pages)
    np.testing.assert_array_equal(
        np.asarray(meta.candidate_block_ids)[0], [2, -1, -1, -1]
    )
