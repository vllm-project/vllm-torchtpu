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
"""`msa_dcp.merge_head_candidates`' Pallas merge (DCP 8) selects exactly what
the dense `merge_candidates` does at every row count, whichever kernel
(lane-major or transposed, padded) the row count takes."""

import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp

from tests.models.minimax_m3.test_dcp_merge_lane_select import _candidates


@pytest.mark.parametrize("rows", [8, 48, 64, 96, 128, 160, 192, 256, 288])
@pytest.mark.parametrize("ties,missing", [(False, 0.0), (True, 0.3)])
def test_kernel_merge_matches_dense(rows, ties, missing):
    dcp, topk, heads = 8, 16, 2
    rng = np.random.default_rng(rows * 3 + int(ties))
    per_head = [_candidates(rng, dcp, rows, topk, ties, missing) for _ in range(heads)]
    c = np.concatenate([np.asarray(h) for h in per_head], axis=-1)
    got = np.asarray(msa_dcp.merge_head_candidates(c, topk, interpret=True))
    for h, cand in enumerate(per_head):
        ref = np.asarray(msa_dcp.merge_candidates(cand, topk))
        np.testing.assert_array_equal(got[:, h], ref)
