# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""The stage's update-rate weight: every TP32 rank's k_projection rate columns,
rank j's at lanes 3 j, so stage core r's head group g reads lanes 3 (4 r + g)."""

import numpy as np
import pytest

from vllm_torchtpu.megakernel.kimi_k3.kernels import rank_loader

pytestmark = pytest.mark.cpu_test


class _Rank:
    def __init__(self, projection):
        self.projection = projection

    def read_dense_layers(self, name, lo, hi):
        assert name == "k_projection"
        return self.projection[lo:hi]


@pytest.mark.parametrize("columns", [1664, 1792])
def test_every_rank_rates_at_their_lanes(columns):
    rng = np.random.default_rng(0)
    layers, hidden, ranks = 3, 16, 32
    projections = rng.standard_normal((ranks, layers + 1, hidden, columns)).astype(
        np.float32
    )
    weight = rank_loader.kda_rate_weight(
        np.stack(
            [
                rank_loader.read_kda_rate_columns(_Rank(p), 1, layers + 1)
                for p in projections
            ],
            axis=1,
        )
    )
    assert weight.shape == (layers, hidden, 128)
    # an older pre-shard holds k_gate inside k_projection
    rate = rank_loader.KDA_RATE_COLUMN + (128 if columns == 1792 else 0)
    for core in range(rank_loader.STAGE_RANKS):
        for g in range(rank_loader.STAGE_HEAD_GROUPS):
            lane = 3 * (rank_loader.STAGE_HEAD_GROUPS * core + g)
            np.testing.assert_array_equal(
                weight[..., lane : lane + 3],
                projections[4 * core + g, 1:, :, rate : rate + 3],
            )
    np.testing.assert_array_equal(weight[..., 3 * ranks :], 0)
