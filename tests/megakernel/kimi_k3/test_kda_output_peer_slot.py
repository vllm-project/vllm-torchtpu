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
"""The KDA input-ring slots the output projection's peer halves lie over
(KDA_OUTPUT_PEER_EARLY_SHAPES)."""

import pytest

from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel as dm

pytestmark = pytest.mark.cpu_test

CHUNKS, PER_SHARD, LEADING = 26, 13, 10


@pytest.mark.parametrize("region_a", [10, 8, 7, 4])
def test_peer_slots_hold_only_the_last_shards_leading_positions(region_a):
    depth = region_a + dm.KDA_REGION_B_SLOTS
    first = dm._kda_output_peer_slot(CHUNKS, depth, region_a, PER_SHARD, LEADING, 3)
    assert first + 3 <= region_a
    for slot in range(first, first + 3):
        positions = range(slot, CHUNKS, depth)
        assert CHUNKS - PER_SHARD <= positions[-1] < CHUNKS - PER_SHARD + LEADING


def test_peer_slots_need_an_adjacent_free_run():
    # Two region-A slots cannot hold three slots' worth of peer halves.
    with pytest.raises(ValueError):
        dm._kda_output_peer_slot(
            CHUNKS, 2 + dm.KDA_REGION_B_SLOTS, 2, PER_SHARD, LEADING, 3
        )
