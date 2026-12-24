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
"""The first held shard's leading KDA projection groups (KDA_LEADING_DOT_GROUPS)."""

import pytest

from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel as dm

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize(
    "depth, size, expected",
    [
        # B8x4 (15 slots) and B16x4 (12): every leading chunk resident.
        (15, 5, [(0, 5), (5, 10)]),
        (12, 5, [(0, 5), (5, 10)]),
        (12, 3, [(0, 3), (3, 6), (6, 9), (9, 10)]),
        (12, 10, [(0, 10)]),  # one group
        # Nine slots: position 9 reuses position 0's slot.
        (9, 5, [(0, 1), (1, 5), (5, 10)]),
        (9, 3, [(0, 1), (1, 3), (3, 6), (6, 9), (9, 10)]),
        (9, 10, [(0, 1), (1, 10)]),  # one group after the cut
        (9, 2, [(0, 1), (1, 2), (2, 4), (4, 6), (6, 8), (8, 10)]),  # the slot-reuse cut
    ],
)
def test_leading_groups_refill_a_slot_before_its_reuse(depth, size, expected):
    groups = dm._leading_groups(10, depth, size)
    assert [(group.start, group.stop) for group in groups] == expected
    group_of = {p: index for index, group in enumerate(groups) for p in group}
    assert all(group_of[p - depth] < group_of[p] for p in range(depth, 10))


@pytest.mark.parametrize(
    "depth, size, first, expected",
    [
        # B8x4 (15 slots) and B16x4 (13): a short first group, then whole ones.
        (15, 5, 2, [(0, 2), (2, 7), (7, 10)]),
        (13, 3, 2, [(0, 2), (2, 5), (5, 8), (8, 10)]),
        (15, 5, 1, [(0, 1), (1, 6), (6, 10)]),
        (9, 5, 2, [(0, 1), (1, 2), (2, 7), (7, 10)]),  # the slot-reuse cut still holds
        # Nine slots: the gate features leave the one-dot first group.
        (9, 5, 1, [(0, 1), (1, 6), (6, 10)]),
        # B8x4/B16x4 in groups of two.
        (15, 2, 1, [(0, 1), (1, 3), (3, 5), (5, 7), (7, 9), (9, 10)]),
        (13, 2, 1, [(0, 1), (1, 3), (3, 5), (5, 7), (7, 9), (9, 10)]),
        (
            10,
            2,
            1,
            [(0, 1), (1, 3), (3, 5), (5, 7), (7, 9), (9, 10)],
        ),  # B24x4/B32x4 (10 slots)
    ],
)
def test_leading_groups_with_a_short_first_group(depth, size, first, expected):
    groups = dm._leading_groups(10, depth, size, first)
    assert [(group.start, group.stop) for group in groups] == expected


def test_leading_groups_need_a_slot_free_a_group_ahead():
    with pytest.raises(ValueError):
        dm._leading_groups(10, 4, 5)
