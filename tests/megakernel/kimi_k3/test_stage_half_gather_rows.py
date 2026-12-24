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
"""The half-ring all-gather's precomputed rows and targets
(prefill_megakernel.half_gather_rows) on a stage's and the slice's ring
tables: each stream starts from the rank's own stripe, forwards to the
target what that target expects one hop later, and a ring family's two
directions bring every owner's stripe once."""

import types

import pytest

from vllm_torchtpu.megakernel.kimi_k3.kernels import prefill_megakernel as k

pytestmark = pytest.mark.cpu_test

STRIPE = 64
# A token-owner permutation, as a stage's ring tables may carry.
OWNERS = (3, 0, 5, 1, 7, 2, 6, 4)


def _stage_tables():
    chips = [(0, 0), (1, 0), (0, 1), (1, 1)]
    records = [
        types.SimpleNamespace(coords=(*chips[r // 2], 0), core_on_chip=r % 2)
        for r in range(len(OWNERS))
    ]
    return k.stage_ring_tables(records, OWNERS), OWNERS


def _slice_tables():  # the 2x2x4 slice, whose three ring families differ
    records = [
        types.SimpleNamespace(
            id=i, coords=(i // 16, i // 8 % 2, i // 2 % 4), core_on_chip=i % 2
        )
        for i in range(32)
    ]
    owners = tuple((5 * i + 3) % 32 for i in range(32))
    return k.ring_tables(records, owners), owners


@pytest.mark.parametrize("tables", [_stage_tables, _slice_tables])
def test_half_gather_rows_follow_the_ring(tables):
    tables, owners = tables()
    n = len(owners)
    rows = k.half_gather_rows(tables, STRIPE)
    width = k.half_steps(n)
    streams = k._half_ring_streams(3 * 128)
    assert rows.shape == (n, 6 * width + 6)
    for rank in range(n):
        received = {}
        for stream, (family, direction, _, _) in enumerate(streams):
            hops = k.half_hops(n)[direction]
            hop_owners = [
                rows[rank, stream * width + i] // STRIPE for i in range(hops + 1)
            ]
            assert hop_owners[0] == owners[rank]
            target = rows[rank, 6 * width + stream]
            for i in range(hops):  # sent at step i, the target's arrival of step i + 1
                assert rows[target, stream * width + i + 1] == hop_owners[i] * STRIPE
            received.setdefault(family, []).extend(hop_owners[1:])
        assert len(received) == 3
        for family_owners in received.values():
            assert sorted(family_owners + [owners[rank]]) == list(range(n))
