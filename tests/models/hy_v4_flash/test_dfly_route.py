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
"""Hy4-Flash DFly's draft routing: the calibration of the drafter's
acceptance rates, the drafts a step skips, and the second path."""

import pytest
import torch

from vllm_torchtpu.kernels import moe_dense_expert_w8
from vllm_torchtpu.models.hy_v4_flash import dfly_route


def _decayed(value):
    return dfly_route.DECAY * value + (1 - dfly_route.DECAY) * value


def test_calibrate_scores_the_drafts_against_the_committed_tokens():
    cpu = torch.device("cpu")
    calibration = dfly_route.initial_calibration(3, cpu)
    # Each row: its 3 drafts, then their buckets.
    state = torch.tensor(
        [
            # Right once, then wrong.
            [5, 8, 8, 14, 10, 3],
            # Proposed 2 drafts, both right.
            [7, 1, -1, 12, 12, -1],
            # Not verified this step.
            [3, 3, 3, 5, 5, 5],
        ],
        dtype=torch.int32,
    )
    truth = torch.tensor([[5, 6, 7, -1], [7, 1, -1, -1], [3, -1, -1, -1]])
    calibration = dfly_route.calibrate(
        calibration,
        state,
        torch.tensor([0, 1, 2], dtype=torch.int32),
        truth.to(torch.int32),
        torch.tensor([3, 2, 1], dtype=torch.int32),
        torch.tensor([True, True, False]),
    )
    prior = dfly_route.initial_calibration(3, cpu)
    one = float(prior[0, 14, 0])
    assert calibration[0, 14].tolist() == pytest.approx(
        [_decayed(one) + 1, _decayed(4.0) + 1]
    )
    ten = float(prior[1, 10, 0])
    assert calibration[1, 10].tolist() == pytest.approx(
        [_decayed(ten), _decayed(4.0) + 1]
    )
    twelve = float(prior[0, 12, 0])
    assert calibration[0, 12].tolist() == pytest.approx(
        [_decayed(twelve) + 1, _decayed(4.0) + 1]
    )
    changed = (calibration != prior).any(dim=-1).nonzero().tolist()
    assert changed == [[0, 12], [0, 14], [1, 10], [1, 12]]


def test_route_skips_the_drafts_unlikely_to_survive():
    cpu = torch.device("cpu")
    drafts = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.int32)
    probs = torch.tensor([[0.9] * 4, [0.3] * 4])
    out, state = dfly_route.route(
        drafts,
        probs,
        dfly_route.initial_calibration(4, cpu),
        torch.tensor([True, True]),
        skip_below=torch.tensor(0.2),
        skipped_token=-7,
    )
    # Row 0's drafts (bucket 14, about 0.91 each) survive at 0.67 or more.
    # Row 1's (bucket 4, 0.28 each) at 0.28, then 0.08.
    assert out.tolist() == [[1, 2, 3, 4], [5, -7, -7, -7]]
    # The state keeps every draft and its bucket, skipped or not.
    assert state.tolist() == [[1, 2, 3, 4, 14, 14, 14, 14], [5, 6, 7, 8, 4, 4, 4, 4]]


def test_calibration_moves_survival_off_the_softmax():
    cpu = torch.device("cpu")
    calibration = dfly_route.initial_calibration(2, cpu)
    # Drafts of bucket 14 at the second position were never accepted.
    calibration[1, 14] = torch.tensor([0.0, 100.0])
    rates = calibration[:2, 14, 0] / calibration[:2, 14, 1]
    got = dfly_route.calibrated(calibration, torch.tensor([[0.9, 0.9]]))
    assert got[0].tolist() == pytest.approx([float(rates[0]), 0.0])


def test_slot_table_reuses_rows_of_finished_requests():
    table = dfly_route.SlotTable(2)
    assert table.rows({"a", "b"}, ["a", "b"]) == ([0, 1], [0, 1])
    assert table.rows({"b", "c"}, ["c", "b"]) == ([0, 1], [0])


# One request: 1.84 tokens a 6.6 ms step, a threshold of 0.014. Eight: 14.7
# tokens a 12.2 ms step, 0.06. Sixteen: 80 verify rows, more than the MoE
# kernel runs densely, so every draft is verified.
@pytest.mark.parametrize(("requests", "kept"), [(1, 4), (8, 3), (16, 4)])
def test_adaptive_skipping_keeps_fewer_drafts_in_fuller_steps(requests, kept):
    cpu = torch.device("cpu")
    k = 4
    calibration = dfly_route.initial_calibration(k, cpu)
    # Bucket 7's midpoint is 0.47: survivals 0.47, 0.22, 0.10, 0.05.
    probs = torch.full((requests, k), 7.5 / dfly_route.NUM_BUCKETS)
    drafts = torch.arange(1, k + 1, dtype=torch.int32).expand(requests, k)
    out, _ = dfly_route.route(
        drafts.contiguous(),
        probs,
        calibration,
        torch.ones(requests, dtype=torch.bool),
        skip_below=torch.tensor(0.0),
        skipped_token=-7,
    )
    assert (requests * (1 + k) > moe_dense_expert_w8.GATHER_ROWS) == (requests == 16)
    assert out[0].tolist() == [1, 2, 3, 4][:kept] + [-7] * (k - kept)


def test_tree_branch_keeps_the_branch_while_it_survives_the_cut():
    """The second path holds the chain's drafts before the branch's depth,
    then the branch while its survival (chain reach times the runner-up's
    chance, then the branch's later chances) stays at the cut; nothing where
    the routed chain doesn't verify that depth."""
    skip = 99
    probs = torch.tensor([[0.9, 0.5, 0.9, 0.9], [0.9, 0.9, 0.9, 0.9]])
    drafts = torch.tensor([[1, 2, 3, 4], [1, 2, skip, skip]])
    # Row 0 branches at depth 2 (runner-up chance 0.45); row 1 at depth 4,
    # past the 2 drafts it verifies.
    branch = torch.tensor([[0, 20, 21, 22], [0, 0, 0, 40]])
    branch_probs = torch.tensor([[0.0, 0.45, 0.8, 0.8], [0.0, 0.0, 0.0, 0.9]])
    best = torch.tensor([1, 3])

    depth, path = dfly_route.tree_branch(
        drafts, probs, branch, branch_probs, best,
        cut=torch.tensor(0.2), skipped_token=skip,
    )  # fmt: skip

    # Row 0: draft 1, then 20 (0.9 * 0.45 = 0.405), 21 (0.324), 22 (0.259).
    assert depth.tolist() == [2, 0]
    assert path[0].tolist() == [1, 20, 21, 22]
    assert path[1].tolist() == [skip] * 4
    _, path = dfly_route.tree_branch(
        drafts, probs, branch, branch_probs, best,
        cut=torch.tensor(0.3), skipped_token=skip,
    )  # fmt: skip
    assert path[0].tolist() == [1, 20, 21, skip]


def test_tree_branch_pads_a_path_past_the_drafters_own_drafts():
    """With the token memory a window holds more drafts than the drafter
    proposes: the path branches within the drafter's 4 and skips the rest."""
    skip = 99
    probs = torch.tensor([[0.9, 0.5, 0.9, 0.9], [0.9, 0.9, 0.9, 0.9]])
    drafts = torch.tensor([[1, 2, 3, 4, 5, skip], [1, 2, skip, skip, skip, skip]])
    branch = torch.tensor([[0, 20, 21, 22], [0, 0, 0, 40]])
    branch_probs = torch.tensor([[0.0, 0.45, 0.8, 0.8], [0.0, 0.0, 0.0, 0.9]])
    best = torch.tensor([1, 3])

    depth, path = dfly_route.tree_branch(
        drafts, probs, branch, branch_probs, best,
        cut=torch.tensor(0.2), skipped_token=skip,
    )  # fmt: skip

    assert depth.tolist() == [2, 0]
    assert path.tolist() == [[1, 20, 21, 22, skip, skip], [skip] * 6]
    # The drafter's positions alone give the same path.
    _, short = dfly_route.tree_branch(
        drafts[:, :4], probs, branch, branch_probs, best,
        cut=torch.tensor(0.2), skipped_token=skip,
    )  # fmt: skip
    assert torch.equal(path[:, :4], short)
