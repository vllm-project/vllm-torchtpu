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
import json

import pytest
import torch

from vllm_torchtpu.models.minimax_m3 import expert_placement


def test_shipped_placements_are_permutations() -> None:
    placement = expert_placement.load("agentx_ep8", 128)
    assert sorted(placement) == list(range(3, 60))
    assert all(sorted(s) == list(range(128)) for s in placement.values())


def test_permute_rows_moves_each_expert_to_its_slot() -> None:
    rows = torch.tensor([[10.0], [11.0], [12.0]])
    expert_placement.permute_rows(rows, [2, 0, 1])
    assert rows[:, 0].tolist() == [11.0, 12.0, 10.0]


def test_router_picks_the_same_experts_as_slots() -> None:
    slots = expert_placement.load("agentx_ep8", 128)[3]
    gate, bias, x = torch.randn(128, 16), torch.randn(128), torch.randn(5, 16)
    picked = (torch.sigmoid(x @ gate.T) + bias).topk(4).indices
    expert_placement.permute_rows(gate, slots)
    expert_placement.permute_rows(bias, slots)
    placed = (torch.sigmoid(x @ gate.T) + bias).topk(4).indices
    assert torch.equal(torch.tensor(slots)[picked], placed)


def test_rejects_a_non_permutation(tmp_path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"layers": {"3": [0, 0, 1]}}))
    with pytest.raises(ValueError, match="not a permutation"):
        expert_placement.load(str(path), 3)
